"""Server-side aggregation for UB-SMoE.

* Weighted FedAvg for LoRA / classifier parameters (paper Sec. 4.1).
* Utilization-aware averaging for expert weights, weighing each client's
  expert tensor by (u_ic / K_c) * p_c (paper Eq. 8 / A3SMoE-style).
* phi update: phi_i = (1 - zeta) * tanh(u* / u_i - 1) + zeta * phi_i^prev
  (paper Eqs. 9-10).
* Universal Pseudo-Gradient computation: G_tilde = (Theta_prev - Theta_curr)
  / (eta * Gamma), consumed by :class:`ub_smoe.trainer.PseudoGradTrainer` in
  the next round.

The aggregator expects clients to return full PEFT state dicts (LoRA + phi
buffers + expert tensors).
"""

from __future__ import annotations

import logging
import re
import warnings
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------- #
# Internals
# ---------------------------------------------------------------------- #
def _normalize_weights(weights: list[float], num_clients: int) -> list[float]:
    total = float(sum(weights)) if weights else 0.0
    if total <= 0:
        return [1.0 / num_clients] * num_clients
    return [float(w) / total for w in weights]


def _averaging(
    global_dict: dict[str, torch.Tensor],
    client_dicts: list[dict[str, torch.Tensor]],
    param_names: list[str],
    client_data_weights: list[float],
) -> dict[str, torch.Tensor]:
    """Weighted FedAvg over ``param_names``. Updates ``global_dict`` in place."""
    num_clients = len(client_dicts)
    weights = _normalize_weights(client_data_weights, num_clients)

    for k in param_names:
        if k not in global_dict or not all(k in cd for cd in client_dicts):
            continue
        weighted_sum = torch.zeros_like(global_dict[k], dtype=torch.float32)
        for i in range(num_clients):
            weighted_sum += weights[i] * client_dicts[i][k].float()
        global_dict[k] = weighted_sum.to(global_dict[k].dtype)
    return global_dict


def _aggregate_expert_params_utilization_aware(
    global_dict: dict[str, torch.Tensor],
    client_dicts: list[dict[str, torch.Tensor]],
    expert_keys_by_layer: dict[int, list[str]],
    client_expert_utilizations: list[dict[str, torch.Tensor] | None],
    client_data_weights: list[float],
    client_top_k_values: list[int],
) -> dict[str, torch.Tensor]:
    """Aggregate expert tensors with weights proportional to (u_ic / K_c) * p_c.

    For each expert ``i`` in each MoE layer:
        w_c = (u_ic / K_c) * p_c   for client c
        Theta_i = sum_c (w_c / sum w) * Theta_i^c
    """
    num_clients = len(client_dicts)
    logger.info("Utilization-aware expert aggregation over %d MoE layers", len(expert_keys_by_layer))

    for layer_idx, keys in expert_keys_by_layer.items():
        num_experts = 0
        for key in keys:
            match = re.search(r"experts\.(\d+)\.", key)
            if match:
                num_experts = max(num_experts, int(match.group(1)) + 1)
        if num_experts == 0:
            continue

        layer_name_pattern = f"layers.{layer_idx}.mlp"

        for expert_idx in range(num_experts):
            expert_keys = [k for k in keys if f"experts.{expert_idx}." in k]
            if not expert_keys:
                continue

            raw_weights: list[float] = []
            for client_idx in range(num_clients):
                util_dict = (
                    client_expert_utilizations[client_idx]
                    if client_idx < len(client_expert_utilizations)
                    else None
                )
                layer_util = None
                if util_dict:
                    for name, util in util_dict.items():
                        if layer_name_pattern in name:
                            layer_util = util
                            break

                w = 0.0
                if layer_util is not None and expert_idx < len(layer_util):
                    u_ic = float(layer_util[expert_idx].item())
                    K_c = max(1, int(client_top_k_values[client_idx]))
                    # gamma=1 in the paper: linear utilization weighting.
                    activation_weight = u_ic / K_c if u_ic > 0 else 0.0
                    w = client_data_weights[client_idx] * activation_weight
                raw_weights.append(w)

            total = float(sum(raw_weights))
            final_weights = (
                [rw / total for rw in raw_weights]
                if total > 0
                else _normalize_weights(client_data_weights, num_clients)
            )

            for key in expert_keys:
                if not all(key in cd for cd in client_dicts):
                    continue
                acc = torch.zeros_like(global_dict[key], dtype=torch.float32)
                for i in range(num_clients):
                    acc += final_weights[i] * client_dicts[i][key].float()
                global_dict[key] = acc.to(global_dict[key].dtype)

    return global_dict


def _aggregate_phi_parameters(
    global_dict: dict[str, torch.Tensor],
    phi_keys: list[str],
    client_expert_utilizations: list[dict[str, torch.Tensor] | None],
    client_data_weights: list[float],
    client_top_k_values: list[int],
    phi_min: float,
    phi_max: float,
    phi_momentum: float,
) -> dict[str, torch.Tensor]:
    """Update phi per-expert using tanh(u* / u_i - 1) + EMA momentum.

    Paper Eqs. 9-10:
        u_bar_i  = sum_c p_c * u_ic         (weighted utilization)
        K_bar    = sum_c p_c * K_c
        u_star   = K_bar / M                (target uniform utilization)
        phi_i^t  = (1 - zeta) * tanh(u_star / u_bar_i - 1) + zeta * phi_i^{t-1}

    Underutilized experts receive a positive nudge; overutilized experts get
    a negative nudge; balanced experts converge to 0.
    """
    num_clients = len(client_data_weights)
    weights = _normalize_weights(client_data_weights, num_clients)
    epsilon = 1e-4

    for key in phi_keys:
        if key not in global_dict:
            continue

        current_phi = global_dict[key].clone().float()
        num_experts = current_phi.shape[0]
        layer_name = key.rsplit(".", 1)[0]  # strip ".phi" suffix to get the MoE block name

        u_bar = torch.zeros(num_experts, dtype=torch.float32)
        K_bar = 0.0
        total_w = 0.0
        for c in range(num_clients):
            util_dict = (
                client_expert_utilizations[c]
                if c < len(client_expert_utilizations)
                else None
            )
            if util_dict and layer_name in util_dict:
                util = util_dict[layer_name].float()
                if util.shape[0] >= num_experts:
                    u_bar += weights[c] * util[:num_experts]
                    total_w += weights[c]
                    K_bar += weights[c] * float(client_top_k_values[c])

        if total_w <= 0:
            # No utilization info -> hold phi constant.
            continue
        u_bar = u_bar / total_w
        K_bar = K_bar / total_w
        u_star = K_bar / float(num_experts)

        target_phi = torch.zeros(num_experts, dtype=torch.float32)
        if u_star > 0:
            for i in range(num_experts):
                u_i = float(u_bar[i].item())
                if u_i > epsilon:
                    safe_u = max(u_i, epsilon)
                    target_phi[i] = float(np.tanh(u_star / safe_u - 1.0))
                else:
                    # Severely underutilized expert: nudge up but cap.
                    target_phi[i] = min(0.05, phi_max)

        new_phi = (1.0 - phi_momentum) * target_phi + phi_momentum * current_phi
        # Safety: replace any NaN/Inf and clamp.
        invalid = torch.isnan(new_phi) | torch.isinf(new_phi)
        new_phi = torch.where(invalid, torch.zeros_like(new_phi), new_phi)
        new_phi = torch.clamp(new_phi, min=phi_min, max=phi_max).to(torch.float32)

        global_dict[key] = new_phi.to(global_dict[key].dtype)
        logger.info(
            "phi[%s]: mean=%.4f std=%.4f min=%.4f max=%.4f",
            key,
            new_phi.mean().item(),
            new_phi.std().item(),
            new_phi.min().item(),
            new_phi.max().item(),
        )

    return global_dict


def _compute_layer_global_utilizations(
    client_expert_utilizations: list[dict[str, torch.Tensor] | None],
    client_data_weights: list[float],
) -> dict[str, torch.Tensor]:
    """Weighted average of per-layer utilizations across clients (for logging)."""
    out: dict[str, torch.Tensor] = {}
    if not client_expert_utilizations:
        return out

    layer_names = set()
    for d in client_expert_utilizations:
        if d:
            layer_names.update(d.keys())

    for layer_name in sorted(layer_names):
        num_experts = 0
        for d in client_expert_utilizations:
            if d and layer_name in d:
                num_experts = d[layer_name].shape[0]
                break
        if num_experts == 0:
            continue

        acc = torch.zeros(num_experts, dtype=torch.float32)
        total_w = 0.0
        for i, d in enumerate(client_expert_utilizations):
            if d and layer_name in d:
                util = d[layer_name].float()
                if util.shape[0] == num_experts:
                    acc += client_data_weights[i] * util
                    total_w += client_data_weights[i]
        if total_w > 0:
            out[layer_name] = acc / total_w
    return out


# ---------------------------------------------------------------------- #
# Public API
# ---------------------------------------------------------------------- #
def aggregate_ubsmoe(
    global_model: torch.nn.Module,
    client_state_dicts: list[dict[str, torch.Tensor]],
    *,
    client_data_sizes: list[int] | None = None,
    client_expert_utilizations: list[dict[str, torch.Tensor] | None] | None = None,
    client_top_k_values: list[int] | None = None,
    phi_min: float = -1.0,
    phi_max: float = 1.0,
    phi_momentum: float = 0.5,
    default_top_k: int = 8,
) -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    """Aggregate clients into ``global_model`` for one UB-SMoE round.

    Args:
        global_model: server model with the latest global parameters.
        client_state_dicts: list of full PEFT state dicts, one per participating client.
        client_data_sizes: per-client number of training examples (for p_c).
        client_expert_utilizations: per-client dict mapping ``layers.<i>.mlp``
            -> utilization tensor of shape ``(num_experts,)``.
        client_top_k_values: per-client K_c values.
        phi_min, phi_max, phi_momentum: phi update bounds and EMA momentum (zeta).
        default_top_k: K_c to assume when ``client_top_k_values`` is None.

    Returns:
        ``(global_model, layer_global_utilizations)``. ``layer_global_utilizations``
        is a dict mapping layer name -> averaged utilization across clients (used
        for logging and downstream analysis).
    """
    if not client_state_dicts:
        raise ValueError("aggregate_ubsmoe: no client state dicts provided")

    num_clients = len(client_state_dicts)
    original_device = next(global_model.parameters()).device
    global_model.cpu()
    global_dict = global_model.state_dict()

    if client_data_sizes is None or sum(client_data_sizes) <= 0:
        client_data_weights = [1.0 / num_clients] * num_clients
    else:
        total = sum(client_data_sizes)
        client_data_weights = [s / total for s in client_data_sizes]

    if client_top_k_values is None:
        client_top_k_values = [default_top_k] * num_clients
    if client_expert_utilizations is None:
        client_expert_utilizations = [None] * num_clients

    # 1) FedAvg for everything except expert tensors and phi.
    all_keys = set()
    for cd in client_state_dicts:
        all_keys.update(cd.keys())
    nonexpert_keys = [k for k in all_keys if "experts." not in k and not k.endswith(".phi")]
    _averaging(global_dict, client_state_dicts, nonexpert_keys, client_data_weights)

    # 2) Utilization-aware aggregation of expert tensors.
    expert_keys = [k for k in all_keys if "experts." in k and not k.endswith(".phi")]
    expert_keys_by_layer: dict[int, list[str]] = {}
    for key in expert_keys:
        match = re.search(r"layers\.(\d+)\.", key)
        if match:
            expert_keys_by_layer.setdefault(int(match.group(1)), []).append(key)

    if expert_keys_by_layer:
        _aggregate_expert_params_utilization_aware(
            global_dict,
            client_state_dicts,
            expert_keys_by_layer,
            client_expert_utilizations,
            client_data_weights,
            client_top_k_values,
        )

    # 3) phi update via tanh + EMA momentum.
    phi_keys = [k for k in global_dict if k.endswith(".phi")]
    if phi_keys:
        _aggregate_phi_parameters(
            global_dict,
            phi_keys,
            client_expert_utilizations,
            client_data_weights,
            client_top_k_values,
            phi_min=phi_min,
            phi_max=phi_max,
            phi_momentum=phi_momentum,
        )

    global_model.load_state_dict(global_dict)
    global_model.to(original_device)

    layer_global_utilizations = _compute_layer_global_utilizations(
        client_expert_utilizations, client_data_weights
    )
    return global_model, layer_global_utilizations


def compute_pseudo_gradient(
    prev_state: dict[str, torch.Tensor],
    curr_state: dict[str, torch.Tensor],
    eta: float,
    gamma_iters: int = 1,
) -> dict[str, torch.Tensor]:
    """Compute the universal pseudo-gradient G_tilde (paper Eq. 18).

        G_tilde = (Theta_prev - Theta_curr) / (eta * Gamma)

    Only computed for keys that contain ``experts.`` (the experts are where
    pseudo-gradients are needed to correct for non-activation). Phi and
    non-expert parameters are skipped — they are aggregated normally.

    Args:
        prev_state: global state at the start of the previous round.
        curr_state: global state after aggregation of the previous round.
        eta: server-side learning rate proxy (typically the client lr).
        gamma_iters: number of local iterations per round (paper Gamma).

    Returns:
        Dict mapping key -> pseudo-gradient tensor, on CPU.
    """
    if eta <= 0 or gamma_iters <= 0:
        raise ValueError(f"eta and gamma_iters must be positive, got {eta=} {gamma_iters=}")
    denom = float(eta * gamma_iters)

    pseudo_grads: dict[str, torch.Tensor] = {}
    for key in prev_state:
        if "experts." not in key:
            continue
        if key not in curr_state:
            continue
        prev = prev_state[key].detach().cpu().float()
        curr = curr_state[key].detach().cpu().float()
        if prev.shape != curr.shape:
            warnings.warn(f"compute_pseudo_gradient: shape mismatch for {key}; skipping")
            continue
        pseudo_grads[key] = (prev - curr) / denom
    return pseudo_grads
