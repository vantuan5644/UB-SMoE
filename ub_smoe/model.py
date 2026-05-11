"""DMR (Dynamic Modulated Routing) for OLMoE.

Subclasses upstream `transformers.models.olmoe.OlmoeSparseMoeBlock` to add:

* A learnable per-expert modulation vector ``phi`` (paper notation), kept in
  fp32 even when the rest of the model runs in bf16/fp16.
* Buffers ``expert_activations`` and ``total_tokens`` for utilization tracking.
* An additive, logit-space routing forward pass that preserves the top-``N_p``
  router choices and adds ``phi`` to the remaining experts before top-``K``
  selection (paper Eqs. 6-7).

Only the additive, training/inference unified variant from the research code
is kept. All other variants (convex / dirichlet sampling, FLAME rescaler,
k-adaptive scaling, per-K alpha heads) are dropped.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock

logger = logging.getLogger(__name__)


class DMRSparseMoeBlock(OlmoeSparseMoeBlock):
    """OLMoE sparse MoE block with Dynamic Modulated Routing (DMR).

    DMR forward pass:
      1. Compute raw router logits ``r = gate(x)``.
      2. Identify candidate set ``T = top-N_p(r)`` (size ``preserve_top_n``).
      3. Form modulated logits ``r' = r + phi``, then pin the candidate set:
         ``r'[T] = r[T] + phi_max`` so the router's preferred experts cannot
         be evicted by the modulation.
      4. Softmax to get routing probabilities.
      5. Top-``K_c`` selection (always keeping the candidate set first).
      6. Standard expert dispatch.

    Attributes:
        phi: ``nn.Parameter`` of shape ``(num_experts,)``, fp32. Initialized
            near zero, clamped to ``[phi_min, phi_max]``.
        phi_min, phi_max: clamping bounds (Python floats).
        preserve_top_n: ``N_p`` in the paper.
        expert_activations: buffer counting per-expert token assignments.
        total_tokens: scalar buffer counting tokens seen since last reset.
    """

    # Marker so callers can identify a patched block without isinstance imports
    is_dmr_block: bool = True

    def __init__(
        self,
        config,
        layer_idx: Optional[int] = None,
        phi_min: float = -1.0,
        phi_max: float = 1.0,
        preserve_top_n: int = 2,
    ) -> None:
        super().__init__(config)

        # The upstream block does not retain `config`; we keep our own reference
        # so DMR can read ``num_experts_per_tok`` at runtime (clients override it).
        self.config = config
        self.phi_min = float(phi_min)
        self.phi_max = float(phi_max)
        self.preserve_top_n = int(preserve_top_n)
        self.layer_idx = layer_idx

        # Buffers for utilization tracking (paper u_i).
        # Replace any base-class buffers of the same name to ensure correct dtype/shape.
        if "expert_activations" in self._buffers:
            del self._buffers["expert_activations"]
        if "total_tokens" in self._buffers:
            del self._buffers["total_tokens"]
        self.register_buffer(
            "expert_activations",
            torch.zeros(self.num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "total_tokens",
            torch.zeros((), dtype=torch.float32),
            persistent=False,
        )

        # phi parameter (paper symbol), per-expert, fp32, requires_grad=True.
        device = self.gate.weight.device if hasattr(self.gate, "weight") else None
        phi_init = torch.zeros(self.num_experts, device=device, dtype=torch.float32)
        if layer_idx is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(layer_idx) + 42)
            phi_init = phi_init + 0.01 * torch.randn(
                self.num_experts, generator=gen, dtype=torch.float32
            ).to(device=phi_init.device)
        phi_init.clamp_(min=self.phi_min, max=self.phi_max)
        self.phi = nn.Parameter(phi_init)

        # Tracks the experts selected in the most recent forward call. Used by
        # the pseudo-grad trainer to identify non-activated experts per step.
        self.latest_selected_experts: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ #
    # Keep phi in fp32 across dtype conversions (model.to(bf16) etc.).
    # ------------------------------------------------------------------ #
    def _apply(self, fn):
        super()._apply(fn)
        if isinstance(self.phi, nn.Parameter):
            self.phi.data = self.phi.data.to(torch.float32)
        return self

    # ------------------------------------------------------------------ #
    # Utilization tracking helpers
    # ------------------------------------------------------------------ #
    def get_expert_utilization(self) -> torch.Tensor:
        """Per-expert utilization u_i = activations_i / total_tokens.

        Returns zeros when no tokens have been seen yet.
        """
        if self.total_tokens.item() > 0:
            return self.expert_activations.float() / self.total_tokens.float()
        return self.expert_activations.clone()

    def reset_expert_activations(self) -> None:
        self.expert_activations.zero_()
        self.total_tokens.zero_()

    def check_and_fix_phi(self) -> None:
        """Replace NaN/Inf in phi with 0.0 and clamp to [phi_min, phi_max]."""
        with torch.no_grad():
            invalid = torch.isnan(self.phi) | torch.isinf(self.phi)
            if invalid.any():
                logger.warning(
                    "check_and_fix_phi: layer %s had %d invalid entries; resetting to 0.0",
                    self.layer_idx,
                    int(invalid.sum().item()),
                )
                self.phi.data[invalid] = 0.0
            self.phi.data.clamp_(min=self.phi_min, max=self.phi_max)

    # ------------------------------------------------------------------ #
    # DMR forward
    # ------------------------------------------------------------------ #
    def _current_top_k(self) -> int:
        """K_c = config.num_experts_per_tok at runtime (clients override it)."""
        if hasattr(self, "config") and hasattr(self.config, "num_experts_per_tok"):
            return int(self.config.num_experts_per_tok)
        return int(self.top_k)

    def _dmr_routing(
        self, router_logits: torch.Tensor, current_top_k: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (routing_weights, selected_experts) via additive DMR.

        Args:
            router_logits: ``(num_tokens, num_experts)`` raw gate output.
            current_top_k: ``K_c`` for the current forward.

        Returns:
            routing_weights: ``(num_tokens, current_top_k)`` softmax probs over the selected experts.
            selected_experts: ``(num_tokens, current_top_k)`` expert indices.
        """
        dtype = router_logits.dtype
        epsilon = 1e-3 if dtype == torch.bfloat16 else 1e-5

        preserve_top_n = max(0, min(self.preserve_top_n, current_top_k))
        logits = router_logits.float()

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            logger.warning("NaN/Inf in router logits at layer %s; uniform fallback", self.layer_idx)
            probs = torch.ones_like(logits) / self.num_experts
            w, idx = torch.topk(probs, current_top_k, dim=-1)
            return w.to(dtype), idx

        # Clamp phi for safe routing math.
        with torch.no_grad():
            if torch.isnan(self.phi).any() or torch.isinf(self.phi).any():
                self.phi.data.fill_(0.0)
        phi_safe = torch.clamp(self.phi, min=self.phi_min, max=self.phi_max)

        # Modulated logits: add phi to every expert, then pin the candidate set
        # (top-N_p of the raw router) by overriding their logits with the
        # raw logit + phi_max. This ensures the router's preferred experts
        # cannot be evicted by phi modulation, while non-preferred experts
        # can still be re-weighted to balance load.
        if preserve_top_n > 0 and preserve_top_n < current_top_k:
            top_n_logits, top_n_idx = torch.topk(logits, preserve_top_n, dim=-1)
            modulated = logits + phi_safe.unsqueeze(0)
            modulated.scatter_(1, top_n_idx, top_n_logits + self.phi_max)
        elif preserve_top_n >= current_top_k:
            # Preserving all top-K -> phi has no effect; fall back to raw router.
            modulated = logits
            top_n_idx = None
        else:
            modulated = logits + phi_safe.unsqueeze(0)
            top_n_idx = None

        # Numerically stable softmax.
        modulated = torch.clamp(modulated, min=-50.0, max=50.0)
        modulated = modulated - modulated.max(dim=-1, keepdim=True).values
        probs = F.softmax(modulated, dim=-1, dtype=torch.float32)

        if torch.isnan(probs).any() or torch.isinf(probs).any():
            logger.warning("NaN/Inf in routing probs at layer %s; uniform fallback", self.layer_idx)
            probs = torch.ones_like(probs) / self.num_experts
            with torch.no_grad():
                self.phi.data.fill_(0.0)

        probs = probs / (probs.sum(dim=-1, keepdim=True) + epsilon)

        # Top-K selection that always keeps the preserved candidate set first.
        if preserve_top_n > 0 and top_n_idx is not None and current_top_k > preserve_top_n:
            masked = probs.clone()
            masked.scatter_(1, top_n_idx, float("-inf"))
            _, rest_idx = torch.topk(masked, current_top_k - preserve_top_n, dim=-1)
            selected_experts = torch.cat([top_n_idx, rest_idx], dim=-1)
            routing_weights = torch.gather(probs, 1, selected_experts)
        elif preserve_top_n >= current_top_k and top_n_idx is None:
            # No phi influence path: use raw router probs (matches non-DMR baseline).
            base_probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            routing_weights, selected_experts = torch.topk(base_probs, current_top_k, dim=-1)
        else:
            routing_weights, selected_experts = torch.topk(probs, current_top_k, dim=-1)

        if self.norm_topk_prob:
            denom = routing_weights.sum(dim=-1, keepdim=True).clamp(min=epsilon)
            routing_weights = routing_weights / denom

        routing_weights = torch.clamp(routing_weights, min=0.0, max=10.0)
        invalid = torch.isnan(routing_weights) | torch.isinf(routing_weights)
        if invalid.any():
            routing_weights = torch.where(
                invalid,
                torch.full_like(routing_weights, 1.0 / current_top_k),
                routing_weights,
            )

        return routing_weights.to(dtype), selected_experts

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            self.check_and_fix_phi()

        batch_size, sequence_length, hidden_dim = hidden_states.shape
        x = hidden_states.view(-1, hidden_dim)

        router_logits = self.gate(x)
        current_top_k = self._current_top_k()

        routing_weights, selected_experts = self._dmr_routing(router_logits, current_top_k)
        routing_weights = routing_weights.to(hidden_states.dtype)

        if self.training:
            with torch.no_grad():
                expert_mask = F.one_hot(selected_experts, num_classes=self.num_experts).float()
                self.expert_activations += expert_mask.sum(dim=[0, 1])
                self.total_tokens += float(x.shape[0])

        # Used by PseudoGradTrainer to find non-activated experts per step.
        self.latest_selected_experts = selected_experts

        out = torch.zeros(
            (batch_size * sequence_length, hidden_dim),
            dtype=x.dtype,
            device=x.device,
        )
        expert_mask = F.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)
        for expert_idx in range(self.num_experts):
            idx, top_x = torch.where(expert_mask[expert_idx])
            if top_x.shape[0] == 0:
                continue
            current = x[top_x]
            w = routing_weights[top_x, idx, None]
            out.index_add_(0, top_x, (self.experts[expert_idx](current) * w).to(x.dtype))

        out = out.reshape(batch_size, sequence_length, hidden_dim)
        return out, router_logits


# ---------------------------------------------------------------------- #
# Module-level helpers
# ---------------------------------------------------------------------- #
def patch_olmoe_for_dmr(
    model: nn.Module,
    phi_min: float = -1.0,
    phi_max: float = 1.0,
    preserve_top_n: int = 2,
) -> nn.Module:
    """Replace every ``OlmoeSparseMoeBlock`` in ``model`` with ``DMRSparseMoeBlock``.

    Existing weights of the router gate and the experts are transferred
    in-place. The patched modules live on the same device and dtype as the
    originals (except phi, which is always fp32). Returns ``model`` for
    chaining.
    """
    # OLMoE places the MoE block at ``model.model.layers[i].mlp``.
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise ValueError("patch_olmoe_for_dmr: could not find model.model.layers — is this OLMoE?")

    for layer_idx, layer in enumerate(layers):
        old = getattr(layer, "mlp", None)
        if old is None or not isinstance(old, OlmoeSparseMoeBlock):
            continue
        if isinstance(old, DMRSparseMoeBlock):
            # Already patched; just refresh hyperparameters.
            old.phi_min = float(phi_min)
            old.phi_max = float(phi_max)
            old.preserve_top_n = int(preserve_top_n)
            continue

        # Upstream `OlmoeSparseMoeBlock` doesn't expose `.config`; pull it from
        # the parent model instead.
        block_config = getattr(old, "config", None) or model.config
        new = DMRSparseMoeBlock(
            block_config,
            layer_idx=layer_idx,
            phi_min=phi_min,
            phi_max=phi_max,
            preserve_top_n=preserve_top_n,
        )
        new.load_state_dict(old.state_dict(), strict=False)
        # Match device/dtype of the original block (phi will be re-pinned to fp32 by _apply).
        any_param = next(old.parameters(), None)
        if any_param is not None:
            new.to(device=any_param.device, dtype=any_param.dtype)
        layer.mlp = new

    return model


def check_and_fix_phi(model: nn.Module) -> int:
    """Run :meth:`DMRSparseMoeBlock.check_and_fix_phi` on every patched block.

    Returns the number of blocks visited (useful for sanity checks).
    """
    count = 0
    for module in model.modules():
        if isinstance(module, DMRSparseMoeBlock):
            module.check_and_fix_phi()
            count += 1
    return count
