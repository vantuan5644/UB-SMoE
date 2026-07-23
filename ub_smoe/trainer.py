"""Trainers for UB-SMoE.

Two thin wrappers around HF's ``Trainer``:

* :class:`RouterAuxLossTrainer` -- enables ``output_router_logits=True`` so HF
  computes the standard load-balancing auxiliary loss when
  ``config.router_aux_loss_coef > 0``.

* :class:`PseudoGradTrainer` -- after the standard backward pass, injects
  ``rho_c * G_tilde`` into the gradient of every non-activated expert.
  ``rho_c = sqrt(K_bar / K_c)`` (paper Eq. 18 scaling), which boosts the
  pseudo-gradient signal for clients with smaller K_c so all clients
  contribute comparable updates to the shared expert pool.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
from transformers import Trainer

from .model import DMRSparseMoeBlock

logger = logging.getLogger(__name__)


class RouterAuxLossTrainer(Trainer):
    """Trainer that enables router auxiliary loss when configured."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if (
            hasattr(model, "config")
            and getattr(model.config, "router_aux_loss_coef", 0.0) > 0
        ):
            inputs["output_router_logits"] = True
        return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)


class PseudoGradTrainer(RouterAuxLossTrainer):
    """Trainer that injects rho_c * G_tilde into non-activated experts' gradients.

    Args:
        pseudo_gradients: dict mapping full parameter name -> pseudo-gradient
            tensor, as returned by :func:`ub_smoe.aggregator.compute_pseudo_gradient`.
            If ``None``, this trainer behaves like a vanilla router-aux-loss trainer.
        client_top_k: ``K_c`` for the current client.
        k_bar: ``K_bar = sum_c p_c * K_c`` for the current round. Used together
            with ``client_top_k`` to compute ``rho_c = sqrt(K_bar / K_c)``.
    """

    def __init__(
        self,
        *args: Any,
        pseudo_gradients: dict[str, torch.Tensor] | None = None,
        client_top_k: int,
        k_bar: float,
        pg_relative_scale: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.pseudo_gradients = pseudo_gradients or {}
        self.client_top_k = max(1, int(client_top_k))
        self.rho_c = math.sqrt(max(1e-8, float(k_bar)) / float(self.client_top_k))
        self.pg_relative_scale = max(0.0, float(pg_relative_scale))
        self._pg_microstep = 0
        self._cached_real_grad_norm = 0.0
        if self.pseudo_gradients:
            logger.info(
                "PseudoGradTrainer: %d pseudo-grad tensors, K_c=%d, rho_c=%.4f, pg_relative_scale=%.3g",
                len(self.pseudo_gradients),
                self.client_top_k,
                self.rho_c,
                self.pg_relative_scale,
            )

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        inputs = self._prepare_inputs(inputs)

        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)

        if self.args.n_gpu > 1:
            loss = loss.mean()

        self.accelerator.backward(loss)

        if self.pseudo_gradients:
            self._apply_pseudo_grads(model)

        return loss.detach() / self.args.gradient_accumulation_steps

    # ------------------------------------------------------------------ #
    # Pseudo-gradient injection
    # ------------------------------------------------------------------ #
    def _apply_pseudo_grads(self, model: torch.nn.Module) -> None:
        """Add the pseudo-gradient to every non-activated expert's grads this step.

        We iterate DMR blocks and read ``latest_selected_experts`` (set by
        :meth:`DMRSparseMoeBlock.forward`), then take the scaled pseudo-gradient of
        every trainable parameter under ``<block_name>.experts.<expert_idx>.*``.
        With ``pg_relative_scale > 0`` writes are deferred and the whole injection
        is rescaled together (:meth:`_rescale_and_add`); otherwise each
        ``rho_c * G_tilde`` is written straight onto ``.grad``.
        """
        scale_to_norm = self._pg_target_norm(model) if self.pg_relative_scale > 0 else None
        pending: list[tuple[torch.nn.Parameter, torch.Tensor]] | None = (
            [] if scale_to_norm is not None else None
        )
        with torch.no_grad():
            for name, module in model.named_modules():
                if not isinstance(module, DMRSparseMoeBlock):
                    continue
                selected = getattr(module, "latest_selected_experts", None)
                if selected is None or selected.numel() == 0:
                    continue

                activated = set(torch.unique(selected).tolist())
                non_activated = [
                    e for e in range(module.num_experts) if e not in activated
                ]
                if not non_activated:
                    continue

                # Build a name->param map once for this block so we can match
                # both base-weight names and PEFT lora_A/lora_B inserts.
                param_map: dict[str, torch.nn.Parameter] = {
                    pname: p
                    for pname, p in model.named_parameters()
                    if pname.startswith(name + ".experts.") and p.requires_grad
                }

                for expert_idx in non_activated:
                    prefix = f"{name}.experts.{expert_idx}."
                    matched = {pn: p for pn, p in param_map.items() if pn.startswith(prefix)}
                    if not matched:
                        continue

                    for pname, param in matched.items():
                        # Find the corresponding pseudo-grad. We try the exact
                        # name first, then progressively strip PEFT-style
                        # adapter suffixes so a state dict captured at the
                        # base-expert level still matches the lora_* params.
                        pg = self._lookup_pseudo_grad(pname)
                        if pg is None:
                            continue

                        scaled = pg.to(param.device, dtype=param.dtype) * self.rho_c
                        if pending is not None:
                            pending.append((param, scaled))
                        elif param.grad is None:
                            param.grad = scaled.clone()
                        else:
                            param.grad.add_(scaled)

        if pending is not None:
            self._rescale_and_add(pending, scale_to_norm)

    def _pg_target_norm(self, model: torch.nn.Module) -> float:
        """Target Frobenius norm for this micro-batch's PG: ``pg_relative_scale`` x real grad norm.

        Measured once per gradient-accumulation cycle, on the cycle's first micro-batch: the Trainer
        zeroes grads after each optimizer step, so only then does ``.grad`` hold the real gradient
        alone (uncontaminated by PG injected into later micro-batches). Reusing it for the rest of
        the cycle keeps ``pg_relative_scale`` meaning PG's share of the accumulated gradient rather
        than compounding once per micro-batch.
        """
        accum = max(1, int(getattr(self.args, "gradient_accumulation_steps", 1) or 1))
        if self._pg_microstep % accum == 0:
            sq = 0.0
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    sq += float(p.grad.detach().float().pow(2).sum())
            self._cached_real_grad_norm = math.sqrt(sq)
        self._pg_microstep += 1
        return self.pg_relative_scale * self._cached_real_grad_norm

    @staticmethod
    def _rescale_and_add(
        pending: list[tuple[torch.nn.Parameter, torch.Tensor]], scale_to_norm: float
    ) -> None:
        """Rescale the whole deferred injection to total norm ``scale_to_norm``, then add onto grads.

        A total rescale rather than a per-element clip preserves PG's direction while fixing its
        magnitude; the per-client ``rho_c`` constant cancels under it. Deferred because the factor
        is only known once the whole batch's PG has been collected.
        """
        if not pending:
            return
        sq = sum(float(g.detach().float().pow(2).sum()) for _, g in pending)
        norm = math.sqrt(sq)
        alpha = (scale_to_norm / norm) if norm > 0.0 else 0.0
        for param, g in pending:
            g = g.mul_(alpha)
            if param.grad is None:
                param.grad = g
            else:
                param.grad.add_(g)

    def _lookup_pseudo_grad(self, param_name: str) -> torch.Tensor | None:
        """Find a pseudo-gradient tensor for ``param_name``.

        Falls back through common PEFT name mutations
        (``.lora_A.default.weight`` <-> ``.weight``) so that a pseudo-grad
        captured at the base layer can still match a LoRA-wrapped parameter
        of the same shape.
        """
        if param_name in self.pseudo_gradients:
            return self.pseudo_gradients[param_name]

        # Drop common PEFT-injected segments like ".base_layer", ".default",
        # ".lora_A", ".lora_B" to find the matching base name.
        stripped = param_name
        for segment in (".base_layer", ".default", ".lora_A", ".lora_B"):
            stripped = stripped.replace(segment, "")
        if stripped != param_name and stripped in self.pseudo_gradients:
            return self.pseudo_gradients[stripped]
        return None
