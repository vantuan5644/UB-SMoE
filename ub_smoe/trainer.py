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
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.pseudo_gradients = pseudo_gradients or {}
        self.client_top_k = max(1, int(client_top_k))
        self.rho_c = math.sqrt(max(1e-8, float(k_bar)) / float(self.client_top_k))
        if self.pseudo_gradients:
            logger.info(
                "PseudoGradTrainer: %d pseudo-grad tensors, K_c=%d, rho_c=%.4f",
                len(self.pseudo_gradients),
                self.client_top_k,
                self.rho_c,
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
        """For every non-activated expert in this step, add rho_c * G_tilde to its grads.

        We iterate DMR blocks and read ``latest_selected_experts`` (set by
        :meth:`DMRSparseMoeBlock.forward`). For each expert index not in that
        set, we add the scaled pseudo-gradient to every trainable parameter
        that lives under ``<block_name>.experts.<expert_idx>.*``.
        """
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
                        if param.grad is None:
                            param.grad = scaled.clone()
                        else:
                            param.grad.add_(scaled)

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
