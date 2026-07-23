"""Federated trainer for UB-SMoE.

1. Sample ``participation_ratio * num_clients`` clients.
2. For each client:
     a. Deep-copy the global (CPU) model, override ``num_experts_per_tok`` to
        the client's ``K_c``, attach LoRA, unfreeze ``phi``.
     b. Run :class:`ub_smoe.trainer.PseudoGradTrainer` on the client shard.
        First round has no pseudo-grad cache, so it acts as a vanilla
        router-aux-loss trainer.
     c. Save the merged state dict + per-layer expert utilization.
3. Call :func:`ub_smoe.aggregator.aggregate_ubsmoe` on the collected client
   states + utilizations + ``K_c`` values.
4. Compute the universal pseudo-gradient ``G_tilde`` = (prev - curr) /
   (eta * gamma), to be injected next round.
5. (Optional) periodic eval + checkpoint.
"""

from __future__ import annotations

import gc
import logging
import os
from copy import deepcopy
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    get_linear_schedule_with_warmup,
)

from .aggregator import aggregate_ubsmoe, compute_pseudo_gradient
from .config import UBSMoEConfig
from .data import load_commonsense, split_for_clients
from .model import DMRSparseMoeBlock, check_and_fix_phi, patch_olmoe_for_dmr
from .trainer import PseudoGradTrainer
from .utils import (
    assign_client_top_k,
    collect_expert_utilizations,
    compute_k_bar,
    reset_expert_activations,
    seed_everything,
)

logger = logging.getLogger(__name__)


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def _get_torch_dtype(name: str) -> torch.dtype:
    return _DTYPE_MAP.get(name.lower(), torch.bfloat16)


class FederatedTrainer:
    """Server-side orchestrator for UB-SMoE federated fine-tuning.

    Args:
        config: :class:`UBSMoEConfig` with all run-level settings.
    """

    def __init__(self, config: UBSMoEConfig) -> None:
        self.config = config
        seed_everything(config.seed)

        self.torch_dtype = _get_torch_dtype(config.torch_dtype)

        logger.info("Loading base model: %s", config.model_name_or_path)
        base_cfg = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=True)
        if hasattr(base_cfg, "router_aux_loss_coef"):
            base_cfg.router_aux_loss_coef = float(config.router_aux_loss_coef)
        if hasattr(base_cfg, "num_experts_per_tok"):
            base_cfg.num_experts_per_tok = int(config.max_topk)

        self.global_model = AutoModelForCausalLM.from_pretrained(
            config.model_name_or_path,
            config=base_cfg,
            torch_dtype=self.torch_dtype,
            device_map="cpu",
            trust_remote_code=True,
        )
        if config.use_dmr:
            patch_olmoe_for_dmr(
                self.global_model,
                phi_min=config.phi_min,
                phi_max=config.phi_max,
                preserve_top_n=config.preserve_top_n,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name_or_path, trust_remote_code=True, use_fast=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"

        logger.info("Loading dataset: %s", config.data_path)
        self.dataset = load_commonsense(
            config.data_path,
            self.tokenizer,
            max_seq_length=config.max_seq_length,
            seed=config.seed,
        )
        self.client_shards = split_for_clients(
            self.dataset, config.num_clients, seed=config.seed
        )

        # Per-client K_c via round-robin mod over hetero_top_k.
        self.client_top_k: list[int] = assign_client_top_k(
            config.num_clients, config.hetero_top_k
        )
        logger.info("Per-client K_c: %s", self.client_top_k)

        # Pseudo-grad cache: filled at the end of each round, consumed in the next.
        self._pseudo_grads: dict[str, torch.Tensor] = {}

        os.makedirs(config.output_dir, exist_ok=True)
        self.run_dir = os.path.join(config.output_dir, config.exp_name)
        os.makedirs(self.run_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Round driver
    # ------------------------------------------------------------------ #
    def run(self) -> None:
        rng = np.random.default_rng(self.config.seed)

        for round_num in range(self.config.num_rounds):
            logger.info("=" * 70)
            logger.info("Round %d / %d", round_num + 1, self.config.num_rounds)

            participating = self._sample_clients(rng)
            logger.info("Participating clients (%d): %s", len(participating), participating)

            # Snapshot pre-round global expert state for pseudo-gradient computation.
            prev_state = {
                k: v.detach().cpu().clone()
                for k, v in self.global_model.state_dict().items()
                if "experts." in k
            }

            client_states: list[dict[str, torch.Tensor]] = []
            client_utils: list[dict[str, torch.Tensor] | None] = []
            client_top_k_used: list[int] = []
            client_data_sizes: list[int] = []

            for client_id in participating:
                state, utils, K_c, n = self._train_client(client_id, round_num)
                client_states.append(state)
                client_utils.append(utils)
                client_top_k_used.append(K_c)
                client_data_sizes.append(n)
                # Free memory between clients.
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Aggregate.
            self.global_model, _ = aggregate_ubsmoe(
                self.global_model,
                client_states,
                client_data_sizes=client_data_sizes,
                client_expert_utilizations=client_utils,
                client_top_k_values=client_top_k_used,
                phi_min=self.config.phi_min,
                phi_max=self.config.phi_max,
                phi_momentum=self.config.phi_momentum,
                default_top_k=self.config.max_topk,
            )
            check_and_fix_phi(self.global_model)

            # Compute pseudo-grads for next round.
            if self.config.use_pseudo_grad:
                curr_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.global_model.state_dict().items()
                    if "experts." in k
                }
                self._pseudo_grads = compute_pseudo_gradient(
                    prev_state,
                    curr_state,
                    eta=self.config.pseudo_grad_eta,
                    gamma_iters=self.config.pseudo_grad_gamma_iters,
                )
                logger.info("Cached %d pseudo-grad tensors for round %d", len(self._pseudo_grads), round_num + 2)

            self._save_checkpoint(round_num)

            if (
                self.config.eval_every_rounds > 0
                and (round_num + 1) % self.config.eval_every_rounds == 0
            ):
                self._eval_round(round_num)

    # ------------------------------------------------------------------ #
    # Client training
    # ------------------------------------------------------------------ #
    def _sample_clients(self, rng: np.random.Generator) -> list[int]:
        n_active = max(1, int(round(self.config.num_clients * self.config.participation_ratio)))
        return sorted(rng.choice(self.config.num_clients, size=n_active, replace=False).tolist())

    def _train_client(
        self, client_id: int, round_num: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None, int, int]:
        """Train one client. Returns ``(state_dict, expert_utils, K_c, n_examples)``."""
        K_c = int(self.client_top_k[client_id])
        shard = self.client_shards[client_id]
        n_examples = len(shard)
        logger.info(
            "Client %d: K_c=%d, n=%d, round=%d",
            client_id, K_c, n_examples, round_num + 1,
        )

        # Deep-copy the global model so client updates don't touch the server copy.
        client_model = deepcopy(self.global_model)
        client_model.config.num_experts_per_tok = K_c
        # K_bar = sum_c p_c * K_c (uniform p_c across participating == 1/N).
        # We use the static client_top_k schedule (all clients) so K_bar is stable round-to-round.
        client_weights = [1.0 / self.config.num_clients] * self.config.num_clients
        k_bar = compute_k_bar(self.client_top_k, client_weights)

        # PEFT LoRA wrap.
        peft_cfg = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=list(self.config.lora_target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        client_model = get_peft_model(client_model, peft_cfg)

        # Unfreeze phi parameters (PEFT freezes everything that isn't LoRA).
        phi_params: list[torch.nn.Parameter] = []
        for module in client_model.modules():
            if isinstance(module, DMRSparseMoeBlock):
                module.phi.requires_grad = True
                phi_params.append(module.phi)

        # Reset utilization buffers so we measure THIS client's load distribution.
        reset_expert_activations(client_model)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        client_model.to(device)

        # Two-group optimizer: LoRA (and others) at config.learning_rate,
        # phi at config.learning_rate_phi with no weight decay.
        lora_params = [
            p for n, p in client_model.named_parameters()
            if p.requires_grad and "phi" not in n.split(".")[-1]
        ]
        optimizer = AdamW(
            [
                {"params": lora_params, "lr": self.config.learning_rate, "weight_decay": 0.0},
                {"params": phi_params, "lr": self.config.learning_rate_phi, "weight_decay": 0.0, "eps": 1e-2},
            ]
        )

        total_steps = max(
            1,
            (n_examples * self.config.num_train_epochs) // max(1, self.config.batch_size * self.config.grad_accum_steps),
        )
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        client_run_dir = os.path.join(self.run_dir, f"round_{round_num}/client_{client_id}")
        training_args = TrainingArguments(
            output_dir=client_run_dir,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.grad_accum_steps,
            learning_rate=self.config.learning_rate,
            max_grad_norm=self.config.max_grad_norm,
            warmup_ratio=self.config.warmup_ratio,
            logging_steps=10,
            save_strategy="no",
            evaluation_strategy="no",
            report_to=["wandb"] if self.config.use_wandb else [],
            run_name=f"{self.config.exp_name}/r{round_num}/c{client_id}",
            bf16=self.torch_dtype == torch.bfloat16,
            fp16=self.torch_dtype == torch.float16,
            seed=self.config.seed,
            remove_unused_columns=False,
        )

        trainer = PseudoGradTrainer(
            model=client_model,
            args=training_args,
            train_dataset=shard,
            tokenizer=self.tokenizer,
            optimizers=(optimizer, scheduler),
            pseudo_gradients=self._pseudo_grads,
            client_top_k=K_c,
            k_bar=k_bar,
            pg_relative_scale=self.config.pg_relative_scale,
        )
        trainer.train()

        # Collect utilization before merge (DMRSparseMoeBlock is still in place).
        utilization = collect_expert_utilizations(client_model)

        # Merge LoRA into base so the returned state is directly comparable
        # to the global model's parameters (no PEFT name prefixes).
        merged = client_model.merge_and_unload()
        merged.cpu()
        state = {k: v.detach().cpu() for k, v in merged.state_dict().items()}

        # Cleanup.
        del client_model, merged, trainer, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return state, utilization, K_c, n_examples

    # ------------------------------------------------------------------ #
    # Checkpoint + eval
    # ------------------------------------------------------------------ #
    def _save_checkpoint(self, round_num: int) -> None:
        ckpt_dir = os.path.join(self.run_dir, f"round_{round_num}")
        os.makedirs(ckpt_dir, exist_ok=True)
        self.global_model.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)
        logger.info("Saved checkpoint -> %s", ckpt_dir)

    def _eval_round(self, round_num: int) -> None:
        """Run commonsense evaluation on the current global model."""
        from .eval import evaluate_commonsense  # local import to avoid heavy deps when unused

        ckpt_dir = os.path.join(self.run_dir, f"round_{round_num}")
        out_csv = os.path.join(self.run_dir, "eval_results.csv")
        for ds in self.config.eval_datasets:
            data_path = os.path.join(os.path.dirname(self.config.data_path), f"{ds}/test.json")
            if not os.path.exists(data_path):
                logger.warning("Eval data not found: %s; skipping", data_path)
                continue
            try:
                acc = evaluate_commonsense(
                    ckpt_dir,
                    dataset_name=ds,
                    data_path=data_path,
                    batch_size=self.config.batch_size,
                    output_csv=out_csv,
                )
                logger.info("[round %d][%s] acc=%.4f", round_num + 1, ds, acc)
            except Exception:  # noqa: BLE001
                logger.exception("Eval failed for %s", ds)
