"""Command-line entry point for UB-SMoE federated fine-tuning.

Single subcommand: ``train``. Eval is exposed via :mod:`ub_smoe.eval` separately
so you can run it against any saved checkpoint without re-running training.

Run::

    python -m ub_smoe.cli train \\
        --model allenai/OLMoE-1B-7B-0924 \\
        --data_path data/commonsense/commonsense_15k.json \\
        --num_clients 8 --rounds 20 \\
        --hetero_top_k 1 2 4 8 \\
        --output_dir outputs --exp_name ubsmoe_demo
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import UBSMoEConfig
from .federated import FederatedTrainer
from .utils import setup_cache_dirs


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ub_smoe", description="UB-SMoE federated fine-tuning.")

    # Model
    p.add_argument("--model", dest="model_name_or_path", default="allenai/OLMoE-1B-7B-0924")
    p.add_argument("--torch_dtype", default="bfloat16", choices=list({"bfloat16", "float16", "float32", "bf16", "fp16", "fp32"}))

    # Data
    p.add_argument("--data_path", default="data/commonsense/commonsense_15k.json")
    p.add_argument("--max_seq_length", type=int, default=512)

    # FL
    p.add_argument("--num_clients", type=int, default=8)
    p.add_argument("--rounds", dest="num_rounds", type=int, default=20)
    p.add_argument("--participation_ratio", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    # LoRA
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    # SMoE heterogeneity
    p.add_argument("--hetero_top_k", type=int, nargs="+", default=[1, 2, 4, 8],
                   help="K_c sweep, round-robin over clients (e.g. 1 2 4 8).")
    p.add_argument("--max_topk", type=int, default=8)

    # UB-SMoE
    p.add_argument("--use_dmr", action="store_true", default=True)
    p.add_argument("--no_dmr", dest="use_dmr", action="store_false")
    p.add_argument("--phi_min", type=float, default=-1.0)
    p.add_argument("--phi_max", type=float, default=1.0)
    p.add_argument("--preserve_top_n", type=int, default=2, help="N_p in the paper.")
    p.add_argument("--phi_momentum", type=float, default=0.5, help="zeta in paper Eq. 10.")
    p.add_argument("--use_pseudo_grad", action="store_true", default=True)
    p.add_argument("--no_pseudo_grad", dest="use_pseudo_grad", action="store_false")
    p.add_argument("--pseudo_grad_eta", type=float, default=1e-4)
    p.add_argument("--pseudo_grad_gamma_iters", type=int, default=1)
    p.add_argument("--pg_relative_scale", type=float, default=0.1,
                   help="Rescale each micro-batch's injected pseudo-gradient so its total "
                        "Frobenius norm is this fraction of the concurrent real gradient norm "
                        "(default 0.1). Makes PG independent of lr, batch size, step count and "
                        "optimizer. Set 0 for legacy absolute scaling.")

    # Training
    p.add_argument("--lr", dest="learning_rate", type=float, default=3e-4)
    p.add_argument("--lr_phi", dest="learning_rate_phi", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--epochs", dest="num_train_epochs", type=int, default=1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--router_aux_loss_coef", type=float, default=0.01)

    # IO
    p.add_argument("--output_dir", default="outputs")
    p.add_argument("--exp_name", default="ubsmoe_commonsense")
    p.add_argument("--project_name", default="UB-SMoE")
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--eval_every_rounds", type=int, default=0)

    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _config_from_args(args: argparse.Namespace) -> UBSMoEConfig:
    return UBSMoEConfig(
        model_name_or_path=args.model_name_or_path,
        torch_dtype=args.torch_dtype,
        data_path=args.data_path,
        max_seq_length=args.max_seq_length,
        num_clients=args.num_clients,
        num_rounds=args.num_rounds,
        participation_ratio=args.participation_ratio,
        seed=args.seed,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        hetero_top_k=tuple(args.hetero_top_k),
        max_topk=args.max_topk,
        use_dmr=args.use_dmr,
        phi_min=args.phi_min,
        phi_max=args.phi_max,
        preserve_top_n=args.preserve_top_n,
        phi_momentum=args.phi_momentum,
        use_pseudo_grad=args.use_pseudo_grad,
        pseudo_grad_eta=args.pseudo_grad_eta,
        pseudo_grad_gamma_iters=args.pseudo_grad_gamma_iters,
        pg_relative_scale=args.pg_relative_scale,
        learning_rate=args.learning_rate,
        learning_rate_phi=args.learning_rate_phi,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_train_epochs=args.num_train_epochs,
        max_grad_norm=args.max_grad_norm,
        warmup_ratio=args.warmup_ratio,
        router_aux_loss_coef=args.router_aux_loss_coef,
        output_dir=args.output_dir,
        exp_name=args.exp_name,
        project_name=args.project_name,
        use_wandb=args.use_wandb,
        eval_every_rounds=args.eval_every_rounds,
    )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    setup_cache_dirs()

    config = _config_from_args(args)
    trainer = FederatedTrainer(config)
    trainer.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
