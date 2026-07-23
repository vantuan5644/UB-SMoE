"""Config dataclass for UB-SMoE training."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class UBSMoEConfig:
    """Configuration for UB-SMoE federated fine-tuning.

    Fields mirror the paper notation:
      - phi: per-expert modulation parameter (logit-space additive bias)
      - K_c: per-client sparsity (number of activated experts per token)
      - rho_c = sqrt(K_bar / K_c): per-client pseudo-gradient scale
    """

    # Base model
    model_name_or_path: str = "allenai/OLMoE-1B-7B-0924"
    torch_dtype: str = "bfloat16"

    # Data
    data_path: str = "data/commonsense/commonsense_15k.json"
    num_clients: int = 8
    val_ratio: float = 0.0
    max_seq_length: int = 512

    # Federated learning
    num_rounds: int = 20
    participation_ratio: float = 1.0
    seed: int = 42

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    # Heterogeneous sparsity (per-client K_c)
    hetero_top_k: tuple[int, ...] = (1, 2, 4, 8)
    max_topk: int = 8

    # DMR (Dynamic Modulated Routing)
    use_dmr: bool = True
    phi_min: float = -1.0
    phi_max: float = 1.0
    preserve_top_n: int = 2  # N_p in the paper

    # phi server-side update (paper Eqs. 9-10)
    phi_momentum: float = 0.5  # zeta in the paper

    # Pseudo-Gradient (paper Eq. 18)
    use_pseudo_grad: bool = True
    pseudo_grad_eta: float = 1e-4
    pseudo_grad_gamma_iters: int = 1
    pg_relative_scale: float = 0.1

    # Training
    learning_rate: float = 3e-4
    learning_rate_phi: float = 1e-3
    batch_size: int = 4
    grad_accum_steps: int = 4
    num_train_epochs: int = 1
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.03
    router_aux_loss_coef: float = 0.01

    # IO
    output_dir: str = "outputs"
    exp_name: str = "ubsmoe_commonsense"
    project_name: str = "UB-SMoE"
    use_wandb: bool = False

    # Eval
    eval_every_rounds: int = 0  # 0 = only at end
    eval_datasets: tuple[str, ...] = (
        "boolq",
        "piqa",
        "social_i_qa",
        "hellaswag",
        "winogrande",
        "ARC-Challenge",
        "ARC-Easy",
        "openbookqa",
    )
