#!/usr/bin/env bash
# Reproduce UB-SMoE on Commonsense-15K
#
# Usage:
#   bash scripts/run_ubsmoe_commonsense.sh --rounds 1 \    # smoke run
#       --num_clients 2 --batch_size 1 --grad_accum_steps 1
set -euo pipefail

# Load .env if present (HF caches, wandb, tmp dirs).
if [ -f .env ]; then
    set -o allexport
    # shellcheck disable=SC1091
    source .env
    set +o allexport
fi

EXP_NAME=${EXP_NAME:-"ubsmoe_commonsense_$(date +%Y%m%d_%H%M%S)"}
OUTPUT_DIR=${OUTPUT_DIR:-"outputs"}
DATA_PATH=${DATA_PATH:-"data/commonsense/commonsense_15k.json"}
MODEL=${MODEL:-"allenai/OLMoE-1B-7B-0924"}

python -m ub_smoe.cli \
    --model "$MODEL" \
    --data_path "$DATA_PATH" \
    --num_clients 8 \
    --rounds 20 \
    --participation_ratio 1.0 \
    --hetero_top_k 1 2 4 8 \
    --max_topk 8 \
    --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
    --phi_min -1.0 --phi_max 1.0 --preserve_top_n 2 --phi_momentum 0.5 \
    --use_pseudo_grad --pseudo_grad_eta 1e-4 --pseudo_grad_gamma_iters 1 \
    --pg_relative_scale 0.1 \
    --lr 3e-4 --lr_phi 1e-3 \
    --batch_size 4 --grad_accum_steps 4 --epochs 1 \
    --max_grad_norm 1.0 --warmup_ratio 0.03 --router_aux_loss_coef 0.01 \
    --torch_dtype bfloat16 \
    --output_dir "$OUTPUT_DIR" --exp_name "$EXP_NAME" \
    --seed 42 \
    "$@"
