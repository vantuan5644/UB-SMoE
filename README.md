# UB-SMoE

Implementation for **"UB-SMoE: Universally Balanced Sparse Mixture-of-Experts for Resource-adaptive Federated Fine-tuning of Foundation Models"**,
accepted at the **Forty-Third International Conference on Machine Learning (ICML 2026)**.

<p align="center">
  <img src="figures/UB-SMoE.png" alt="UB-SMoE method overview" width="900"/>
</p>

## Abstract

Heterogeneous LoRA-rank methods address system heterogeneity in federated
fine-tuning of foundation models by assigning client-specific ranks based on
computational capabilities. However, these methods achieve only marginal
computational savings, as dense feed-forward computations dominate. Sparse
Mixture-of-Experts (SMoE) provides a promising alternative through conditional
computation, yet we identify that its naive application to heterogeneous
federated settings introduces two critical discordances: (i) expert utilization
imbalance and (ii) non-differentiability of Top-$K$ routing. Our convergence
analysis demonstrates that these discordances lead to degraded convergence,
particularly for resource-constrained clients. To address these challenges, we
propose **Universally Balanced Sparse Mixture-of-Experts (UB-SMoE)**, which
introduces **Dynamic Modulated Routing (DMR)** to rebalance expert utilization,
and **Universal Pseudo-Gradient (PG)** to reconstruct learning signals for
non-activated experts. These mechanisms form a self-reinforcing cycle that
maintains expert viability across heterogeneous clients. Experiments on
benchmarks show that UB-SMoE achieves up to **45.0% computational reduction on
low-resource clients while improving their performance by 8.7×** compared to
existing heterogeneous LoRA-rank methods.

## Method overview

UB-SMoE federated fine-tunes a sparse-MoE foundation model (e.g., OLMoE-1B-7B) across
clients with **heterogeneous compute budgets** (each client uses its own
$K_c = \lfloor K_{\max} \cdot \beta_c \rfloor$ activated experts per token).
Three components keep the global expert pool balanced despite this
heterogeneity:

- **Dynamic Modulated Routing (DMR)** — a learnable per-expert bias $\phi$ that
  rebalances load while preserving the router's top-$N_p$ choices.
- **Server-side $\phi$ update** —
  $\phi_i \leftarrow (1-\zeta)\,\tanh\!\bigl(u^{\star}/u_i - 1\bigr) + \zeta\,\phi_i^{\text{prev}}$,
  driving over-/under-utilized experts toward the uniform target
  $u^{\star} = \bar{K}/M$.
- **Universal Pseudo-Gradient** — every non-activated expert on a low-$K_c$
  client receives $\rho_c \cdot \tilde{G}$ where $\rho_c = \sqrt{\bar{K}/K_c}$,
  so the shared expert pool is updated consistently across heterogeneous
  budgets.

## Quickstart

```bash
# 1. Create the env (uv recommended; pip works too).
uv sync && source .venv/bin/activate
# or:
pip install -e .

# 2. Configure caches (HF / wandb / tmp).
cp .env.example .env
# Edit .env: HF_HOME, HF_HUB_CACHE, WANDB_DIR, TMPDIR.

# 3. Get Commonsense-15K.
#    Follow https://github.com/AGI-Edgerunners/LLM-Adapters and place the
#    combined training file at data/commonsense/commonsense_15k.json plus the
#    eight per-dataset test splits under data/commonsense/<dataset>/test.json.

# 4. Run the main paper config (8 clients, K_c in {1,2,4,8}, 20 rounds).
bash scripts/run_ubsmoe_commonsense.sh
```

## Reproducing the paper

The defaults in `scripts/run_ubsmoe_commonsense.sh` match the main configuration
reported in the paper:

| Setting | Value |
|---|---|
| Base model | `allenai/OLMoE-1B-7B-0924` |
| Clients | 8 |
| $K_c$ schedule | round-robin over $\{1, 2, 4, 8\}$ |
| $K_{\max}$ | 8 |
| LoRA rank / $\alpha$ / dropout | 16 / 32 / 0.05 |
| Rounds | 20 |
| Participation | 1.0 |
| LR (LoRA) | $3\times10^{-4}$ |
| LR ($\phi$) | $1\times10^{-3}$ |
| Batch $\times$ grad-accum | $4 \times 4$ |
| $\phi$ bounds | $[-1.0,\,1.0]$ |
| $\phi$ momentum ($\zeta$) | $0.5$ |
| $N_p$ (preserved top) | $2$ |
| Pseudo-grad $\eta$ | $1\times10^{-4}$ |
| Router aux loss | $0.01$ |
| `torch_dtype` | bf16 |

Quick run:

```bash
bash scripts/run_ubsmoe_commonsense.sh \
    --rounds 1 --num_clients 2 --batch_size 1 --grad_accum_steps 1
```

Evaluate a checkpoint on the eight Commonsense datasets:

```bash
python -m ub_smoe.eval --help     # see arguments
```

## Package layout

```
ub_smoe/
├── __init__.py            # public API
├── cli.py                 # `python -m ub_smoe.cli train ...`
├── config.py              # UBSMoEConfig dataclass
├── data.py                # Commonsense-15K loader + IID client split
├── eval.py                # commonsense generate + extract + accuracy
├── federated.py           # FederatedTrainer round driver
├── model.py               # DMRSparseMoeBlock + patch_olmoe_for_dmr
├── aggregator.py          # aggregate_ubsmoe + compute_pseudo_gradient
├── trainer.py             # PseudoGradTrainer (rho_c * G_tilde injection)
└── utils.py               # cache dirs, seeding, K_c assignment
scripts/run_ubsmoe_commonsense.sh
tests/test_smoke.py
```

## Citation

If you use this code or method, please cite:

```bibtex
@inproceedings{tran2026ubsmoe,
  title     = {{UB-SMoE}: Universally Balanced Sparse Mixture-of-Experts for Resource-adaptive Federated Fine-tuning of Foundation Models},
  author    = {Tran, Van-Tuan and Nguyen-Le, Hong-Hanh and Ruffini, Marco and Dzaferagic, Merim},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
}
```

## License

**Research use only.** Released under the
[Creative Commons Attribution-NonCommercial 4.0 International License
(CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). Commercial
use is not permitted. See `LICENSE` for the full text.

The base model (`allenai/OLMoE-1B-7B-0924`) and any datasets you download
remain subject to their own licenses.
