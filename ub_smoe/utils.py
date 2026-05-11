"""Small utility helpers shared across the UB-SMoE package."""

from __future__ import annotations

import logging
import os
import random
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from .model import DMRSparseMoeBlock

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------- #
# Cache directory plumbing
# ---------------------------------------------------------------------- #
_CACHE_VARS = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "HF_DATASETS_CACHE",
    "WANDB_CACHE_DIR",
    "WANDB_DIR",
    "TMPDIR",
)


def setup_cache_dirs() -> None:
    """Read HF/wandb/tmp cache paths from the environment and create them.
    """
    for var in _CACHE_VARS:
        path = os.environ.get(var)
        if path:
            os.makedirs(path, exist_ok=True)
            logger.info("Cache dir %s -> %s", var, path)


# ---------------------------------------------------------------------- #
# Determinism
# ---------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------- #
# Expert utilization helpers
# ---------------------------------------------------------------------- #
def collect_expert_utilizations(model: nn.Module) -> dict[str, torch.Tensor]:
    """Gather per-layer utilization tensors from a patched model.

    Returns a dict mapping ``layers.<i>.mlp`` (the full module name) to the
    per-expert utilization tensor of shape ``(num_experts,)``, scaled so it
    sums to roughly ``K_c`` over the round.
    """
    out: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, DMRSparseMoeBlock):
            out[name] = module.get_expert_utilization().detach().cpu()
    return out


def reset_expert_activations(model: nn.Module) -> int:
    """Reset utilization buffers on every patched block. Returns count."""
    count = 0
    for module in model.modules():
        if isinstance(module, DMRSparseMoeBlock):
            module.reset_expert_activations()
            count += 1
    return count


# ---------------------------------------------------------------------- #
# Heterogeneous K_c assignment
# ---------------------------------------------------------------------- #
def assign_client_top_k(
    num_clients: int, hetero_top_k: Iterable[int]
) -> list[int]:
    """Round-robin assignment of K_c values to clients.

    Mirrors the research code: clients are indexed modulo the heterogeneous K
    sweep, so with ``num_clients=8`` and ``hetero_top_k=(1, 2, 4, 8)`` we get
    ``[1, 2, 4, 8, 1, 2, 4, 8]``.
    """
    k_list = list(hetero_top_k)
    if not k_list:
        raise ValueError("assign_client_top_k: hetero_top_k must not be empty")
    return [k_list[i % len(k_list)] for i in range(num_clients)]


def compute_k_bar(client_top_k: list[int], client_data_weights: list[float]) -> float:
    """K_bar = sum_c p_c * K_c (paper notation)."""
    assert len(client_top_k) == len(client_data_weights)
    return float(sum(p * k for p, k in zip(client_data_weights, client_top_k)))
