"""UB-SMoE: Universally Balanced Sparse Mixture-of-Experts.

Reference implementation for the paper:
    "UB-SMoE: Universally Balanced Sparse Mixture-of-Experts for
    Resource-adaptive Federated Fine-tuning of Foundation Models".

Public API:
    - DMRSparseMoeBlock, patch_olmoe_for_dmr, check_and_fix_phi
    - UBSMoEConfig
    - aggregate_ubsmoe, compute_pseudo_gradient
    - RouterAuxLossTrainer, PseudoGradTrainer
    - FederatedTrainer
    - evaluate_commonsense
"""

from .aggregator import aggregate_ubsmoe, compute_pseudo_gradient
from .config import UBSMoEConfig
from .eval import evaluate_commonsense
from .federated import FederatedTrainer
from .model import (
    DMRSparseMoeBlock,
    check_and_fix_phi,
    patch_olmoe_for_dmr,
)
from .trainer import PseudoGradTrainer, RouterAuxLossTrainer

__all__ = [
    "UBSMoEConfig",
    "DMRSparseMoeBlock",
    "patch_olmoe_for_dmr",
    "check_and_fix_phi",
    "aggregate_ubsmoe",
    "compute_pseudo_gradient",
    "RouterAuxLossTrainer",
    "PseudoGradTrainer",
    "FederatedTrainer",
    "evaluate_commonsense",
]

__version__ = "0.1.0"
