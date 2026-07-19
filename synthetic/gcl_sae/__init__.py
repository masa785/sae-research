"""GCL-SAE: Overcomplete Temporal Causal GCL-SAE (非線形因果表現学習 × SAE).

旧 synthetic_gcl_v4_negsampling_fixed.py をパッケージ化したもの。
ロジックは v4 と等価(等価性チェック済み)。エントリポイントは synthetic/train.py。
"""

from gcl_sae.config import GCLSAEConfig
from gcl_sae.data import (
    generate_orthonormal_U,
    generate_synthetic_data,
    nonlinear_observation,
)
from gcl_sae.losses import (
    LossWeightScheduler,
    anchor_support_loss,
    diagonal_persistence_loss,
    notears_acyclicity_penalty,
)
from gcl_sae.model import OvercompleteTemporalCausalGCLSAE, topk_sparsify
from gcl_sae.postprocess import run_lingam_postprocess

__all__ = [
    "GCLSAEConfig",
    "generate_orthonormal_U",
    "generate_synthetic_data",
    "nonlinear_observation",
    "LossWeightScheduler",
    "anchor_support_loss",
    "diagonal_persistence_loss",
    "notears_acyclicity_penalty",
    "OvercompleteTemporalCausalGCLSAE",
    "topk_sparsify",
    "run_lingam_postprocess",
]
