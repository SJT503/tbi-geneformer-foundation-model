"""
NeuroInjury-FM: Count-Calibrated and Stress-Orthogonalized Multi-Scale Foundation Modeling
for Cross-Species Glial Niche Remodeling in Brain Trauma.
"""

from .model import (
    NeuroInjuryFM,
    class_conditional_ortho_loss,
    fit_neuroinjury_fm_stage2,
    predict_neuroinjury_fm_stage2,
    ood_prior_anchored_gate,
)
from .spatial import (
    ols_compositional_residualize,
    bivariate_spatial_morans_i,
    toroidal_shift_permutation_test,
)

__version__ = "1.0.0"
__all__ = [
    "NeuroInjuryFM",
    "class_conditional_ortho_loss",
    "fit_neuroinjury_fm_stage2",
    "predict_neuroinjury_fm_stage2",
    "ood_prior_anchored_gate",
    "ols_compositional_residualize",
    "bivariate_spatial_morans_i",
    "toroidal_shift_permutation_test",
]
