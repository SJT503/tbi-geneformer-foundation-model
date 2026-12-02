"""
Spatial Compositional Deconfounding and 2D Toroidal Shift Permutation Testing
for Multi-Cellular Spot Transcriptomics (10x Visium).
"""

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree


def ols_compositional_residualize(y: np.ndarray, X_cov: np.ndarray) -> np.ndarray:
    """
    Regresses out local lineage abundance covariates (e.g., [1, astro, micro, astro*micro, log_umi])
    from spot gene expression y and returns standardized residuals.
    """
    y = np.asarray(y, dtype=np.float64)
    beta, _, _, _ = np.linalg.lstsq(X_cov, y, rcond=None)
    res = y - (X_cov @ beta)
    std = float(np.std(res))
    if std < 1e-8:
        return np.zeros_like(res)
    return (res - float(np.mean(res))) / std


def bivariate_spatial_morans_i(coords: np.ndarray, z_lig: np.ndarray, z_rec: np.ndarray, k_neighbors: int = 6) -> tuple[float, sp.csr_matrix]:
    """Computes k-nearest-neighbor hexagonal Bivariate Spatial Moran's I_XY on standardized vectors."""
    n_spots = len(coords)
    tree = cKDTree(coords)
    _, nn_idx = tree.query(coords, k=k_neighbors + 1)
    rows_w = np.repeat(np.arange(n_spots), k_neighbors)
    cols_w = nn_idx[:, 1:].ravel()
    W_sp = sp.csr_matrix((np.ones(len(rows_w), dtype=np.float64), (rows_w, cols_w)), shape=(n_spots, n_spots))
    w_sum = float(W_sp.sum())
    moran_i = float(np.dot(W_sp @ z_lig, z_rec) / max(w_sum, 1.0))
    return moran_i, W_sp


def toroidal_shift_permutation_test(
    coords: np.ndarray,
    z_lig: np.ndarray,
    z_rec: np.ndarray,
    n_shifts: int = 1000,
    k_neighbors: int = 6,
    seed: int = 42,
) -> dict:
    """
    Autocorrelation-preserving 2D toroidal translation null test for Bivariate Spatial Moran's I_XY.
    Translates receptor coordinates modulo the bounding box of tissue spots and snaps to nearest grid spots.
    """
    rng = np.random.default_rng(seed)
    obs_i, W_sp = bivariate_spatial_morans_i(coords, z_lig, z_rec, k_neighbors=k_neighbors)
    w_sum = float(W_sp.sum())
    w_lig = W_sp @ z_lig

    mins = coords.min(axis=0)
    spans = np.maximum(coords.max(axis=0) - mins, 1e-6)
    tree = cKDTree(coords)

    null_vals = np.empty(n_shifts, dtype=np.float64)
    for s_i in range(n_shifts):
        shift = rng.uniform(0.05, 0.95, size=2) * spans
        shifted = mins + np.mod((coords - mins) + shift, spans)
        _, perm_idx = tree.query(shifted, k=1)
        null_vals[s_i] = float(np.dot(w_lig, z_rec[perm_idx]) / max(w_sum, 1.0))

    z_tor = float((obs_i - np.mean(null_vals)) / (np.std(null_vals) + 1e-8))
    p_two = float((np.sum(np.abs(null_vals - np.mean(null_vals)) >= abs(obs_i - np.mean(null_vals))) + 1.0) / (n_shifts + 1.0))
    return {"moran_i": obs_i, "z_toroidal": z_tor, "p_two_sided": p_two}
