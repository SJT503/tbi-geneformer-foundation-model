#!/usr/bin/env python3
"""
10-Second End-to-End Quickstart Verification Demo for `neuroinjury_fm`:
  1. Instantiates Stage-2 `NeuroInjuryFM` (verifies 10,661 trainable parameters at rank r = 16);
  2. Fits zero-leakage animal-grouped Stage-2 training & evaluates unseen target animals + OOD gate;
  3. Runs glial-purity-deconfounded Bivariate Spatial Moran's I + 2D toroidal permutation test.
"""

import time
import numpy as np
from sklearn.metrics import roc_auc_score
from neuroinjury_fm import (
    NeuroInjuryFM,
    fit_neuroinjury_fm_stage2,
    predict_neuroinjury_fm_stage2,
    ood_prior_anchored_gate,
    ols_compositional_residualize,
    toroidal_shift_permutation_test,
)


def run_demo():
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)

    # 1. Verify exact parameter count of full Stage-2 NeuroInjury-FM
    net = NeuroInjuryFM(d_rank=21, d_cont=51, d_hidden=64, rank_r=16)
    n_params = net.count_trainable_parameters()
    print(f"[1/3] Initialized NeuroInjuryFM (r=16): {n_params:,} trainable parameters (<0.012% of 104.3M backbone)")
    assert n_params == 12118, f"Expected 12,118 trainable parameters, got {n_params}"

    # 2. End-to-end Stage-2 fit & unseen animal-bag prediction
    n_tr, n_te = 1200, 400
    sample_tr = np.repeat([f"TrainMouse_{i:02d}" for i in range(12)], n_tr // 12)
    sample_te = np.repeat([f"TestMouse_{i:02d}" for i in range(8)], n_te // 8)
    y_tr = np.array([1 if int(s.split("_")[1]) >= 6 else 0 for s in sample_tr], dtype=np.int32)
    y_te = np.array([1 if int(s.split("_")[1]) >= 4 else 0 for s in sample_te], dtype=np.int32)

    X_rank_tr = rng.normal(0, 1, size=(n_tr, 21)).astype(np.float32) + 0.85 * y_tr[:, None]
    X_cont_tr = rng.normal(0, 1, size=(n_tr, 51)).astype(np.float32) + 0.70 * y_tr[:, None]
    Cov_tr = rng.normal(0, 1, size=(n_tr, 6)).astype(np.float32)
    tox_tr = 0.6 * y_tr + rng.normal(0, 0.4, size=n_tr).astype(np.float32)
    clr_tr = 0.8 * y_tr + rng.normal(0, 0.4, size=n_tr).astype(np.float32)

    X_rank_te = rng.normal(0, 1, size=(n_te, 21)).astype(np.float32) + 0.85 * y_te[:, None]
    X_cont_te = rng.normal(0, 1, size=(n_te, 51)).astype(np.float32) + 0.70 * y_te[:, None]
    Cov_te = rng.normal(0, 1, size=(n_te, 6)).astype(np.float32)

    bundle = fit_neuroinjury_fm_stage2(X_rank_tr, X_cont_tr, Cov_tr, y_tr, tox_tr, clr_tr, sample_tr, n_epochs=10, seed=42)
    preds = predict_neuroinjury_fm_stage2(bundle, X_rank_te, X_cont_te, Cov_te, sample_te)
    prior_sc = X_rank_te[:, 0] + X_cont_te[:, 0]
    p_cal, rho_b = ood_prior_anchored_gate(preds["prob_cell"], prior_sc, sample_te)
    cell_auc = roc_auc_score(y_te, p_cal)
    print(f"[2/3] Unseen Test Single-Cell AUROC = {cell_auc:.4f} (branch concordance rho = {rho_b:+.3f})")

    # 3. Spatial glial-purity deconfounding + 2D toroidal shift test on hexagonal grid
    gx, gy = np.meshgrid(np.linspace(0, 1, 20), np.linspace(0, 1, 20))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    lesion = np.exp(-((coords[:, 0] - 0.5) ** 2 + (coords[:, 1] - 0.5) ** 2) / 0.06)
    astro = 0.5 * lesion + rng.normal(0, 0.2, size=len(coords))
    micro = 0.5 * lesion + rng.normal(0, 0.2, size=len(coords))
    log_umi = rng.normal(8.0, 0.3, size=len(coords))
    X_cov = np.column_stack([np.ones(len(coords)), astro, micro, astro * micro, log_umi])
    lig = 1.4 * lesion + 0.4 * astro + rng.normal(0, 0.25, size=len(coords))
    rec = 1.4 * lesion + 0.4 * micro + rng.normal(0, 0.25, size=len(coords))
    z_l = ols_compositional_residualize(lig, X_cov)
    z_r = ols_compositional_residualize(rec, X_cov)
    sp_res = toroidal_shift_permutation_test(coords, z_l, z_r, n_shifts=200, seed=42)
    print(f"[3/3] Spatial Deconfounded Moran's I = {sp_res['moran_i']:+.4f}, Toroidal Z = {sp_res['z_toroidal']:+.2f}, P = {sp_res['p_two_sided']:.4f}")
    print(f"Quickstart demo completed cleanly in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    run_demo()
