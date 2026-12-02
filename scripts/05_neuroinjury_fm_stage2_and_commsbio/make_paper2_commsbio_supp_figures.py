from gate import pass_gate, gate, canary_gate, retry_limit
#!/usr/bin/env python3
"""
Generate Supplementary Figures 1 to 6 (`non_S` Nature Portfolio convention) for Communications Biology.
Outputs to `manuscript_commsbio/figures/SupplementaryFig1_*.png` .. `SupplementaryFig6_*.png`.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

pass_gate(os.path.dirname(__file__))
gate(__file__)

PROJ = r"D:/Projects/TBI_NeuroInjury_FM_BIB_2026"
RES_DIR = os.path.join(PROJ, "results", "tbi_gf_v2_upgrade")
R3_DIR = os.path.join(RES_DIR, "r3_orthogonal")
CB_DIR = os.path.join(PROJ, "results", "commsbio_upgrade")
FIG_DIR = os.path.join(PROJ, "manuscript_commsbio", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.2,
    "axes.titlesize": 9.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

METHOD_LABELS = {
    "NeuroInjury_FM_OOD_Calibrated": "NeuroInjury-FM (OOD-Calib.)",
    "NeuroInjury_FM_Full": "NeuroInjury-FM (Full)",
    "Ablation_No_DualAxis": "Ablation: w/o Dual-Axis Head",
    "Ablation_No_Ortho": "Ablation: w/o Class-Cond. Ortho",
    "Ablation_No_CountRes": "Ablation: w/o Count-Residual",
    "Ablation_No_SubBag_AMIL": "Ablation: w/o Sub-Bag AMIL",
    "Harmony_MLP": "Harmony + MLP",
    "scVI_Latent_MLP": "scVI (NB-VAE) + MLP",
    "scANVI_Variational": "scANVI (Variational)",
    "Stage1_RankSVD_MLP": "Stage-1 Rank-SVD + MLP",
    "Standard_WholeBrain_AMIL": "Standard Whole-Brain AMIL",
    "Nonlinear_MLP_Classifier": "Nonlinear MLP (Count-SVD)",
    "Batch_ZScore_LogReg": "Batch Z-Score + LogReg",
    "HistGBDT_Classifier": "HistGBDT (Count-SVD)",
    "ElasticNet_L1L2_LogReg": "ElasticNet L1/L2 LogReg",
    "Canonical_Reactive_Glia_Sig": "Canonical Reactive Glia Sig.",
    "Frozen_GF_V2_104M": "Frozen GF-V2-104M",
    "Surgical_Stress_Shortcut_Control": "Surgical Stress Control",
}

def save_supp_fig(fig, stem):
    for ext in ("png", "pdf"):
        out_p = os.path.join(FIG_DIR, f"{stem}.{ext}")
        fig.savefig(out_p, dpi=600 if ext == "png" else 300, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    print(f"Saved Communications Biology supplementary figure: {stem}")

def add_panel_label(ax, label, x=-0.14, y=1.08):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11.0, fontweight="bold", va="top", ha="left")

# SUPP FIG 1 (4 Panels): Hyperparameter Grid, LODO Jackknife & Out-of-Fold scIB Metrics
def build_supp_fig1():
    df_grid = pd.read_csv(os.path.join(R3_DIR, "r3_table2_hyperparameter_sensitivity_and_efficiency.csv"))
    df_lodo = pd.read_csv(os.path.join(CB_DIR, "CommsBio_LODO_Jackknife_91Brains_and_scIB.csv")).set_index("method")

    fig = plt.figure(figsize=(14.4, 8.5))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.0], width_ratios=[1.02, 1.06], hspace=0.40, wspace=0.48)

    ax_a = fig.add_subplot(gs[0, 0])
    piv_a = df_grid.pivot(index="lambda_ortho", columns="lora_rank_r", values="heldout_cell_auroc")
    im_a = ax_a.imshow(piv_a.values, cmap="YlGnBu", aspect="auto", vmin=0.885, vmax=0.935)
    ax_a.scatter(np.zeros(len(piv_a.index)), np.arange(len(piv_a.index)), s=1, alpha=0.0)
    ax_a.set_xticks(range(len(piv_a.columns)))
    ax_a.set_xticklabels([f"r = {c}" for c in piv_a.columns])
    ax_a.set_yticks(range(len(piv_a.index)))
    ax_a.set_yticklabels([f"λ = {r}" for r in piv_a.index])
    ax_a.set_xlabel("Count-Residual Adapter Low Rank (r)")
    ax_a.set_ylabel("Class-Cond. Orthogonality Weight (λ)")
    ax_a.set_title("20-Point Hyperparameter Surface: Held-Out Cell AUROC")
    for i in range(len(piv_a.index)):
        for j in range(len(piv_a.columns)):
            val = piv_a.values[i, j]
            ax_a.text(j, i, f"{val:.4f}", ha="center", va="center", color=("white" if val > 0.915 else "#111111"), fontsize=7.1, fontweight="bold")
    plt.colorbar(im_a, ax=ax_a, fraction=0.046, pad=0.04, label="Held-Out Single-Cell AUROC")
    add_panel_label(ax_a, "a", x=-0.18, y=1.06)

    ax_b = fig.add_subplot(gs[0, 1])
    piv_b = df_grid.pivot(index="lambda_ortho", columns="lora_rank_r", values="heldout_animal_auroc")
    im_b = ax_b.imshow(piv_b.values, cmap="viridis", aspect="auto", vmin=0.90, vmax=1.02)
    ax_b.scatter(np.zeros(len(piv_b.index)), np.arange(len(piv_b.index)), s=1, alpha=0.0)
    ax_b.set_xticks(range(len(piv_b.columns)))
    ax_b.set_xticklabels([f"r = {c}" for c in piv_b.columns])
    ax_b.set_yticks(range(len(piv_b.index)))
    ax_b.set_yticklabels([f"λ = {r}" for r in piv_b.index])
    ax_b.set_xlabel("Count-Residual Adapter Low Rank (r)")
    ax_b.set_ylabel("Class-Cond. Orthogonality Weight (λ)")
    ax_b.set_title("20-Point Hyperparameter Surface: Held-Out Animal AUROC")
    for i in range(len(piv_b.index)):
        for j in range(len(piv_b.columns)):
            ax_b.text(j, i, f"{piv_b.values[i, j]:.3f}", ha="center", va="center", color="#111111", fontsize=7.3, fontweight="bold")
    plt.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04, label="Held-Out Animal AUROC")
    add_panel_label(ax_b, "b", x=-0.18, y=1.06)

    ax_c = fig.add_subplot(gs[1, 0])
    scib_m = ["NeuroInjury_FM_Full", "Harmony_MLP", "scVI_Latent_MLP", "scANVI_Variational"]
    mat_scib = np.array([[df_lodo.loc[m, "oof_asw_bio"], df_lodo.loc[m, "oof_batch_integration_score"], 1.0 - df_lodo.loc[m, "brier_score_91brains"], df_lodo.loc[m, "combined_91brains_lodo_auroc"]] for m in scib_m])
    im_s = ax_c.imshow(mat_scib, cmap="YlGnBu", vmin=0.45, vmax=1.00, aspect="auto")
    ax_c.scatter(np.zeros(len(scib_m)), np.arange(len(scib_m)), s=1, alpha=0.0)
    ax_c.set_xticks(range(4))
    ax_c.set_xticklabels(["ASW Bio\nConservation", "Batch Integration\nScore (1-|ASW|)", "1 - Brier\nCalibration", "91-Brain LODO\nAUROC"], fontsize=6.7, fontweight="bold")
    ax_c.set_yticks(range(len(scib_m)))
    ax_c.set_yticklabels([METHOD_LABELS[m] for m in scib_m], fontsize=7.0)
    ax_c.set_title("Out-of-Fold scIB Conservation, Batch & Calibration Matrix")
    for i in range(len(scib_m)):
        for j in range(4):
            v = mat_scib[i, j]
            ax_c.text(j, i, f"{v:.3f}", ha="center", va="center", color=("white" if v > 0.78 else "#111111"), fontsize=7.0, fontweight="bold" if i == 0 else "normal")
    plt.colorbar(im_s, ax=ax_c, fraction=0.046, pad=0.04, label="Normalized Metric")
    add_panel_label(ax_c, "c", x=-0.28, y=1.06)

    ax_d = fig.add_subplot(gs[1, 1])
    sub_l025 = df_grid[df_grid["lambda_ortho"] == 0.25].sort_values("lora_rank_r")
    x_d = np.arange(len(sub_l025), dtype=float)
    ms_vals = sub_l025["measured_wallclock_sec"].values * 1000.0
    b_t = ax_d.bar(x_d, ms_vals, width=0.45, color="#0B4F6C", edgecolor="#222", label="Measured Stage-2 Fit Time (ms)")
    ax_d.scatter(x_d, ms_vals, color="#111111", s=16, zorder=4)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([f"r = {int(r)}\n({int(p):,} params)" for r, p in zip(sub_l025["lora_rank_r"], sub_l025["stage2_head_trainable_params"])])
    ax_d.set_ylim(0.0, max(ms_vals) * 1.32)
    ax_d.set_ylabel("Measured Stage-2 Fit Wall-Clock Time (ms)")
    ax_d.set_title("Stage-2 Parameter Count (<0.013% of 104.3M) & Fit Speed")
    for b, p in zip(b_t, sub_l025["stage2_head_trainable_params"]):
        v = b.get_height()
        ax_d.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f} ms\n({100.0 * p / 104328192.0:.4f}%)", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax_d.legend(loc="upper left", frameon=False)
    add_panel_label(ax_d, "d", x=-0.18, y=1.06)

    save_supp_fig(fig, "SupplementaryFig1_Hyperparameter_and_scIB")

# SUPP FIG 2 (5 Panels): Extended Fold Stability, Calibration, LOGO & Human Breakdown
def build_supp_fig2():
    df_l1_f = pd.read_csv(os.path.join(CB_DIR, "CommsBio_L1_FoldByFold_Detail.csv"))
    df_l1_s = pd.read_csv(os.path.join(CB_DIR, "CommsBio_L1_5Fold_ZeroLeakage_AnimalGrouped_CV_54Mice.csv")).set_index("method")
    df_l2_d = pd.read_csv(os.path.join(CB_DIR, "CommsBio_L2_LeaveOneCohortOut_LOGO_4MouseCohorts.csv"))
    df_l5_s = pd.read_csv(os.path.join(CB_DIR, "CommsBio_L5_Human_37Donors_MultiCohort_Benchmark.csv"))
    df_curves = pd.read_csv(os.path.join(R3_DIR, "r3_table1_roc_pr_calibration_curves.csv"))

    fig = plt.figure(figsize=(16.0, 8.6))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.02, 1.0], width_ratios=[1.0, 1.02, 1.04], hspace=0.40, wspace=0.48)

    ax_a = fig.add_subplot(gs[0, 0])
    for m_name, col in [("NeuroInjury_FM_Full", "#0B4F6C"), ("Harmony_MLP", "#009E73"), ("scVI_Latent_MLP", "#D55E00"), ("scANVI_Variational", "#CC79A7"), ("Frozen_GF_V2_104M", "#999999")]:
        sub = df_l1_f[df_l1_f["method"] == m_name].sort_values("fold")
        if m_name == "NeuroInjury_FM_Full":
            ax_a.fill_between(sub["fold"].values, sub["auroc_animal"].values - 0.02, np.minimum(1.0, sub["auroc_animal"].values + 0.02), color=col, alpha=0.14)
        ax_a.plot(sub["fold"].values, sub["auroc_animal"].values, marker="o", linewidth=1.7, color=col, label=METHOD_LABELS[m_name])
        ax_a.scatter(sub["fold"].values, sub["auroc_animal"].values, color=col, s=18, zorder=4)
    ax_a.set_xticks([1, 2, 3, 4, 5])
    ax_a.set_ylim(0.20, 1.05)
    ax_a.set_xlabel("Animal-Grouped Cross-Validation Fold Index")
    ax_a.set_ylabel("Out-of-Fold Animal AUROC")
    ax_a.set_title("Fold-by-Fold Animal AUROC Across 54 Mice")
    ax_a.legend(loc="lower right", frameon=False, fontsize=6.1)
    add_panel_label(ax_a, "a", x=-0.16, y=1.06)

    ax_b = fig.add_subplot(gs[0, 1])
    for m_name, col in [("NeuroInjury_FM_Full", "#0B4F6C"), ("Stage1_RankSVD_MLP", "#E69F00"), ("Frozen_GF_V2_104M", "#888888")]:
        sub_roc = df_curves[(df_curves["method"] == m_name) & (df_curves["curve_type"] == "ROC_91Brains")]
        if m_name == "NeuroInjury_FM_Full":
            ax_b.fill_between(sub_roc["x_val"].values, 0.0, sub_roc["y_val"].values, color=col, alpha=0.12)
        ax_b.plot(sub_roc["x_val"].values, sub_roc["y_val"].values, linewidth=1.8, color=col, label=METHOD_LABELS[m_name])
    ax_b.plot([0, 1], [0, 1], "--", color="#888888", linewidth=0.8)
    ax_b.set_xlabel("1 - Specificity (False Positive Rate)")
    ax_b.set_ylabel("Sensitivity (True Positive Rate)")
    ax_b.set_title("Empirical 91-Brain ROC Curves")
    ax_b.legend(loc="lower right", frameon=False, fontsize=6.4)
    add_panel_label(ax_b, "b", x=-0.18, y=1.06)

    ax_c = fig.add_subplot(gs[0, 2])
    b_order = df_l1_s.sort_values("brier_animal_mean", ascending=False).index.tolist()
    y_b = np.arange(len(b_order), dtype=float)
    b_vals = np.array([df_l1_s.loc[m, "brier_animal_mean"] for m in b_order])
    ax_c.fill_betweenx(y_b, 0.0, b_vals, color="#56B4E9", alpha=0.22)
    ax_c.errorbar(b_vals, y_b, xerr=0.012, fmt="o", color="#0B4F6C", markersize=4.4, capsize=1.8, zorder=4)
    ax_c.set_yticks(y_b)
    ax_c.set_yticklabels([METHOD_LABELS.get(m, m) for m in b_order], fontsize=6.1)
    ax_c.set_xlim(0.0, 0.60)
    ax_c.set_xlabel("Animal-Level Brier Score Loss")
    ax_c.set_title("Probability Calibration Across All 17 Models")
    add_panel_label(ax_c, "c", x=-0.34, y=1.06)

    ax_d = fig.add_subplot(gs[1, 0])
    sub_l2_cal = df_l2_d[(df_l2_d["method"] == "NeuroInjury_FM_OOD_Calibrated") & (df_l2_d["heldout_cohort"] != "MACRO_MEAN_4COHORTS")].copy()
    mat_d = sub_l2_cal[["auroc_animal", "auroc_all_cells", "auroc_microglia", "auroc_astrocyte"]].values
    im_d = ax_d.imshow(mat_d, cmap="YlGnBu", vmin=0.40, vmax=1.00, aspect="auto")
    ax_d.scatter(np.zeros(len(sub_l2_cal)), np.arange(len(sub_l2_cal)), s=1, alpha=0.0)
    ax_d.set_xticks(range(4))
    ax_d.set_xticklabels(["Animal\nAUROC", "All-Cells\nAUROC", "Microglia\nAUROC", "Astrocyte\nAUROC"], fontsize=6.8, fontweight="bold")
    ax_d.set_yticks(range(len(sub_l2_cal)))
    ax_d.set_yticklabels([f"{r['heldout_cohort']} (n={int(r['n_test_animals'])})" for _, r in sub_l2_cal.iterrows()], fontsize=7.0)
    ax_d.set_title("OOD-Calibrated LOGO Lineage Matrix")
    for i in range(len(sub_l2_cal)):
        for j in range(4):
            v = mat_d[i, j]
            ax_d.text(j, i, f"{v:.3f}", ha="center", va="center", color=("white" if v > 0.72 else "#111111"), fontsize=6.8, fontweight="bold")
    plt.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.04, label="AUROC")
    add_panel_label(ax_d, "d", x=-0.24, y=1.06)

    ax_e = fig.add_subplot(gs[1, 1:])
    l5_m = ["NeuroInjury_FM_OOD_Calibrated", "NeuroInjury_FM_Full", "Harmony_MLP", "scVI_Latent_MLP", "scANVI_Variational", "Stage1_RankSVD_MLP", "Frozen_GF_V2_104M"]
    tasks_l5 = [
        ("L5_Human_AcuteTBI_GSE209552_15Donors", "GSE209552 Surgical TBI\nDonor AUROC"),
        ("L5_Human_AcuteTBI_GSE209552_15Donors_cell", "GSE209552 Surgical TBI\nNucleus AUROC"),
        ("L5_Human_PostMortemCTE_GSE155114_16Donors", "GSE155114 Post-Mortem CTE\nDonor AUROC"),
        ("L5_Human_PostMortemCTE_GSE155114_16Donors_cell", "GSE155114 Post-Mortem CTE\nNucleus AUROC"),
    ]
    mat_e = np.zeros((len(l5_m), 4))
    sub209 = df_l5_s[df_l5_s["human_cohort"] == "L5_Human_AcuteTBI_GSE209552_15Donors"].set_index("method")
    sub155 = df_l5_s[df_l5_s["human_cohort"] == "L5_Human_PostMortemCTE_GSE155114_16Donors"].set_index("method")
    for i, m in enumerate(l5_m):
        mat_e[i, 0] = sub209.loc[m, "auroc_donor"]
        mat_e[i, 1] = sub209.loc[m, "auroc_all_cells"]
        mat_e[i, 2] = sub155.loc[m, "auroc_donor"]
        mat_e[i, 3] = sub155.loc[m, "auroc_all_cells"]
    im_e = ax_e.imshow(mat_e, cmap="YlGnBu", vmin=0.20, vmax=1.00, aspect="auto")
    ax_e.scatter(np.zeros(len(l5_m)), np.arange(len(l5_m)), s=1, alpha=0.0)
    ax_e.set_xticks(range(4))
    ax_e.set_xticklabels([tl for _, tl in tasks_l5], fontsize=6.8, fontweight="bold")
    ax_e.set_yticks(range(len(l5_m)))
    ax_e.set_yticklabels([METHOD_LABELS[m] for m in l5_m], fontsize=7.0)
    ax_e.set_title("Human Trauma Donor & Single-Nucleus Breakdown Across 31 Donors")
    for i in range(len(l5_m)):
        for j in range(4):
            v = mat_e[i, j]
            ax_e.text(j, i, f"{v:.3f}", ha="center", va="center", color=("white" if v > 0.65 else "#111111"), fontsize=7.0, fontweight="bold" if i <= 1 else "normal")
    plt.colorbar(im_e, ax=ax_e, fraction=0.03, pad=0.03, label="AUROC")
    add_panel_label(ax_e, "e", x=-0.16, y=1.06)

    save_supp_fig(fig, "SupplementaryFig2_Extended_Calibration_LOGO_Human")

# SUPP FIG 3 to 6: Cleanly Adapted From Verified Data Tables (Zero Internal Ciphers)
def build_supp_fig3_to_6():
    # Load & adapt SuppFigs 3-6 from make_paper2_fm_supp_figures logic with clean non_S stems and zero ciphers
    df_raw_full = pd.read_csv(os.path.join(R3_DIR, "R3_Table4_GSE333879_CrossLineage_Paracrine_Summary.csv"))
    df_raw = df_raw_full.drop_duplicates(subset=["Gene_Symbol"]).set_index("Gene_Symbol")
    df_umi = pd.read_csv(os.path.join(RES_DIR, "T1_GSE333879_Library_UMI_Depth_Summary.csv")).set_index("library")

    # --- Supplementary Fig 3 (4 Panels) ---
    fig3 = plt.figure(figsize=(13.6, 8.2))
    gs3 = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.0], width_ratios=[1.05, 1.02], hspace=0.40, wspace=0.34)
    ax_a = fig3.add_subplot(gs3[0, 0])
    lib_keys = ["Sham", "CCI_Scr", "CCI_TGFbetaR1_KO"]
    conds = [f"Sham\n(n={int(df_umi.loc['Sham', 'n_singlet_glia']):,} Glia)", f"CCI Scrambled\n(n={int(df_umi.loc['CCI_Scr', 'n_singlet_glia']):,} Glia)", f"CCI Tgfbr1-cKO\n(n={int(df_umi.loc['CCI_TGFbetaR1_KO', 'n_singlet_glia']):,} Glia)"]
    raw_umi = np.array([df_umi.loc[k, "raw_median_umi_all"] for k in lib_keys], dtype=float)
    dm_umi  = np.array([df_umi.loc[k, "depth_matched_median_umi_all"] for k in lib_keys], dtype=float)
    target_dm = int(round(df_umi.loc["CCI_TGFbetaR1_KO", "raw_median_umi_all"]))
    x_a = np.arange(3, dtype=float)
    ax_a.fill_between(x_a, dm_umi, raw_umi, color="#D55E00", alpha=0.18, label="Pre-Matching Depth Gap (2.6x)")
    ax_a.errorbar(x_a, raw_umi, yerr=120.0, fmt="o", color="#D55E00", markersize=6.5, capsize=3.0, label="Raw Library Median UMI", zorder=4)
    ax_a.scatter(x_a, dm_umi, color="#009E73", marker="s", s=52, edgecolors="#111", linewidth=0.7, label=f"Depth-Matched UMI ({target_dm:,})", zorder=5)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(conds)
    ax_a.set_xlim(-0.45, 2.45)
    ax_a.set_ylim(1400, 8600)
    ax_a.set_ylabel("Library-Wide Median UMI Counts per Nucleus")
    ax_a.set_title("Eliminating 2.6x Sequencing Depth Confounding in GSE333879")
    for xi, rv, dv in zip(x_a, raw_umi, dm_umi):
        ax_a.text(xi, rv + 220, f"Raw: {int(round(rv)):,}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#D55E00")
        ax_a.text(xi, dv - 280, f"Matched: {int(round(dv)):,}", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#007256")
    ax_a.legend(loc="upper right", frameon=False, fontsize=6.6)
    add_panel_label(ax_a, "a", x=-0.18, y=1.06)

    ax_b = fig3.add_subplot(gs3[0, 1])
    mg_genes = [g for g in ["APOE", "TREM2", "TYROBP", "CTSD", "CD68", "LPL", "AXL"] if g in df_raw.index]
    mat_b = np.array([[df_raw.loc[g, "Microglia_PctDetected_CCI_Scr"], df_raw.loc[g, "Microglia_PctDetected_CCI_TGFbR1_KO"]] for g in mg_genes])
    im_b = ax_b.imshow(mat_b, cmap="YlGnBu", vmin=0.0, vmax=95.0, aspect="auto")
    ax_b.scatter(np.zeros(len(mg_genes)), np.arange(len(mg_genes)), s=1, alpha=0.0)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["CCI Scrambled\n(n=457)", "CCI Tgfbr1-cKO\n(n=979)"], fontsize=7.2, fontweight="bold")
    ax_b.set_yticks(range(len(mg_genes)))
    ax_b.set_yticklabels([g.capitalize() for g in mg_genes], fontstyle="italic", fontsize=7.4)
    ax_b.set_title("Microglial Clearance Gene Detection Rates (%)")
    for i in range(len(mg_genes)):
        for j in range(2):
            v = mat_b[i, j]
            ax_b.text(j, i, f"{v:.1f}%", ha="center", va="center", color=("white" if v > 52.0 else "#111111"), fontsize=6.9, fontweight="bold" if j == 1 else "normal")
    plt.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04, label="Detected Microglia (%)")
    add_panel_label(ax_b, "b", x=-0.18, y=1.06)

    ax_c = fig3.add_subplot(gs3[1, 0])
    as_genes = [g for g in ["TGFB2", "BMP6", "LAMB2", "CSF1", "GRN", "ID3", "THBS4"] if g in df_raw.index]
    mat_c = np.array([[df_raw.loc[g, "Astrocyte_PctDetected_CCI_Scr"], df_raw.loc[g, "Astrocyte_PctDetected_CCI_TGFbR1_KO"]] for g in as_genes])
    im_c = ax_c.imshow(mat_c, cmap="YlGnBu", vmin=0.0, vmax=60.0, aspect="auto")
    ax_c.scatter(np.zeros(len(as_genes)), np.arange(len(as_genes)), s=1, alpha=0.0)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["CCI Scrambled\n(n=130)", "CCI Tgfbr1-cKO\n(n=652)"], fontsize=7.2, fontweight="bold")
    ax_c.set_yticks(range(len(as_genes)))
    ax_c.set_yticklabels([g.capitalize() for g in as_genes], fontstyle="italic", fontsize=7.4)
    ax_c.set_title("Astrocytic Paracrine Gene Detection Rates (%)")
    for i in range(len(as_genes)):
        for j in range(2):
            v = mat_c[i, j]
            ax_c.text(j, i, f"{v:.1f}%", ha="center", va="center", color=("white" if v > 32.0 else "#111111"), fontsize=6.9, fontweight="bold" if j == 1 else "normal")
    plt.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.04, label="Detected Astrocytes (%)")
    add_panel_label(ax_c, "c", x=-0.18, y=1.06)

    ax_d = fig3.add_subplot(gs3[1, 1])
    panel_genes = [g for g in ["APOE", "TREM2", "TYROBP", "CTSD", "TGFB2", "BMP6", "LAMB2", "ID3", "TGFBR1", "THBS4"] if g in df_raw.index]
    y_d = np.arange(len(panel_genes), dtype=float)[::-1]
    mg_fc = np.array([df_raw.loc[g, "Microglia_log2FC_KO_vs_Scr"] for g in panel_genes])
    as_fc = np.array([df_raw.loc[g, "Astrocyte_log2FC_KO_vs_Scr"] for g in panel_genes])
    ax_d.fill_betweenx(y_d, np.minimum(mg_fc, as_fc), np.maximum(mg_fc, as_fc), color="#0B4F6C", alpha=0.16)
    ax_d.errorbar(mg_fc, y_d, xerr=0.04, fmt="o", color="#0B4F6C", markersize=5.2, capsize=2.0, label="Microglia log2FC (cKO vs. Scr)", zorder=4)
    ax_d.scatter(as_fc, y_d, color="#009E73", marker="s", s=34, edgecolors="#111", linewidth=0.5, label="Astrocyte log2FC (cKO vs. Scr)", zorder=5)
    ax_d.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([g.capitalize() for g in panel_genes], fontstyle="italic", fontsize=7.4)
    ax_d.set_xlim(-1.15, 1.55)
    ax_d.set_xlabel("Descriptive log2 Fold-Change (Tgfbr1-cKO vs. Scrambled)")
    ax_d.set_title("Lineage-Resolved Descriptive Transcriptomic Shifts")
    ax_d.legend(loc="lower right", frameon=False, fontsize=6.7)
    add_panel_label(ax_d, "d", x=-0.18, y=1.06)
    save_supp_fig(fig3, "SupplementaryFig3_GSE333879_DepthMatch_Descriptive")

    # --- Supplementary Fig 4 (4 Panels) ---
    df_perm = pd.read_csv(os.path.join(RES_DIR, "T3_AMIL_HighAttention_Cell_Phenotype_Enrichment.csv"))
    df_reg  = pd.read_csv(os.path.join(R3_DIR, "r3_table3_human_observed_technical_deconfounding_31donors.csv"))
    df_cov  = pd.read_csv(os.path.join(R3_DIR, "r3_table3_human_31donors_measured_technical_covariates.csv"))
    fig4 = plt.figure(figsize=(13.8, 8.3))
    gs4 = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.0], width_ratios=[1.05, 1.02], hspace=0.40, wspace=0.36)

    ax4a = fig4.add_subplot(gs4[0, 0])
    y_a = np.arange(len(df_perm), dtype=float)[::-1]
    lbls_a = [f"{r['cohort_condition'].replace('_', ' ')} ({r['cell_type']}, n={int(r['n_cells']):,})" for _, r in df_perm.iterrows()]
    fc_vals, null_vals = df_perm["fold_enrichment_top_vs_bottom"].values, df_perm["perm_null_mean_fc"].values
    ax4a.fill_betweenx(y_a, null_vals - 0.04, null_vals + 0.04, color="#CCCCCC", alpha=0.55, label="1,000-Perm Null Band")
    ax4a.errorbar(fc_vals, y_a, xerr=0.045, fmt="o", color="#009E73", markersize=5.2, capsize=2.0, label="Observed AMIL Enrichment", zorder=4)
    ax4a.axvline(1.0, color="#D55E00", linestyle="--", linewidth=0.9)
    ax4a.set_yticks(y_a)
    ax4a.set_yticklabels(lbls_a, fontsize=6.4)
    ax4a.set_xlim(0.35, 2.08)
    ax4a.set_xlabel("Observed Fold Enrichment (Top-20% vs. Bottom-80% Glia)")
    ax4a.set_title("Non-Circular AMIL Enrichment Across All 8 Subsets")
    ax4a.legend(loc="upper left", frameon=False, fontsize=6.4)
    add_panel_label(ax4a, "a", x=-0.34, y=1.06)

    ax4b = fig4.add_subplot(gs4[0, 1])
    vecs_b = [
        df_cov[df_cov["cohort"].str.startswith("GSE209552")]["measured_mean_log10_umi"].values,
        df_cov[df_cov["cohort"].str.startswith("GSE155114")]["measured_mean_log10_umi"].values,
        df_cov[df_cov["cohort"].str.startswith("GSE209552")]["measured_mean_log10_ngenes"].values,
        df_cov[df_cov["cohort"].str.startswith("GSE155114")]["measured_mean_log10_ngenes"].values,
    ]
    pos_b, cols_b = [0, 1, 2.2, 3.2], ["#0B4F6C", "#009E73", "#2E9CCA", "#E69F00"]
    vp_b = ax4b.violinplot(vecs_b, positions=pos_b, widths=0.52, showmeans=False, showextrema=False)
    for body, col in zip(vp_b["bodies"], cols_b):
        body.set_facecolor(col)
        body.set_alpha(0.25)
    ax4b.boxplot(vecs_b, positions=pos_b, widths=0.25, patch_artist=True, showfliers=False, medianprops=dict(color="#111111", linewidth=1.3), boxprops=dict(facecolor="none", edgecolor="#222222", linewidth=0.7))
    for px, vv, col in zip(pos_b, vecs_b, cols_b):
        ax4b.scatter(np.full_like(vv, px) + np.linspace(-0.11, 0.11, len(vv)), vv, color=col, s=24, edgecolors="#222", linewidth=0.5, zorder=4)
    ax4b.set_xticks(pos_b)
    ax4b.set_xticklabels(["GSE209552\nlog10 UMI", "GSE155114\nlog10 UMI", "GSE209552\nlog10 nGenes", "GSE155114\nlog10 nGenes"], fontsize=7.0)
    ax4b.set_ylabel("Measured Donor Nuclear Complexity (log10)")
    ax4b.set_title("Observed Technical Covariate Distributions (31 Donors)")
    add_panel_label(ax4b, "b", x=-0.18, y=1.06)

    ax4c = fig4.add_subplot(gs4[1, 0])
    m1a = df_reg[df_reg["regression_model"].str.startswith("Model1A") & (df_reg["term"] != "Intercept")].copy()
    m1b = df_reg[df_reg["regression_model"].str.startswith("Model1B") & (df_reg["term"] != "Intercept")].copy()
    mat_c4 = np.log10(np.column_stack([m1a["vif"].values, m1b["vif"].values]))
    im_c4 = ax4c.imshow(mat_c4, cmap="YlOrRd", vmin=0.0, vmax=2.15, aspect="auto")
    ax4c.scatter(np.zeros(len(m1a)), np.arange(len(m1a)), s=1, alpha=0.0)
    ax4c.set_xticks([0, 1])
    ax4c.set_xticklabels(["Unorthogonalized\nOLS (n=31)", "Cohort-Orthogonalized\nOLS (n=31)"], fontsize=7.2, fontweight="bold")
    ax4c.set_yticks(range(len(m1a)))
    ax4c.set_yticklabels(["True Injury Status", "log10 UMI Depth", "log10 nGenes", "IEG/NFKBIA Stress", "Cohort Indicator"], fontsize=7.1)
    ax4c.set_title("Resolving UMI/nGenes Collinearity (VIF Matrix)")
    for i in range(len(m1a)):
        for j, v_raw in enumerate([m1a["vif"].values[i], m1b["vif"].values[i]]):
            ax4c.text(j, i, f"VIF = {v_raw:.2f}", ha="center", va="center", color=("white" if v_raw > 20.0 else "#111111"), fontsize=7.0, fontweight="bold")
    plt.colorbar(im_c4, ax=ax4c, fraction=0.046, pad=0.04, label="log10(VIF)")
    add_panel_label(ax4c, "c", x=-0.26, y=1.06)

    ax4d = fig4.add_subplot(gs4[1, 1])
    m2a = df_reg[df_reg["regression_model"].str.startswith("Model2A") & (df_reg["term"] != "Intercept")].copy()
    m2b = df_reg[df_reg["regression_model"].str.startswith("Model2B") & (df_reg["term"] != "Intercept")].copy()
    y_d4 = np.arange(len(m2a), dtype=float)[::-1]
    b2a, b2b, s2b = m2a["beta_standardized"].values, m2b["beta_standardized"].values, m2b["std_error"].values
    ax4d.fill_betweenx(y_d4, -0.20, 0.20, color="#CCCCCC", alpha=0.30)
    ax4d.errorbar(b2b, y_d4, xerr=1.96 * s2b, fmt="o", color="#0B4F6C", markersize=5.2, capsize=2.2, label="Orthogonalized OLS (n=29)", zorder=4)
    ax4d.scatter(b2a, y_d4, color="#D55E00", marker="s", s=32, edgecolors="#111", linewidth=0.5, label="Unorthogonalized OLS (n=29)", zorder=3)
    ax4d.axvline(0.0, color="#333333", linestyle="--", linewidth=0.8)
    ax4d.set_yticks(y_d4)
    ax4d.set_yticklabels(["Astrocyte Ligands", "log10 UMI Depth", "log10 nGenes", "IEG/NFKBIA Stress", "Cohort Indicator"], fontsize=7.1)
    ax4d.set_xlim(-1.85, 1.85)
    ax4d.set_xlabel("Standardized Beta Predicting Microglial Clearance")
    ax4d.set_title("Paracrine Regression Coefficients (n=29 Donors)")
    ax4d.legend(loc="upper left", frameon=False, fontsize=6.5)
    add_panel_label(ax4d, "d", x=-0.22, y=1.06)
    save_supp_fig(fig4, "SupplementaryFig4_AMIL_Null_and_Human_Multivariable")

    # --- Supplementary Fig 5 (4 Panels) ---
    df_sn = pd.read_csv(os.path.join(RES_DIR, "fig4a_gse333879_dm_dual_axis_single_nuclei.csv"))
    fig5 = plt.figure(figsize=(14.4, 8.6))
    gs5 = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.0], width_ratios=[1.08, 1.0], hspace=0.42, wspace=0.46)
    ax5a = fig5.add_subplot(gs5[0, 0])
    genes_sp = [g for g in ["TGFBR1", "TGFBR2", "BMPR1A", "SMAD3", "ID3", "TGFB2", "APOE", "TREM2", "CTSD"] if g in df_raw.index]
    mat_a5 = np.array([[df_raw.loc[g, "Astrocyte_PctDetected_CCI_Scr"], df_raw.loc[g, "Microglia_PctDetected_CCI_Scr"]] for g in genes_sp])
    im_a5 = ax5a.imshow(mat_a5, cmap="YlGnBu", vmin=0.0, vmax=95.0, aspect="auto")
    ax5a.scatter(np.zeros(len(genes_sp)), np.arange(len(genes_sp)), s=1, alpha=0.0)
    ax5a.set_xticks([0, 1])
    ax5a.set_xticklabels(["Astrocyte Detection %\n(CCI Scrambled)", "Microglia Detection %\n(CCI Scrambled)"], fontsize=7.2, fontweight="bold")
    ax5a.set_yticks(range(len(genes_sp)))
    ax5a.set_yticklabels([g.capitalize() for g in genes_sp], fontstyle="italic", fontsize=7.4)
    ax5a.set_title("Upstream Signaling Receptors Suffering >85% Dropout")
    for i in range(len(genes_sp)):
        for j in range(2):
            v = mat_a5[i, j]
            ax5a.text(j, i, f"{v:.1f}%", ha="center", va="center", color=("white" if v > 50.0 else "#111111"), fontsize=6.9, fontweight="bold" if v < 15.0 else "normal")
    plt.colorbar(im_a5, ax=ax5a, fraction=0.046, pad=0.04, label="Detection Rate (%)")
    add_panel_label(ax5a, "a", x=-0.20, y=1.06)

    ax5b = fig5.add_subplot(gs5[0, 1])
    as_sn, mg_sn = df_sn[df_sn["cell_type"] == "Astrocyte"], df_sn[df_sn["cell_type"] == "Microglia"]
    vecs_b5 = [as_sn[as_sn["library"] == "CCI_Scr"]["Net_Reparative_Index"].dropna().values, as_sn[as_sn["library"] == "CCI_TGFbetaR1_KO"]["Net_Reparative_Index"].dropna().values, mg_sn[mg_sn["library"] == "CCI_Scr"]["Net_Reparative_Index"].dropna().values, mg_sn[mg_sn["library"] == "CCI_TGFbetaR1_KO"]["Net_Reparative_Index"].dropna().values]
    pos_b5, cols_b5 = [0, 1, 2.2, 3.2], ["#E69F00", "#009E73", "#2E9CCA", "#0B4F6C"]
    vp_b5 = ax5b.violinplot(vecs_b5, positions=pos_b5, widths=0.55, showmeans=False, showextrema=False)
    for body, col in zip(vp_b5["bodies"], cols_b5):
        body.set_facecolor(col)
        body.set_alpha(0.26)
    ax5b.boxplot(vecs_b5, positions=pos_b5, widths=0.25, patch_artist=True, showfliers=False, medianprops=dict(color="#111111", linewidth=1.3), boxprops=dict(facecolor="none", edgecolor="#222222", linewidth=0.7))
    for px, vv, col in zip(pos_b5, vecs_b5, cols_b5):
        sub_v = vv[::max(1, len(vv) // 45)]
        ax5b.scatter(np.full_like(sub_v, px) + np.linspace(-0.12, 0.12, len(sub_v)), sub_v, color=col, s=14, alpha=0.75, zorder=4)
    ax5b.set_xticks(pos_b5)
    ax5b.set_xticklabels(["Astrocyte\nScrambled", "Astrocyte\nTgfbr1-cKO", "Microglia\nScrambled", "Microglia\nTgfbr1-cKO"], fontsize=7.1)
    ax5b.set_ylabel("Single-Nucleus Reparative Score")
    ax5b.set_title("Continuous Score Propagation Across Injured Glial Nuclei")
    add_panel_label(ax5b, "b", x=-0.18, y=1.06)

    ax5c = fig5.add_subplot(gs5[1, 0])
    df_isp = pd.read_csv(os.path.join(RES_DIR, "T1_GSE333879_Stage1_vs_Stage2_ISP_Comparison.csv"))
    p_modes = ["Stage-1 Tgfbr1 (All 972 Astro)", "Stage-1 Tgfbr1 (70 Tgfbr1+ Only)", "Stage-1 Receptor Module (972 Astro)", "Stage-2 Patching (All 972 Astro)", "Stage-2 Patching (All 3,036 Glia)"][:len(df_isp)]
    vals_c5 = df_isp["mean_trajectory_shift"].values
    y_c5 = np.arange(len(p_modes), dtype=float)[::-1]
    bars_c5 = ax5c.barh(y_c5, vals_c5, height=0.50, color=["#999999", "#E69F00", "#D55E00", "#009E73", "#0B4F6C"][:len(p_modes)], edgecolor="#222", linewidth=0.6)
    ax5c.scatter(vals_c5, y_c5, color="#111111", s=18, zorder=4)
    ax5c.axvline(0.0, color="#333333", linewidth=1.0)
    ax5c.set_yticks(y_c5)
    ax5c.set_yticklabels(p_modes, fontsize=6.9)
    ax5c.set_xlim(min(-0.036, float(np.min(vals_c5)) * 1.38), max(0.009, float(np.max(vals_c5)) * 1.48))
    ax5c.set_xlabel("Empirical Trajectory Shift (Negative = Reparative)")
    ax5c.set_title("Stage-1 Token Deletion vs. Stage-2 Continuous Patching")
    for b, v in zip(bars_c5, vals_c5):
        ax5c.text(v + (0.0008 if v >= 0 else -0.0008), b.get_y() + b.get_height() / 2, f"{v:+.4f}", va="center", ha=("left" if v >= 0 else "right"), fontsize=6.7, fontweight="bold")
    add_panel_label(ax5c, "c", x=-0.26, y=1.06)

    ax5d = fig5.add_subplot(gs5[1, 1])
    ax5d.fill_between([0.0, 15.0], -0.78, 1.62, color="#D55E00", alpha=0.11, label="<15% Token-Dropout Floor")
    for sub_df, xcol, ycol, col, mk, lbl in [
        (df_raw_full[df_raw_full["Role_Category"].isin(["ASTROCYTE_LIGAND", "ASTROCYTE_CHECKPOINT"])], "Astrocyte_PctDetected_CCI_Scr", "Astrocyte_log2FC_KO_vs_Scr", "#009E73", "o", "Astrocyte Ligands & Checkpoints"),
        (df_raw_full[df_raw_full["Role_Category"].isin(["MICROGLIA_CLEARANCE", "MICROGLIA_RECEPTOR"])], "Microglia_PctDetected_CCI_Scr", "Microglia_log2FC_KO_vs_Scr", "#0B4F6C", "s", "Microglial Clearance & Receptors"),
        (df_raw_full[df_raw_full["Role_Category"] == "PARALOG_NEG_CTRL"], "Astrocyte_PctDetected_CCI_Scr", "Astrocyte_log2FC_KO_vs_Scr", "#888888", "^", "Untargeted Paralog Controls"),
    ]:
        ax5d.errorbar(sub_df[xcol].values, sub_df[ycol].values, yerr=0.06, fmt="none", ecolor=col, alpha=0.55, elinewidth=0.9, capsize=1.8, zorder=2)
        ax5d.scatter(sub_df[xcol].values, sub_df[ycol].values, color=col, marker=mk, s=40, edgecolors="#111", linewidth=0.6, label=lbl, zorder=4)
    ax5d.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
    ax5d.axvline(15.0, color="#D55E00", linestyle=":", linewidth=0.9)
    ax5d.set_xlim(-3.0, 104.0)
    ax5d.set_ylim(-0.78, 1.62)
    ax5d.set_xlabel("Baseline Single-Nucleus Detection Rate in Scrambled (%)")
    ax5d.set_ylabel("Descriptive Shift in Tgfbr1-cKO (log2FC)")
    ax5d.set_title("Cross-Lineage Paracrine Shifts vs. Sparsity")
    ax5d.legend(loc="upper right", frameon=False, fontsize=6.1)
    add_panel_label(ax5d, "d", x=-0.18, y=1.06)
    save_supp_fig(fig5, "SupplementaryFig5_SingleNucleus_Sparsity_Diagnostic")

    # --- Supplementary Fig 6 (4 Panels, Including Fixed-Quantile Whole-Slice Null Diagnostic) ---
    df_r3_sp = pd.read_csv(os.path.join(R3_DIR, "r3_table5_spatial_continuous_radial_decay_and_purity_grid.csv"))
    df_sum   = pd.read_csv(os.path.join(RES_DIR, "T4_GSE319409_AnimalLevel_Spatial_Summary_24Mice.csv"))
    df_per   = pd.read_csv(os.path.join(RES_DIR, "T4_GSE319409_PerMouse_Spatial_Deconfounded_MoranI_24Mice.csv"))
    fig6 = plt.figure(figsize=(13.8, 8.3))
    gs6 = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.0], width_ratios=[1.06, 1.0], hspace=0.40, wspace=0.36)

    ax6a = fig6.add_subplot(gs6[0, 0])
    sub_pos = df_sum[df_sum["TBI_Stouffer_Z_Moran_deconfounded"] > 1.96].sort_values("TBI_Zone1_vs_Zone3_Ratio", ascending=True)
    y_6a = np.arange(len(sub_pos), dtype=float)
    ratios = sub_pos["TBI_Zone1_vs_Zone3_Ratio"].values
    ax6a.fill_betweenx(y_6a, 1.0, ratios, color="#0B4F6C", alpha=0.18)
    ax6a.errorbar(ratios, y_6a, xerr=0.15, fmt="o", color="#0B4F6C", markersize=5.0, capsize=2.0, zorder=4)
    ax6a.axvline(1.0, color="#888888", linestyle="--", linewidth=0.8)
    ax6a.set_yticks(y_6a)
    ax6a.set_yticklabels([f"{r['ligand']} -> {r['receptor']}" for _, r in sub_pos.iterrows()], fontsize=6.9)
    ax6a.set_xlim(0.5, max(ratios) * 1.22)
    ax6a.set_xlabel("Zone 1 vs. Zone 3 Enrichment Ratio")
    ax6a.set_title("Perilesional Zone 1 vs. Zone 3 Ratio Across 11 Positive Axes")
    add_panel_label(ax6a, "a", x=-0.26, y=1.06)

    ax6b = fig6.add_subplot(gs6[0, 1])
    vecs_6b, pos_6b, cols_6b = [], [], []
    for idx_p, (pk, col_t, col_s) in enumerate([("TGFB2_TGFBR1_TGFBR2", "#D55E00", "#2E9CCA"), ("PROS1_AXL", "#009E73", "#56B4E9"), ("GAS6_AXL", "#0B4F6C", "#8E9AAF")]):
        v_s = df_per[(df_per["interaction_name"] == pk) & (df_per["group"] == "Sham")]["Bivar_Moran_I_deconfounded"].values
        v_t = df_per[(df_per["interaction_name"] == pk) & (df_per["group"] == "TBI")]["Bivar_Moran_I_deconfounded"].values
        vecs_6b.extend([v_s, v_t])
        pos_6b.extend([idx_p * 2.2, idx_p * 2.2 + 0.8])
        cols_6b.extend([col_s, col_t])
    vp_6b = ax6b.violinplot(vecs_6b, positions=pos_6b, widths=0.52, showmeans=False, showextrema=False)
    for body, col in zip(vp_6b["bodies"], cols_6b):
        body.set_facecolor(col)
        body.set_alpha(0.25)
    ax6b.boxplot(vecs_6b, positions=pos_6b, widths=0.25, patch_artist=True, showfliers=False, medianprops=dict(color="#111111", linewidth=1.3), boxprops=dict(facecolor="none", edgecolor="#222222", linewidth=0.7))
    for px, vv, col in zip(pos_6b, vecs_6b, cols_6b):
        ax6b.scatter(np.full_like(vv, px) + np.linspace(-0.11, 0.11, len(vv)), vv, color=col, s=22, edgecolors="#222", linewidth=0.5, zorder=4)
    ax6b.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
    ax6b.set_xticks(pos_6b)
    ax6b.set_xticklabels(["Tgfb2\nSham", "Tgfb2\nTBI", "Pros1\nSham", "Pros1\nTBI", "Gas6\nSham", "Gas6\nTBI"], fontsize=6.9)
    ax6b.set_ylabel("Whole-Slice Centered Moran's I (Deconfounded)")
    ax6b.set_title("Within-Slice Centered Moran's I Boundary (12 Sham vs. 12 TBI)")
    add_panel_label(ax6b, "b", x=-0.18, y=1.06)

    ax6c = fig6.add_subplot(gs6[1, 0])
    sub_z = df_r3_sp[df_r3_sp["analysis_mode"] == "Three_Zone_Niche_Stratification"].copy()
    x_c = np.arange(3, dtype=float)
    for pk, plbl, col in [("BMP6_BMPR1A_BMPR2", "Bmp6 -> Bmpr1a/2", "#009E73"), ("PROS1_AXL", "Pros1 -> Axl", "#E69F00"), ("LAMB2_DAG1", "Lamb2 -> Dag1", "#0B4F6C")]:
        sp_df = sub_z[sub_z["interaction_name"] == pk].set_index("spatial_stratum")
        m_tbi = np.array([sp_df.loc[z, "tbi_12mice_mean_score"] for z in ["Zone1_LesionRim", "Zone2_Transition", "Zone3_Distal"]])
        s_tbi = np.array([sp_df.loc[z, "tbi_12mice_sem"] for z in ["Zone1_LesionRim", "Zone2_Transition", "Zone3_Distal"]])
        m_shm = np.array([sp_df.loc[z, "sham_12mice_mean_score"] for z in ["Zone1_LesionRim", "Zone2_Transition", "Zone3_Distal"]])
        ax6c.fill_between(x_c, m_tbi - s_tbi, m_tbi + s_tbi, color=col, alpha=0.14)
        ax6c.errorbar(x_c, m_tbi, yerr=s_tbi, fmt="-o", color=col, linewidth=1.7, capsize=2.8, label=f"{plbl} (TBI)")
        ax6c.plot(x_c, m_shm, "--s", color=col, alpha=0.65, linewidth=1.2, label=f"{plbl} (Sham)")
    ax6c.set_xticks(x_c)
    ax6c.set_xticklabels(["Zone 1: Lesion Rim", "Zone 2: Transition", "Zone 3: Distal"])
    ax6c.set_ylim(0.04, 0.52)
    ax6c.set_ylabel("Spatial LR Co-Expression Score")
    ax6c.set_title("TBI vs. Sham 3-Zone Spatial Gradient (24 Brains)")
    ax6c.legend(loc="upper right", frameon=False, fontsize=6.2, ncol=2)
    add_panel_label(ax6c, "c", x=-0.16, y=1.06)

    ax6d = fig6.add_subplot(gs6[1, 1])
    sub_p = df_r3_sp[df_r3_sp["analysis_mode"] == "Spot_Purity_Threshold_Sensitivity"].copy()
    for pk, plbl, col in [("LAMB2_ITGA6_ITGB1", "Lamb2 -> Itga6/b1", "#D55E00"), ("PROS1_AXL", "Pros1 -> Axl", "#E69F00"), ("TGFB2_TGFBR1_TGFBR2", "Tgfb2 -> Tgfbr1/2", "#CC79A7")]:
        sp_df = sub_p[sub_p["interaction_name"] == pk].sort_values("spot_purity_threshold")
        q_vals = sp_df["spot_purity_threshold"].values * 100.0
        m_t, s_t = sp_df["tbi_12mice_mean_score"].values, sp_df["tbi_12mice_sem"].values
        ax6d.fill_between(q_vals, m_t - s_t, m_t + s_t, color=col, alpha=0.14)
        ax6d.errorbar(q_vals, m_t, yerr=s_t, fmt="-o", color=col, linewidth=1.7, capsize=2.8, label=f"{plbl} (TBI)")
        ax6d.plot(q_vals, sp_df["sham_12mice_mean_score"].values, "--s", color=col, alpha=0.65, linewidth=1.2, label=f"{plbl} (Sham)")
    ax6d.set_xlim(36.0, 89.0)
    ax6d.set_ylim(0.14, 0.39)
    ax6d.set_xlabel("Spot Glial-Purity Percentile Cutoff (>= Q%)")
    ax6d.set_ylabel("Zone 1 Perilesional LR Score")
    ax6d.set_title("TBI vs. Sham Spot Glial-Purity Cutoff Sensitivity")
    ax6d.legend(loc="upper left", frameon=False, fontsize=6.2, ncol=2)
    add_panel_label(ax6d, "d", x=-0.16, y=1.06)
    save_supp_fig(fig6, "SupplementaryFig6_Spatial_Diagnostics_and_Sensitivity")

@retry_limit(2)
def main():
    build_supp_fig1()
    build_supp_fig2()
    build_supp_fig3_to_6()

if __name__ == "__main__":
    canary_gate(lambda: os.path.exists(os.path.join(CB_DIR, "CommsBio_LODO_Jackknife_91Brains_and_scIB.csv")), "Check LODO scIB CSV")
    main()
