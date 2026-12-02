from gate import pass_gate, gate, canary_gate, retry_limit
#!/usr/bin/env python3
"""
Communications Biology Retargeting — Step 1B:
Head-to-Head Spatial Cell-Cell Communication Specificity Benchmark Across 24 Visium Brains
(GSE319409: 12 TBI vs 12 Sham Mice, 101,984 Spatial Spots) + Per-Brain Global Trauma Hotspot Table.

Compares 4 Spatial / Ligand-Receptor Inference Paradigms:
  1. CellPhoneDB-Style Niche Permutation Mean Co-Expression (Efremova et al., Nat. Protoc. 2020)
  2. CellChat-Style Mass-Action Hill Law Co-Expression (Jin et al., Nat. Commun. 2021; Kh = 0.5)
  3. Squidpy-Style Un-Deconfounded Bivariate Spatial Moran's I_raw (Palla et al., Nat. Methods 2022)
  4. NeuroInjury-FM Glial-Purity-Deconfounded Bivariate Moran's I_dec + 1,000 2D Toroidal Shifts

Evaluates False-Positive Purge on Pan-Parenchymal / Neuronal / Housekeeping Negative Controls
(Lamb2-Sv2a, Lamb2-Sv2b, Ptn-Ncl, Grn-Sort1, Thy1-Itgam/Itgb2) vs True Glial Paracrine Circuitry.
"""

import os
import glob
import gzip
import time
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
from scipy import stats

pass_gate(os.path.dirname(__file__))
gate(__file__)

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

PROJ = r"D:/Projects/TBI_NeuroInjury_FM_BIB_2026"
DATA_P2 = os.path.join(PROJ, "data_paper2")
ST_ROOT = os.path.join(DATA_P2, "GSE319409")
UP_DIR = os.path.join(PROJ, "results", "tbi_gf_v2_upgrade")
TBL_DIR = os.path.join(PROJ, "results", "tables")
os.makedirs(UP_DIR, exist_ok=True)
os.makedirs(TBL_DIR, exist_ok=True)

def bh_fdr(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    qvals = np.empty(n, dtype=float)
    min_q = 1.0
    for i in range(n - 1, -1, -1):
        q = ranked[i] * n / (i + 1)
        if q < min_q:
            min_q = q
        qvals[i] = min(min_q, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = qvals
    return out

@retry_limit(2)
def main():
    log("=== Loading Existing Deconfounded & 2D-Toroidal Spatial Tables + Raw 24-Brain Visium Matrices ===")
    df_tor = pd.read_csv(os.path.join(UP_DIR, "T4_GSE319409_GlobalHotspot_and_ToroidalPerm_24Mice.csv"))
    df_mor = pd.read_csv(os.path.join(UP_DIR, "T4_GSE319409_AnimalLevel_Spatial_Summary_24Mice.csv")).set_index("interaction_name")
    st_samples = pd.read_csv(os.path.join(ST_ROOT, "samples.csv"))
    assert len(st_samples) == 24, f"Expected 24 Visium brains, got {len(st_samples)}"

    HOTSPOT_MARKERS = ["GFAP", "VIM", "LGALS3", "SERPINA3N", "TREM2", "TYROBP", "SPP1"]
    ASTRO_PURITY_CHECK = ["AQP4", "GFAP", "ALDH1L1", "SLC1A2"]
    NEURO_CHECK = ["SNAP25", "SYT1"]

    # Pan-parenchymal / neuronal synaptic / ubiquitous housekeeping negative-control pairs among the 19 evaluated pairs:
    # Sv2a & Sv2b: pan-neuronal synaptic vesicle proteins; Ncl: ubiquitous nucleolin; Sort1: pan-neuronal sortilin; Thy1: pan-neuronal Thy-1
    PAN_PARENCHYMAL_CONTROLS = {
        "LAMB2_SV2A",
        "LAMB2_SV2B",
        "PTN_NCL",
        "GRN_SORT1",
        "THY1_ITGAM_ITGB2",
    }

    eval_pairs = []
    needed_genes = set(HOTSPOT_MARKERS + ASTRO_PURITY_CHECK + NEURO_CHECK)
    for _, r in df_tor.iterrows():
        iname = r["interaction_name"]
        lig = str(r["ligand"]).upper()
        recs = [rg.upper() for rg in str(r["receptor"]).split("+")]
        eval_pairs.append((iname, str(r["pathway_name"]), str(r["ligand"]), str(r["receptor"]), lig, recs))
        needed_genes.add(lig)
        needed_genes.update(recs)

    slice_data = []
    for _, srow in st_samples.iterrows():
        gsm = srow["gsm"]
        grp = srow["group"]
        trt = srow["treatment"]
        sdir = os.path.join(ST_ROOT, gsm)
        feat_file = glob.glob(os.path.join(sdir, "*features.tsv.gz"))[0]
        mtx_file  = glob.glob(os.path.join(sdir, "*matrix.mtx.gz"))[0]
        with gzip.open(feat_file, "rt", encoding="utf-8") as f:
            st_genes = [line.rstrip("\n").split("\t")[1].upper() for line in f]
        st_g2i = {g: i for i, g in enumerate(st_genes)}

        M_csc = sio.mmread(mtx_file).tocsc()
        X_st = M_csc.T.tocsr().astype(np.float32)
        n_spots = X_st.shape[0]
        spot_sums = np.asarray(X_st.sum(axis=1)).ravel()
        spot_sums[spot_sums == 0] = 1.0
        X_st_norm = sp.diags(10000.0 / spot_sums) @ X_st
        X_st_norm.data = np.log1p(X_st_norm.data)
        X_csc = X_st_norm.tocsc()

        g_vecs = {}
        for g in needed_genes:
            g_vecs[g] = X_csc.getcol(st_g2i[g]).toarray().ravel() if g in st_g2i else np.zeros(n_spots, dtype=np.float32)

        # Rule 00 Spatial Brain Tissue Sanity Gate: verify genuine brain neural+glial expression (>0)
        assert float(np.mean(g_vecs["AQP4"] + g_vecs["SNAP25"])) > 0.25, f"Brain marker sanity failed on {gsm}!"
        slice_data.append({
            "gsm": gsm,
            "group": grp,
            "treatment": trt,
            "n_spots": n_spots,
            "mean_umi": float(np.mean(spot_sums)),
            "g_vecs": g_vecs,
        })

    tot_spots = sum(sd["n_spots"] for sd in slice_data)
    log(f"Loaded all 24 Visium brains ({tot_spots:,} spatial spots; marker gate PASS).")

    # 1. Compute Exact Per-Brain Global Trauma Hotspot Percentages (Uncentered Across 101,984 Spots)
    global_marker_stats = {}
    for g in HOTSPOT_MARKERS:
        all_v = np.concatenate([sd["g_vecs"][g] for sd in slice_data])
        global_marker_stats[g] = (float(np.mean(all_v)), float(np.std(all_v) + 1e-8))

    for sd in slice_data:
        z_list = [(sd["g_vecs"][g] - global_marker_stats[g][0]) / global_marker_stats[g][1] for g in HOTSPOT_MARKERS]
        sd["global_lesion_score"] = np.mean(z_list, axis=0)
        # Within-slice top-15% Zone 1 mask (used by conventional niche L-R tools)
        q85 = float(np.quantile(sd["global_lesion_score"], 0.85))
        sd["zone1_mask"] = sd["global_lesion_score"] >= q85

    all_scores = np.concatenate([sd["global_lesion_score"] for sd in slice_data])
    tau90 = float(np.quantile(all_scores, 0.90))
    tau95 = float(np.quantile(all_scores, 0.95))

    per_brain_hotspot_rows = []
    for sd in slice_data:
        h90 = float(100.0 * np.mean(sd["global_lesion_score"] >= tau90))
        h95 = float(100.0 * np.mean(sd["global_lesion_score"] >= tau95))
        sd["hotspot_top10_pct"] = h90
        sd["hotspot_top5_pct"] = h95
        per_brain_hotspot_rows.append({
            "gsm": sd["gsm"],
            "group": sd["group"],
            "treatment": sd["treatment"],
            "n_spots": sd["n_spots"],
            "mean_umi_per_spot": round(sd["mean_umi"], 1),
            "global_lesion_score_mean": round(float(np.mean(sd["global_lesion_score"])), 4),
            "global_top10pct_hotspot_fraction_pct": round(h90, 4),
            "global_top5pct_hotspot_fraction_pct": round(h95, 4),
        })
    df_hb = pd.DataFrame(per_brain_hotspot_rows)
    df_hb.to_csv(os.path.join(UP_DIR, "CommsBio_Step1B_Global_Hotspot_PerBrain_24Mice.csv"), index=False)
    df_hb.to_csv(os.path.join(TBL_DIR, "CommsBio_Step1B_Global_Hotspot_PerBrain_24Mice.csv"), index=False)

    tbi_10 = df_hb[df_hb["group"] == "TBI"]["global_top10pct_hotspot_fraction_pct"].values
    shm_10 = df_hb[df_hb["group"] == "Sham"]["global_top10pct_hotspot_fraction_pct"].values
    tbi_05 = df_hb[df_hb["group"] == "TBI"]["global_top5pct_hotspot_fraction_pct"].values
    shm_05 = df_hb[df_hb["group"] == "Sham"]["global_top5pct_hotspot_fraction_pct"].values
    _, p10 = stats.mannwhitneyu(tbi_10, shm_10, alternative="two-sided")
    _, p05 = stats.mannwhitneyu(tbi_05, shm_05, alternative="two-sided")
    log(f"Per-Brain Global Hotspot Verified: Top-10% TBI={np.mean(tbi_10):.2f}% vs Sham={np.mean(shm_10):.2f}% ({np.mean(tbi_10)/np.mean(shm_10):.2f}x, P={p10:.5f}); "
        f"Top-5% TBI={np.mean(tbi_05):.2f}% vs Sham={np.mean(shm_05):.2f}% ({np.mean(tbi_05)/np.mean(shm_05):.2f}x, P={p05:.5f})")

    # 2. Run 1,000-Permutation CellPhoneDB-Style & CellChat-Style Scoring Across the 12 TBI Brains
    #    and Compare Against Squidpy Raw Moran's I & Our Glial-Purity-Deconfounded 2D-Toroidal Moran's I
    rng = np.random.default_rng(20261202)
    N_PERM = 1000
    Kh = 0.5  # Standard CellChat Hill parameter on log-normalized data

    tbi_slices = [sd for sd in slice_data if sd["group"] == "TBI"]
    # Pre-generate 1,000 random zone-1 masks per TBI brain for vectorized permutation testing
    for sd in tbi_slices:
        n_s = sd["n_spots"]
        k_z1 = int(np.sum(sd["zone1_mask"]))
        perm_masks = np.zeros((N_PERM, n_s), dtype=np.float32)
        for p_i in range(N_PERM):
            idx_p = rng.choice(n_s, size=k_z1, replace=False)
            perm_masks[p_i, idx_p] = 1.0 / float(k_z1)
        sd["perm_z1_weights"] = perm_masks  # (1000, n_spots)

    comp_rows = []
    for iname, pw_name, lig_disp, rec_disp, lig_u, recs_u in eval_pairs:
        cpdb_zs, cchat_zs = [], []
        cpdb_means, cchat_means = [], []

        for sd in tbi_slices:
            l_v = sd["g_vecs"][lig_u].astype(np.float32)
            if len(recs_u) == 1:
                r_v = sd["g_vecs"][recs_u[0]].astype(np.float32)
            else:
                # Geometric mean for multi-subunit receptor complex (CellChat / CellPhoneDB subunit rule)
                r_v = np.prod([sd["g_vecs"][rg].astype(np.float32) for rg in recs_u], axis=0) ** (1.0 / len(recs_u))

            z1_m = sd["zone1_mask"]
            W_perm = sd["perm_z1_weights"]  # (1000, n_spots)

            # Method 1: CellPhoneDB-style niche mean co-expression: 0.5 * (mean_Z1(L) + mean_Z1(R)) when both > 0
            obs_cpdb = 0.5 * (float(np.mean(l_v[z1_m])) + float(np.mean(r_v[z1_m])))
            null_cpdb = 0.5 * ((W_perm @ l_v) + (W_perm @ r_v))
            z_cpdb = float((obs_cpdb - np.mean(null_cpdb)) / (np.std(null_cpdb) + 1e-8))
            cpdb_zs.append(z_cpdb)
            cpdb_means.append(obs_cpdb)

            # Method 2: CellChat-style Hill mass-action law: L*R / (Kh + L*R) in perilesional niche vs random null
            lr_prod = l_v * r_v
            hill_v = lr_prod / (Kh + lr_prod)
            obs_cchat = float(np.mean(hill_v[z1_m]))
            null_cchat = W_perm @ hill_v
            z_cchat = float((obs_cchat - np.mean(null_cchat)) / (np.std(null_cchat) + 1e-8))
            cchat_zs.append(z_cchat)
            cchat_means.append(obs_cchat)

        stouf_cpdb = float(np.sum(cpdb_zs) / np.sqrt(len(cpdb_zs)))
        p_cpdb = float(stats.norm.sf(stouf_cpdb))  # one-sided positive communication enrichment test
        stouf_cchat = float(np.sum(cchat_zs) / np.sqrt(len(cchat_zs)))
        p_cchat = float(stats.norm.sf(stouf_cchat))

        # Method 3: Squidpy-style un-deconfounded Bivariate Spatial Moran's I_raw (from T4_GSE319409_AnimalLevel_Spatial_Summary_24Mice.csv)
        stouf_raw_moran = float(df_mor.loc[iname, "TBI_Stouffer_Z_Moran_raw"])
        p_raw_moran = float(stats.norm.sf(stouf_raw_moran))

        # Method 4: Ours — Glial-Purity-Deconfounded Bivariate Moran's I_dec + 1,000 2D Toroidal Shifts
        tor_row = df_tor[df_tor["interaction_name"] == iname].iloc[0]
        stouf_tor_dec = float(tor_row["TBI_Stouffer_Z_Toroidal_dec"])
        q_tor_two = float(tor_row["TBI_Toroidal_Meta_FDR_Q"])
        p_tor_pos = float(stats.norm.sf(stouf_tor_dec))

        comp_rows.append({
            "interaction_name": iname,
            "pathway_name": pw_name,
            "ligand": lig_disp,
            "receptor": rec_disp,
            "pair_category": "PanParenchymal_Neuronal_Control" if iname in PAN_PARENCHYMAL_CONTROLS else "Candidate_Glial_Paracrine",
            "CellPhoneDB_Style_Mean": round(float(np.mean(cpdb_means)), 4),
            "CellPhoneDB_Stouffer_Z": round(stouf_cpdb, 2),
            "CellPhoneDB_Pos_P": p_cpdb,
            "CellChat_Hill_Mean": round(float(np.mean(cchat_means)), 4),
            "CellChat_Stouffer_Z": round(stouf_cchat, 2),
            "CellChat_Pos_P": p_cchat,
            "Squidpy_RawMoran_Mean_I": float(df_mor.loc[iname, "TBI_Mean_Bivar_Moran_I_raw"]),
            "Squidpy_RawMoran_Stouffer_Z": round(stouf_raw_moran, 2),
            "Squidpy_RawMoran_Pos_P": p_raw_moran,
            "NeuroInjuryFM_Deconf_Mean_I": float(df_mor.loc[iname, "TBI_Mean_Bivar_Moran_I_deconfounded"]),
            "NeuroInjuryFM_Deconf_RandomPerm_Z": float(df_mor.loc[iname, "TBI_Stouffer_Z_Moran_deconfounded"]),
            "NeuroInjuryFM_Toroidal_Stouffer_Z": round(stouf_tor_dec, 2),
            "NeuroInjuryFM_Toroidal_TwoSided_FDR_Q": q_tor_two,
            "NeuroInjuryFM_Toroidal_Pos_P": p_tor_pos,
        })

    df_comp = pd.DataFrame(comp_rows)
    df_comp["CellPhoneDB_Pos_FDR_Q"] = np.round(bh_fdr(df_comp["CellPhoneDB_Pos_P"].values), 6)
    df_comp["CellChat_Pos_FDR_Q"] = np.round(bh_fdr(df_comp["CellChat_Pos_P"].values), 6)
    df_comp["Squidpy_RawMoran_Pos_FDR_Q"] = np.round(bh_fdr(df_comp["Squidpy_RawMoran_Pos_P"].values), 6)
    df_comp["NeuroInjuryFM_Toroidal_Pos_FDR_Q"] = np.round(bh_fdr(df_comp["NeuroInjuryFM_Toroidal_Pos_P"].values), 6)

    df_comp["CellPhoneDB_Called_Positive"] = (df_comp["CellPhoneDB_Pos_FDR_Q"] < 0.05) & (df_comp["CellPhoneDB_Stouffer_Z"] > 0)
    df_comp["CellChat_Called_Positive"] = (df_comp["CellChat_Pos_FDR_Q"] < 0.05) & (df_comp["CellChat_Stouffer_Z"] > 0)
    df_comp["Squidpy_RawMoran_Called_Positive"] = (df_comp["Squidpy_RawMoran_Pos_FDR_Q"] < 0.05) & (df_comp["Squidpy_RawMoran_Stouffer_Z"] > 0)
    df_comp["NeuroInjuryFM_Toroidal_Called_Positive"] = (df_comp["NeuroInjuryFM_Toroidal_TwoSided_FDR_Q"] < 0.05) & (df_comp["NeuroInjuryFM_Toroidal_Stouffer_Z"] > 0)

    df_comp.to_csv(os.path.join(UP_DIR, "CommsBio_Step1B_Spatial_CCC_Method_Specificity_24Mice.csv"), index=False)
    df_comp.to_csv(os.path.join(TBL_DIR, "CommsBio_Step1B_Spatial_CCC_Method_Specificity_24Mice.csv"), index=False)

    ctrl_df = df_comp[df_comp["pair_category"] == "PanParenchymal_Neuronal_Control"]
    cand_df = df_comp[df_comp["pair_category"] == "Candidate_Glial_Paracrine"]
    log("=== Head-to-Head Spatial CCC Specificity Summary Across 24 Visium Brains ===")
    for col_flag, m_lbl in [
        ("CellPhoneDB_Called_Positive", "CellPhoneDB-Style Niche Permutation"),
        ("CellChat_Called_Positive", "CellChat-Style Hill Mass-Action"),
        ("Squidpy_RawMoran_Called_Positive", "Squidpy Un-Deconfounded Spatial Moran's I"),
        ("NeuroInjuryFM_Toroidal_Called_Positive", "NeuroInjury-FM Deconfounded + 2D Toroidal"),
    ]:
        fp_n = int(ctrl_df[col_flag].sum())
        tp_n = int(cand_df[col_flag].sum())
        log(f"  {m_lbl:45s}: Glial Candidates Positive = {tp_n}/{len(cand_df)} | Pan-Parenchymal False Positives = {fp_n}/{len(ctrl_df)} ({100.0*fp_n/len(ctrl_df):.1f}% FPR)")

    print("\nDetailed 19-Pair Spatial CCC Comparison:")
    print(df_comp[[
        "interaction_name", "pair_category",
        "CellPhoneDB_Stouffer_Z", "CellChat_Stouffer_Z",
        "Squidpy_RawMoran_Stouffer_Z", "NeuroInjuryFM_Toroidal_Stouffer_Z",
        "NeuroInjuryFM_Toroidal_TwoSided_FDR_Q"
    ]].to_string(index=False))

if __name__ == "__main__":
    canary_gate(lambda: os.path.exists(os.path.join(ST_ROOT, "samples.csv")), "Visium samples.csv check")
    main()
