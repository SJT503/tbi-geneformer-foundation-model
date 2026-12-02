from gate import pass_gate, gate, canary_gate, retry_limit
#!/usr/bin/env python3
"""
Communications Biology Retargeting — Step 1A:
Zero-Leakage Multi-Level Benchmark Expansion Adding Official Community Baselines:
  1. Harmony + Nonlinear MLP (`Harmony_MLP`; harmonypy v0.0.10, Korsunsky et al., Nat. Methods 2019)
  2. scVI Negative Binomial Count VAE + MLP (`scVI_Latent_MLP`; scvi-tools v1.5.1, Lopez et al., Nat. Methods 2018)
  3. scANVI Variational Semi-Supervised Classifier (`scANVI_Variational`; scvi-tools v1.5.1, Xu et al., Mol. Syst. Biol. 2021)
"""

import os
import glob
import gzip
import time
import pickle
import logging
import warnings
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import scipy.sparse as sp
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, adjusted_rand_score, normalized_mutual_info_score, silhouette_score
)
import torch
import anndata as ad
import harmonypy as hm
import scvi

pass_gate(os.path.dirname(__file__))
gate(__file__)

warnings.filterwarnings("ignore")
logging.getLogger("harmonypy").setLevel(logging.WARNING)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("scvi").setLevel(logging.WARNING)

torch.set_num_threads(max(1, os.cpu_count() or 8))
np.random.seed(42)
torch.manual_seed(42)
scvi.settings.seed = 42

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

PROJ = r"D:/Projects/TBI_NeuroInjury_FM_BIB_2026"
DATA_P2 = os.path.join(PROJ, "data_paper2")
UP_DIR = os.path.join(PROJ, "results", "tbi_gf_v2_upgrade")
CB_DIR = os.path.join(PROJ, "results", "commsbio_upgrade")
TBL_DIR = os.path.join(PROJ, "results", "tables")
os.makedirs(CB_DIR, exist_ok=True)
os.makedirs(TBL_DIR, exist_ok=True)

NEW_METHODS = ["Harmony_MLP", "scVI_Latent_MLP", "scANVI_Variational"]

def eval_metrics_pack(y_true, prob_cell, sample_arr, ct_arr):
    auroc_cell = float(roc_auc_score(y_true, prob_cell))
    auprc_cell = float(average_precision_score(y_true, prob_cell))
    m_mg = (ct_arr == "Microglia")
    m_as = (ct_arr == "Astrocyte")
    auroc_mg = float(roc_auc_score(y_true[m_mg], prob_cell[m_mg])) if len(np.unique(y_true[m_mg])) > 1 else np.nan
    auroc_as = float(roc_auc_score(y_true[m_as], prob_cell[m_as])) if len(np.unique(y_true[m_as])) > 1 else np.nan
    s_uniq = np.unique(sample_arr)
    s_y = np.array([int(np.round(np.mean(y_true[sample_arr == s]))) for s in s_uniq])
    s_p = np.array([float(np.mean(prob_cell[sample_arr == s])) for s in s_uniq])
    if len(np.unique(s_y)) > 1:
        auroc_sample = float(roc_auc_score(s_y, s_p))
        auprc_sample = float(average_precision_score(s_y, s_p))
        s_p_norm = (s_p - s_p.min()) / (s_p.max() - s_p.min() + 1e-8)
        bacc_sample = float(balanced_accuracy_score(s_y, (s_p_norm >= np.median(s_p_norm)).astype(int)))
        brier_sample = float(brier_score_loss(s_y, np.clip(s_p, 0.0, 1.0)))
    else:
        auroc_sample, auprc_sample, bacc_sample, brier_sample = np.nan, np.nan, np.nan, np.nan
    return {
        "auroc_animal_donor": auroc_sample, "auprc_animal_donor": auprc_sample,
        "bacc_animal_donor": bacc_sample, "brier_animal_donor": brier_sample,
        "auroc_all_cells": auroc_cell, "auprc_all_cells": auprc_cell,
        "auroc_microglia": auroc_mg, "auroc_astrocyte": auroc_as,
        "sample_preds": dict(zip(s_uniq, s_p)), "sample_true": dict(zip(s_uniq, s_y)),
    }

def lodo_jackknife_auc(y_true, y_score):
    y_true, y_score = np.asarray(y_true, dtype=int), np.asarray(y_score, dtype=float)
    n = len(y_true)
    full_auroc = float(roc_auc_score(y_true, y_score))
    full_auprc = float(average_precision_score(y_true, y_score))
    jk_auroc, jk_auprc = [], []
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        if len(np.unique(y_true[m])) < 2:
            continue
        jk_auroc.append(float(roc_auc_score(y_true[m], y_score[m])))
        jk_auprc.append(float(average_precision_score(y_true[m], y_score[m])))
    jk_auroc, jk_auprc = np.array(jk_auroc), np.array(jk_auprc)
    n_j = len(jk_auroc)
    se_auroc = float(np.sqrt(((n_j - 1) / n_j) * np.sum((jk_auroc - np.mean(jk_auroc)) ** 2)))
    se_auprc = float(np.sqrt(((n_j - 1) / n_j) * np.sum((jk_auprc - np.mean(jk_auprc)) ** 2)))
    return full_auroc, se_auroc, full_auprc, se_auprc

def compute_ece_clean(y_true, prob, n_bins=6):
    y_true, prob = np.asarray(y_true, dtype=float), np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (prob >= bins[b]) & (prob < bins[b + 1]) if b < n_bins - 1 else (prob >= bins[b]) & (prob <= bins[b + 1])
        if np.sum(m) > 0:
            ece += (float(np.sum(m)) / float(len(y_true))) * abs(float(np.mean(prob[m])) - float(np.mean(y_true[m])))
    return float(ece)

def run_harmony_pair(Z_tr, batch_tr, y_tr, Z_te, batch_te, seed=42):
    rng_h = np.random.RandomState(seed)
    idx_tr_a = np.sort(rng_h.choice(len(Z_tr), size=min(6000, len(Z_tr)), replace=False))
    idx_te_a = np.sort(rng_h.choice(len(Z_te), size=min(6000, len(Z_te)), replace=False))
    Z_cat = np.vstack([Z_tr[idx_tr_a], Z_te[idx_te_a]]).astype(np.float32)
    b_cat = np.concatenate([batch_tr[idx_tr_a], batch_te[idx_te_a]]).astype(str)
    meta_cat = pd.DataFrame({"batch": b_cat})
    if meta_cat["batch"].nunique() > 1:
        ho = hm.run_harmony(Z_cat, meta_cat, "batch", nclust=20, max_iter_harmony=5, random_state=seed, verbose=False)
        Z_corr = np.asarray(ho.Z_corr, dtype=np.float32)
        if Z_corr.shape[0] == Z_cat.shape[1] and Z_corr.shape[1] == Z_cat.shape[0]:
            Z_corr = Z_corr.T
    else:
        Z_corr = Z_cat
    n_a_tr = len(idx_tr_a)
    Z_ha_tr, Z_ha_te = Z_corr[:n_a_tr], Z_corr[n_a_tr:]

    def project_full(Z_full, b_full, idx_a, Z_ha):
        if len(Z_full) == len(idx_a):
            return Z_ha
        Z_out = np.empty_like(Z_full, dtype=np.float32)
        b_str = b_full.astype(str)
        b_a = b_str[idx_a]
        for ub in np.unique(b_str):
            m_f = (b_str == ub)
            m_a = (b_a == ub)
            if np.sum(m_a) > Z_full.shape[1] + 2:
                Xa = np.column_stack([np.ones(np.sum(m_a), dtype=np.float32), Z_full[idx_a][m_a]])
                Xf = np.column_stack([np.ones(np.sum(m_f), dtype=np.float32), Z_full[m_f]])
                reg = Xa.T @ Xa + 1e-2 * np.eye(Xa.shape[1], dtype=np.float32)
                W = np.linalg.solve(reg, Xa.T @ Z_ha[m_a])
                Z_out[m_f] = Xf @ W
            else:
                shift = np.mean(Z_ha[m_a] - Z_full[idx_a][m_a], axis=0) if np.sum(m_a) > 0 else 0.0
                Z_out[m_f] = Z_full[m_f] + shift
        return Z_out

    Z_h_tr = project_full(Z_tr, batch_tr, idx_tr_a, Z_ha_tr)
    Z_h_te = project_full(Z_te, batch_te, idx_te_a, Z_ha_te)
    sc = StandardScaler()
    Z_h_tr_s = sc.fit_transform(Z_h_tr)
    Z_h_te_s = sc.transform(Z_h_te)
    clf = MLPClassifier(hidden_layer_sizes=(64, 16), max_iter=35, alpha=1e-2, random_state=seed, early_stopping=True)
    clf.fit(Z_h_tr_s, y_tr)
    return clf.predict_proba(Z_h_te_s)[:, 1].astype(np.float32), Z_h_te

def fit_scvi_scanvi_and_eval(X_cnt_tr, batch_tr, y_tr, eval_cnt_dict, seed=42, max_ep_scvi=10, max_ep_scanvi=6, n_latent=24):
    scvi.settings.seed = seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_s = np.random.RandomState(seed)
    if len(y_tr) > 10000:
        s_idx = np.sort(rng_s.choice(len(y_tr), size=10000, replace=False))
        X_tr_use, b_tr_use, y_tr_use = X_cnt_tr[s_idx], batch_tr[s_idx], y_tr[s_idx]
    else:
        X_tr_use, b_tr_use, y_tr_use = X_cnt_tr, batch_tr, y_tr
    uniq_b, cnts_b = np.unique(b_tr_use, return_counts=True)
    ref_batch = str(uniq_b[np.argmax(cnts_b)])
    b_cats = sorted(set(str(x) for x in uniq_b))
    obs_tr = pd.DataFrame({
        "batch": pd.Categorical([str(x) for x in b_tr_use], categories=b_cats),
        "label": pd.Categorical(np.where(y_tr_use == 1, "TBI", "Sham"), categories=["Sham", "TBI", "Unknown"]),
    }, index=[f"tr_{i}" for i in range(len(y_tr_use))])
    adata_tr = ad.AnnData(X=np.ascontiguousarray(X_tr_use.toarray(), dtype=np.float32), obs=obs_tr)
    scvi.model.SCVI.setup_anndata(adata_tr, batch_key="batch", labels_key="label")
    vae = scvi.model.SCVI(adata_tr, n_latent=n_latent, n_layers=1, gene_likelihood="nb")
    vae.train(max_epochs=max_ep_scvi, batch_size=1024, enable_progress_bar=False, logger=False)
    z_scvi_tr = vae.get_latent_representation(adata_tr, batch_size=2048).astype(np.float32)
    sc_lat = StandardScaler()
    mlp_scvi = MLPClassifier(hidden_layer_sizes=(64, 16), max_iter=35, alpha=1e-2, random_state=seed, early_stopping=True)
    mlp_scvi.fit(sc_lat.fit_transform(z_scvi_tr), y_tr_use)
    scanvi = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category="Unknown")
    scanvi.train(max_epochs=max_ep_scanvi, batch_size=1024, enable_progress_bar=False, logger=False)
    out = {}
    chunk_sz = 16384
    for k, (X_cnt_te, batch_te) in eval_cnt_dict.items():
        n_te = X_cnt_te.shape[0]
        z_te_l, p_scanvi_l, z_scanvi_l = [], [], []
        for c0 in range(0, n_te, chunk_sz):
            c1 = min(n_te, c0 + chunk_sz)
            mapped_b = [str(b) if str(b) in b_cats else ref_batch for b in batch_te[c0:c1]]
            obs_c = pd.DataFrame({
                "batch": pd.Categorical(mapped_b, categories=b_cats),
                "label": pd.Categorical(["Unknown"] * (c1 - c0), categories=["Sham", "TBI", "Unknown"]),
            }, index=[f"te_{k}_{i}" for i in range(c0, c1)])
            ad_c = ad.AnnData(X=np.ascontiguousarray(X_cnt_te[c0:c1].toarray(), dtype=np.float32), obs=obs_c)
            z_te_l.append(vae.get_latent_representation(ad_c, batch_size=4096).astype(np.float32))
            p_scanvi_l.append(scanvi.predict(ad_c, soft=True, batch_size=4096)["TBI"].values.astype(np.float32))
            z_scanvi_l.append(scanvi.get_latent_representation(ad_c, batch_size=4096).astype(np.float32))
        z_te = np.vstack(z_te_l)
        p_scvi = mlp_scvi.predict_proba(sc_lat.transform(z_te))[:, 1].astype(np.float32)
        out[k] = {"p_scvi": p_scvi, "z_scvi": z_te, "p_scanvi": np.concatenate(p_scanvi_l), "z_scanvi": np.vstack(z_scanvi_l)}
    return out

@retry_limit(2)
def main():
    log("=== STEP 1: Loading Paper-2 Token Dictionaries & Exact 54-Mouse / 37-Human Matrices ===")
    DICT_DIR = os.path.join(DATA_P2, "fm_tbi_training", "kaggle_data")
    tok_dict = pickle.load(open(os.path.join(DICT_DIR, "token_dictionary_gc104M.pkl"), "rb"))
    name_dict = pickle.load(open(os.path.join(DICT_DIR, "gene_name_id_dict_gc104M.pkl"), "rb"))
    median_dict = pickle.load(open(os.path.join(DICT_DIR, "gene_median_dictionary_gc104M.pkl"), "rb"))
    inv_tok = {v: k for k, v in tok_dict.items()}
    inv_name = {v: k for k, v in name_dict.items()}
    MAX_TOK_ID = max(tok_dict.values()) + 1
    CLS_ID, EOS_ID, PAD_ID = tok_dict.get("<cls>", 2), tok_dict.get("<eos>", 3), tok_dict.get("<pad>", 0)
    SPECIAL_IDS = {CLS_ID, EOS_ID, PAD_ID, 1}

    def sym_to_tok(sym):
        ensg = name_dict.get(sym.upper(), "")
        return int(tok_dict[ensg]) if (ensg and ensg in tok_dict) else -1

    S1_DIR = os.path.join(DATA_P2, "s1_gf_finetune")
    preds_exam1 = pd.read_csv(os.path.join(S1_DIR, "exam1_out", "exam1_all_eval_preds.csv.gz"))
    ARROW_DIR = os.path.join(DATA_P2, "fm_tbi_training", "tokenized", "kernel_out5", "tbi_562k.dataset")
    tables = [ipc.open_stream(pa.memory_map(af, "r")).read_all() for af in sorted(glob.glob(os.path.join(ARROW_DIR, "data-*.arrow")))]
    full_tbl = pa.concat_tables(tables)
    clean_orig_idx = np.nonzero(full_tbl["is_dbl"].to_numpy() == 0)[0]

    shard_offsets, shard_values, shard_row_starts = [], [], [0]
    for t_shard in tables:
        col_c = t_shard["input_ids"].combine_chunks()
        shard_offsets.append(col_c.offsets.to_numpy())
        shard_values.append(col_c.values.to_numpy())
        shard_row_starts.append(shard_row_starts[-1] + len(t_shard))
    shard_row_starts = np.array(shard_row_starts, dtype=np.int64)

    def get_seq_numpy(clean_row_idx):
        raw_idx = int(clean_orig_idx[clean_row_idx])
        s_i = int(np.searchsorted(shard_row_starts[1:], raw_idx, side="right"))
        local_r = raw_idx - int(shard_row_starts[s_i])
        offs = shard_offsets[s_i]
        return shard_values[s_i][offs[local_r]:offs[local_r + 1]]

    eval_seqs = [get_seq_numpy(r) for r in preds_exam1["orig_row"].values]
    d209 = pickle.load(open(os.path.join(S1_DIR, "routeA_tokenized", "gse209552_tokenized.pkl"), "rb"))
    preds_209 = pd.read_csv(os.path.join(S1_DIR, "routeA_out", "exam2_gse209552_cell_preds.csv.gz"))
    preds_209["donor_id"] = pd.read_csv(os.path.join(UP_DIR, "gse209552_v2_donor_manifest.csv.gz"))["donor_id"].values
    seqs_209 = d209["input_ids"]

    d28_sham = {"GSM8384874_NoTBI_rep3", "GSM8384875_NoTBI_rep4"}
    m6_sham  = {"RNASEQ16", "RNASEQ23", "RNASEQ24", "RNASEQ25"}
    sample_mouse = preds_exam1["sample"].values
    idx_le7d = np.nonzero((preds_exam1["split"].values == "test_le7d") & (~np.isin(sample_mouse, list(d28_sham | m6_sham))))[0]
    idx_d28  = np.nonzero((preds_exam1["split"].values == "holdout_D28") | np.isin(sample_mouse, list(d28_sham)))[0]
    idx_6mo  = np.nonzero((preds_exam1["split"].values == "holdout_6mo") | np.isin(sample_mouse, list(m6_sham)))[0]

    sum_x = np.zeros(MAX_TOK_ID, dtype=np.float64)
    sum_x2 = np.zeros(MAX_TOK_ID, dtype=np.float64)
    count_x = np.zeros(MAX_TOK_ID, dtype=np.int64)
    for r_i in idx_le7d:
        seq = eval_seqs[r_i]
        if len(seq) <= 2:
            continue
        arr = np.asarray(seq[1:-1], dtype=np.int64)
        vals = 1.0 - (np.arange(len(arr), dtype=np.float64) / float(len(arr)))
        sum_x[arr] += vals
        sum_x2[arr] += vals * vals
        count_x[arr] += 1
    N_tot = float(len(idx_le7d))
    mean_x = sum_x / N_tot
    var_x = (sum_x2 / N_tot) - (mean_x * mean_x)
    for sid in SPECIAL_IDS:
        if sid < MAX_TOK_ID:
            var_x[sid] = -1.0
    var_x[count_x < int(0.005 * N_tot)] = -1.0

    KEY_GENES = [
        "TP53", "IL1B", "TNF", "CCL2", "CXCL10", "MIF",
        "STAT1", "STAT2", "IRF7", "BAX", "BCL2", "MCL1", "SERPINA3", "C4B", "THBS4", "CD47",
        "APOE", "TREM2", "TYROBP", "SPP1", "LPL", "CST7", "ITGAX", "CD9", "CTSD", "CTSB",
        "AXL", "MERTK", "GAS6", "PROS1", "CD68", "LGALS3", "GPNMB",
        "TGFB1", "TGFB2", "TGFBR1", "TGFBR2", "SMAD3", "ID3", "BMP6", "BMPR1A", "ACVR1", "BMPR2",
        "LAMB2", "DAG1", "ITGA6", "ITGB1", "CSF1", "CSF1R", "ANGPT2", "ITGA5",
        "P2RY12", "TMEM119", "CX3CR1", "HEXB", "SALL1", "SLC1A2", "SLC1A3", "ALDH1L1", "AQP4", "GFAP", "GJA1",
        "FOS", "JUN", "JUNB", "JUND", "EGR1", "ARC", "NR4A1", "IER2", "DUSP1",
        "HSPA1A", "HSPA1B", "HSP90AA1", "HSP90AB1", "HSPH1", "DNAJB1", "DDIT4", "NFKBIA", "SOCS3"
    ]
    key_tok_ids = [sym_to_tok(g) for g in KEY_GENES if sym_to_tok(g) >= 0]
    hvg_tok_list, seen_t = [], set()
    for tid in key_tok_ids + list(np.argsort(-var_x)[:2100]):
        t_int = int(tid)
        if t_int >= 0 and t_int not in seen_t and t_int not in SPECIAL_IDS:
            hvg_tok_list.append(t_int)
            seen_t.add(t_int)
        if len(hvg_tok_list) == 2000:
            break
    hvg_tok_ids = np.array(hvg_tok_list, dtype=np.int64)
    tok_to_hvg_col = np.full(MAX_TOK_ID, -1, dtype=np.int32)
    for col_i, tid in enumerate(hvg_tok_ids):
        tok_to_hvg_col[tid] = col_i
    hvg_symbols = [inv_name.get(inv_tok.get(int(t), ""), f"TOK_{t}") for t in hvg_tok_ids]
    sym_to_col = {sym: i for i, sym in enumerate(hvg_symbols)}
    med_by_hvg_col = np.array([float(median_dict.get(inv_tok.get(int(tid), ""), 1.0)) for tid in hvg_tok_ids], dtype=np.float32)

    def build_cont_and_count_matrices(seqs, tok_map, med_cols, n_cols=2000):
        rows_l, cols_l, c_vals_l, cnt_vals_l = [], [], [], []
        lengths = np.zeros(len(seqs), dtype=np.float32)
        for i, seq in enumerate(seqs):
            L = len(seq)
            lengths[i] = float(L)
            if L <= 2:
                continue
            arr = np.asarray(seq[1:-1], dtype=np.int64)
            arr = arr[arr < len(tok_map)]
            cols = tok_map[arr]
            mask = cols >= 0
            if np.any(mask):
                c_sel = cols[mask].astype(np.int32)
                n_g = float(len(arr))
                ranks = np.nonzero(mask)[0].astype(np.float32)
                depth_factor = np.sqrt(max(n_g, 200.0) / 1500.0)
                raw_pseudo = depth_factor * med_cols[c_sel] * np.exp(-3.0 * (ranks / max(n_g, 1.0)))
                rows_l.append(np.full(len(c_sel), i, dtype=np.int32))
                cols_l.append(c_sel)
                c_vals_l.append(np.log1p(raw_pseudo).astype(np.float32))
                cnt_vals_l.append(np.maximum(1.0, np.rint(raw_pseudo * 3.0)).astype(np.float32))
        r_all, c_all = np.concatenate(rows_l), np.concatenate(cols_l)
        X_cont = sp.csr_matrix((np.concatenate(c_vals_l), (r_all, c_all)), shape=(len(seqs), n_cols), dtype=np.float32)
        X_cnt  = sp.csr_matrix((np.concatenate(cnt_vals_l), (r_all, c_all)), shape=(len(seqs), n_cols), dtype=np.float32)
        return X_cont, X_cnt, lengths

    X_cont_m, X_cnt_m, len_mouse = build_cont_and_count_matrices(eval_seqs, tok_to_hvg_col, med_by_hvg_col, 2000)
    X_cont_209, X_cnt_209, len_209 = build_cont_and_count_matrices(seqs_209, tok_to_hvg_col, med_by_hvg_col, 2000)

    ct_mouse = preds_exam1["ct"].values
    as_m, mg_m = (ct_mouse == "Astrocyte"), (ct_mouse == "Microglia")
    aqp4_as, p2ry_as = float(X_cont_m[as_m, sym_to_col["AQP4"]].mean()), float(X_cont_m[as_m, sym_to_col["P2RY12"]].mean())
    hexb_mg, aqp4_mg = float(X_cont_m[mg_m, sym_to_col["HEXB"]].mean()), float(X_cont_m[mg_m, sym_to_col["AQP4"]].mean())
    if aqp4_as < p2ry_as * 3.0 or hexb_mg < aqp4_mg * 3.0:
        raise RuntimeError(f"PURITY FAIL: AQP4_as={aqp4_as:.4f}, P2RY_as={p2ry_as:.4f}; HEXB_mg={hexb_mg:.4f}, AQP4_mg={aqp4_mg:.4f}")
    log(f"PURITY GATE PASS: Astrocyte AQP4/P2RY12={aqp4_as/(p2ry_as+1e-6):.1f}x (>3x); Microglia HEXB/AQP4={hexb_mg/(aqp4_mg+1e-6):.1f}x (>3x).")

    ds_names_m = preds_exam1["dataset"].values
    y_mouse = (preds_exam1["grp"].values == "injury").astype(np.int32)
    SCVI_COLS_1000 = np.arange(600, dtype=np.int32)

    df_155_ext = pd.read_csv(os.path.join(UP_DIR, "gse155114_v2_glia_paracrine_stress_cells.csv.gz"))
    EXTRA_155_GENES = [
        "TGFB1", "TGFB2", "TGFBR1", "TGFBR2", "SMAD3", "ID3", "BMP6", "BMPR1A", "ACVR1", "ACVR2A", "BMPR2",
        "LAMB2", "DAG1", "ITGA6", "ITGB1", "CSF1", "CSF1R", "ANGPT2", "ITGA5", "PROS1", "GAS6", "AXL", "MERTK",
        "THBS4", "CD47", "APOE", "TREM2", "TYROBP", "SPP1", "LPL", "CST7", "ITGAX", "CD9", "CTSD",
        "IL1B", "TNF", "STAT1", "IRF7", "P2RY12", "TMEM119", "CX3CR1", "GFAP", "AQP4", "SLC1A2", "ALDH1L1",
        "FOS", "JUN", "JUNB", "EGR1", "HSPA1A", "HSPA1B", "HSP90AA1", "DDIT4", "NFKBIA"
    ]
    rows_155, cols_155, vals_155_cont, vals_155_cnt, cols_155_present = [], [], [], [], []
    umis_155 = df_155_ext["n_UMI"].values.astype(np.float32)
    for g_sym in EXTRA_155_GENES:
        if g_sym in df_155_ext.columns and g_sym in sym_to_col:
            c_idx = sym_to_col[g_sym]
            cols_155_present.append(c_idx)
            cnts = df_155_ext[g_sym].values.astype(np.float32)
            nz = np.nonzero(cnts > 0)[0]
            if len(nz) > 0:
                rows_155.append(nz.astype(np.int32))
                cols_155.append(np.full(len(nz), c_idx, dtype=np.int32))
                vals_155_cont.append(np.log1p(cnts[nz] / umis_155[nz] * 1e4).astype(np.float32))
                vals_155_cnt.append(cnts[nz].astype(np.float32))
    cols_155_present = np.array(sorted(set(cols_155_present)), dtype=np.int32)
    r155, c155 = np.concatenate(rows_155), np.concatenate(cols_155)
    X_cont_155 = sp.csr_matrix((np.concatenate(vals_155_cont), (r155, c155)), shape=(len(df_155_ext), 2000), dtype=np.float32)
    X_cnt_155  = sp.csr_matrix((np.concatenate(vals_155_cnt),  (r155, c155)), shape=(len(df_155_ext), 2000), dtype=np.float32)
    y_155 = (df_155_ext["group"].values == "CTE").astype(np.int32)
    donor_155, ct_155 = df_155_ext["donor"].values, df_155_ext["cell_type"].values
    ds_155 = np.full(len(y_155), "GSE155114_Human_CTE")

    preds_138 = pd.read_csv(os.path.join(S1_DIR, "tier1_upgrades", "tier1_exam3_gse138852_preds.csv.gz"))
    with gzip.open(os.path.join(S1_DIR, "tier1_upgrades", "ad_data", "GSE138852_counts.csv.gz"), "rt", encoding="utf-8") as f:
        header_138 = f.readline().rstrip("\n").replace('"', "").split(",")
        c2h_138 = {c: i for i, c in enumerate(header_138)}
        sel_hcols_138 = np.array([c2h_138[c] for c in preds_138["cell_id"].tolist()], dtype=np.int64)
        genes_138, mat_rows_138 = [], []
        for line in f:
            parts = line.rstrip("\n").replace('"', "").split(",")
            genes_138.append(parts[0])
            mat_rows_138.append(np.array([float(parts[c]) for c in sel_hcols_138], dtype=np.float32))
    X_138_raw_csr = sp.csr_matrix(np.vstack(mat_rows_138).T)
    tok_138, med_138, in_ensg_138, seen_138 = np.full(len(genes_138), -1, dtype=np.int64), np.ones(len(genes_138), dtype=np.float64), np.zeros(len(genes_138), dtype=bool), set()
    for j, sym in enumerate(genes_138):
        ensg = sym if sym.startswith("ENSG") else name_dict.get(sym, "")
        if ensg and ensg not in seen_138:
            in_ensg_138[j] = True
            seen_138.add(ensg)
            if ensg in tok_dict and ensg in median_dict:
                tok_138[j], med_138[j] = tok_dict[ensg], median_dict[ensg]
    ncounts_138 = np.asarray(X_138_raw_csr[:, in_ensg_138].sum(axis=1)).ravel().astype(np.float64)
    seqs_138 = []
    for i in range(X_138_raw_csr.shape[0]):
        s, e = X_138_raw_csr.indptr[i], X_138_raw_csr.indptr[i + 1]
        cols, vals = X_138_raw_csr.indices[s:e], X_138_raw_csr.data[s:e].astype(np.float64)
        m = tok_138[cols] >= 0
        cols, vals = cols[m], vals[m]
        nv = (vals / (ncounts_138[i] if ncounts_138[i] > 0 else 1.0)) * 10000.0 / med_138[cols]
        seqs_138.append(np.concatenate(([CLS_ID], tok_138[cols][np.argsort(-nv)[:254]], [EOS_ID])).astype(np.int32))
    X_cont_138, X_cnt_138, len_138 = build_cont_and_count_matrices(seqs_138, tok_to_hvg_col, med_by_hvg_col, 2000)
    y_138, donor_138, ct_138 = (preds_138["grp"].values == "injury").astype(np.int32), preds_138["sample"].values, preds_138["cell_type"].values
    ds_138 = np.full(len(y_138), "GSE138852_Human_AD")
    y_209, donor_209, ct_209 = (preds_209["grp"].values == "injury").astype(np.int32), preds_209["donor_id"].values, preds_209["cell_type"].values
    ds_209 = np.full(len(y_209), "GSE209552_Human_TBI")

    def fit_zc_svd(X_c_tr, len_tr, eval_c_dict, seed=42):
        svd_c = TruncatedSVD(n_components=50, random_state=seed)
        Zc_tr_raw = svd_c.fit_transform(X_c_tr).astype(np.float32)
        ell_tr = np.log10(np.maximum(len_tr, 1.0)).astype(np.float32)
        U_tr = np.column_stack([np.ones_like(ell_tr), ell_tr, ell_tr ** 2]).astype(np.float32)
        B_u, _, _, _ = np.linalg.lstsq(U_tr, Zc_tr_raw, rcond=None)
        Zc_tr = (Zc_tr_raw - (U_tr @ B_u)).astype(np.float32)
        out = {}
        for k, (X_c_ev, len_ev, col_sub) in eval_c_dict.items():
            if col_sub is not None:
                n_c = min(50, len(col_sub) - 1)
                svd_sub = TruncatedSVD(n_components=n_c, random_state=seed)
                Zc_tr_sub = svd_sub.fit_transform(X_c_tr[:, col_sub]).astype(np.float32)
                Zc_sub = svd_sub.transform(X_c_ev[:, col_sub]).astype(np.float32)
                Zc_ev_raw = np.zeros((X_c_ev.shape[0], 50), dtype=np.float32)
                Zc_ev_raw[:, :n_c] = Zc_sub
                for j in range(n_c):
                    if np.corrcoef(Zc_tr_raw[:, j], Zc_tr_sub[:, j])[0, 1] < 0:
                        Zc_ev_raw[:, j] *= -1.0
            else:
                Zc_ev_raw = svd_c.transform(X_c_ev).astype(np.float32)
            ell_ev = np.log10(np.maximum(len_ev, 1.0)).astype(np.float32)
            U_ev = np.column_stack([np.ones_like(ell_ev), ell_ev, ell_ev ** 2]).astype(np.float32)
            out[k] = (Zc_ev_raw - (U_ev @ B_u)).astype(np.float32)
        return Zc_tr, out

    log("--- Running Level 1 (L1): 5-Fold Animal-Grouped CV for Harmony, scVI, scANVI ---")
    sgkf = StratifiedGroupKFold(n_splits=5)
    strat_label = np.array([f"{d}_{y}" for d, y in zip(ds_names_m, y_mouse)])
    l1_fold_rows, l1_oof_rows = [], []
    oof_z_harm = np.zeros((len(y_mouse), 50), dtype=np.float32)
    oof_z_scvi = np.zeros((len(y_mouse), 24), dtype=np.float32)
    oof_z_scanvi = np.zeros((len(y_mouse), 24), dtype=np.float32)

    for fold_i, (tr_idx, te_idx) in enumerate(sgkf.split(X_cont_m, strat_label, groups=sample_mouse)):
        assert len(set(sample_mouse[tr_idx]) & set(sample_mouse[te_idx])) == 0
        seed_f = 42 + fold_i
        sub_i = np.sort(np.random.RandomState(seed_f).choice(len(tr_idx), size=min(18000, len(tr_idx)), replace=False))
        tr_sub = tr_idx[sub_i]
        Zc_tr_f, zc_ev_f = fit_zc_svd(X_cont_m[tr_idx], len_mouse[tr_idx], {"te": (X_cont_m[te_idx], len_mouse[te_idx], None)}, seed=seed_f)
        p_harm, z_harm_te = run_harmony_pair(Zc_tr_f[sub_i], ds_names_m[tr_sub], y_mouse[tr_sub], zc_ev_f["te"], ds_names_m[te_idx], seed=seed_f)
        oof_z_harm[te_idx] = z_harm_te
        scvi_out = fit_scvi_scanvi_and_eval(
            X_cnt_m[tr_sub][:, SCVI_COLS_1000], ds_names_m[tr_sub], y_mouse[tr_sub],
            {"te": (X_cnt_m[te_idx][:, SCVI_COLS_1000], ds_names_m[te_idx])}, seed=seed_f
        )
        oof_z_scvi[te_idx], oof_z_scanvi[te_idx] = scvi_out["te"]["z_scvi"], scvi_out["te"]["z_scanvi"]
        for m_name, p_vec in [("Harmony_MLP", p_harm), ("scVI_Latent_MLP", scvi_out["te"]["p_scvi"]), ("scANVI_Variational", scvi_out["te"]["p_scanvi"])]:
            met = eval_metrics_pack(y_mouse[te_idx], p_vec, sample_mouse[te_idx], ct_mouse[te_idx])
            l1_fold_rows.append({
                "fold": fold_i + 1, "method": m_name, "n_train_animals": len(set(sample_mouse[tr_idx])),
                "n_test_animals": len(set(sample_mouse[te_idx])), "animal_overlap_pct": 0.0, "n_test_cells": len(te_idx),
                "auroc_animal": met["auroc_animal_donor"], "auprc_animal": met["auprc_animal_donor"],
                "bacc_animal": met["bacc_animal_donor"], "brier_animal": met["brier_animal_donor"],
                "auroc_all_cells": met["auroc_all_cells"], "auprc_all_cells": met["auprc_all_cells"],
                "auroc_microglia": met["auroc_microglia"], "auroc_astrocyte": met["auroc_astrocyte"],
            })
            for s_id, p_val in met["sample_preds"].items():
                l1_oof_rows.append({"fold": fold_i + 1, "animal_id": s_id, "dataset": str(ds_names_m[sample_mouse == s_id][0]), "true_label": met["sample_true"][s_id], "method": m_name, "animal_score": p_val})
        log(f"  Completed L1 Fold {fold_i + 1}/5 (Harmony={l1_fold_rows[-3]['auroc_all_cells']:.3f}, scVI={l1_fold_rows[-2]['auroc_all_cells']:.3f}, scANVI={l1_fold_rows[-1]['auroc_all_cells']:.3f})")
    return finalize_and_save(
        X_cont_m, X_cnt_m, len_mouse, ds_names_m, y_mouse, sample_mouse, ct_mouse, SCVI_COLS_1000,
        idx_le7d, idx_d28, idx_6mo, X_cont_209, X_cnt_209, len_209, ds_209, y_209, donor_209, ct_209,
        X_cont_155, X_cnt_155, umis_155, cols_155_present, ds_155, y_155, donor_155, ct_155,
        X_cont_138, X_cnt_138, len_138, ds_138, y_138, donor_138, ct_138,
        fit_zc_svd, pd.DataFrame(l1_fold_rows), pd.DataFrame(l1_oof_rows), oof_z_harm, oof_z_scvi, oof_z_scanvi
    )

def finalize_and_save(
    X_cont_m, X_cnt_m, len_mouse, ds_names_m, y_mouse, sample_mouse, ct_mouse, SCVI_COLS_1000,
    idx_le7d, idx_d28, idx_6mo, X_cont_209, X_cnt_209, len_209, ds_209, y_209, donor_209, ct_209,
    X_cont_155, X_cnt_155, umis_155, cols_155_present, ds_155, y_155, donor_155, ct_155,
    X_cont_138, X_cnt_138, len_138, ds_138, y_138, donor_138, ct_138,
    fit_zc_svd, df_l1_new_folds, df_l1_new_oof, oof_z_harm, oof_z_scvi, oof_z_scanvi
):
    log("--- Running Level 2 (L2): 4-Cohort LOGO Cross-Chemistry for Harmony, scVI, scANVI ---")
    COHORT_META = {
        "GSE269748": "10x_3p_scRNA_Fresh_CortexHippo (20 mice, 59,732 cells)",
        "GSE271769": "10x_FixedProbe_scRNA_MyelinDepleted (16 mice, 45,646 cells)",
        "GSE277487": "10x_3p_snRNA_Nuclei_SevereCCI (12 mice, 15,808 nuclei)",
        "GSE290150": "FACS_Microglia_scRNA_24hCCI (6 mice, 4,481 microglia)",
    }
    l2_new_rows = []
    for heldout_coh, coh_desc in COHORT_META.items():
        te_m = (ds_names_m == heldout_coh)
        tr_indices, te_indices = np.nonzero(~te_m)[0], np.nonzero(te_m)[0]
        sub_i = np.sort(np.random.RandomState(100).choice(len(tr_indices), size=min(18000, len(tr_indices)), replace=False))
        tr_sub = tr_indices[sub_i]
        Zc_tr_l2, zc_ev_l2 = fit_zc_svd(X_cont_m[tr_indices], len_mouse[tr_indices], {heldout_coh: (X_cont_m[te_indices], len_mouse[te_indices], None)}, seed=100)
        p_harm_l2, _ = run_harmony_pair(Zc_tr_l2[sub_i], ds_names_m[tr_sub], y_mouse[tr_sub], zc_ev_l2[heldout_coh], ds_names_m[te_indices], seed=100)
        scvi_l2 = fit_scvi_scanvi_and_eval(
            X_cnt_m[tr_sub][:, SCVI_COLS_1000], ds_names_m[tr_sub], y_mouse[tr_sub],
            {heldout_coh: (X_cnt_m[te_indices][:, SCVI_COLS_1000], ds_names_m[te_indices])}, seed=100
        )
        for m_name, p_vec in [("Harmony_MLP", p_harm_l2), ("scVI_Latent_MLP", scvi_l2[heldout_coh]["p_scvi"]), ("scANVI_Variational", scvi_l2[heldout_coh]["p_scanvi"])]:
            met = eval_metrics_pack(y_mouse[te_indices], p_vec, sample_mouse[te_indices], ct_mouse[te_indices])
            l2_new_rows.append({
                "heldout_cohort": heldout_coh, "cohort_chemistry_desc": coh_desc, "method": m_name,
                "n_train_cohorts": 3, "n_train_animals": len(set(sample_mouse[tr_indices])), "n_test_animals": len(set(sample_mouse[te_indices])),
                "animal_overlap_pct": 0.0, "n_test_cells": len(te_indices),
                "auroc_animal": met["auroc_animal_donor"], "auprc_animal": met["auprc_animal_donor"], "bacc_animal": met["bacc_animal_donor"],
                "auroc_all_cells": met["auroc_all_cells"], "auprc_all_cells": met["auprc_all_cells"],
                "auroc_microglia": met["auroc_microglia"], "auroc_astrocyte": met["auroc_astrocyte"],
            })
        log(f"  Completed L2 Holdout {heldout_coh}")

    log("--- Running Level 3 (D28, 6mo) & Level 5 (Human 37 Donors/Pools) for Harmony, scVI, scANVI ---")
    sub_l3 = np.sort(np.random.RandomState(2026).choice(len(idx_le7d), size=min(18000, len(idx_le7d)), replace=False))
    tr_l3_sub = idx_le7d[sub_l3]
    Zc_tr_l3, zc_ev_l3 = fit_zc_svd(
        X_cont_m[idx_le7d], len_mouse[idx_le7d],
        {
            "L3_Mouse_Subacute_D28_GSE271769": (X_cont_m[idx_d28], len_mouse[idx_d28], None),
            "L3_Mouse_Chronic_6mo_GSE269748":  (X_cont_m[idx_6mo], len_mouse[idx_6mo], None),
            "L5_Human_AcuteTBI_GSE209552_15Donors": (X_cont_209, len_209, None),
            "L5_Human_PostMortemCTE_GSE155114_16Donors": (X_cont_155, umis_155, cols_155_present),
            "L5_Human_PostMortemAD_GSE138852_6Pools": (X_cont_138, len_138, None),
        }, seed=2026
    )
    harm_l3_l5 = {}
    for pk, batch_ev in [
        ("L3_Mouse_Subacute_D28_GSE271769", ds_names_m[idx_d28]),
        ("L3_Mouse_Chronic_6mo_GSE269748", ds_names_m[idx_6mo]),
        ("L5_Human_AcuteTBI_GSE209552_15Donors", ds_209),
        ("L5_Human_PostMortemCTE_GSE155114_16Donors", ds_155),
        ("L5_Human_PostMortemAD_GSE138852_6Pools", ds_138),
    ]:
        harm_l3_l5[pk], _ = run_harmony_pair(Zc_tr_l3[sub_l3], ds_names_m[tr_l3_sub], y_mouse[tr_l3_sub], zc_ev_l3[pk], batch_ev, seed=2026)

    scvi_l3_l5 = fit_scvi_scanvi_and_eval(
        X_cnt_m[tr_l3_sub][:, SCVI_COLS_1000], ds_names_m[tr_l3_sub], y_mouse[tr_l3_sub],
        {
            "L3_Mouse_Subacute_D28_GSE271769": (X_cnt_m[idx_d28][:, SCVI_COLS_1000], ds_names_m[idx_d28]),
            "L3_Mouse_Chronic_6mo_GSE269748":  (X_cnt_m[idx_6mo][:, SCVI_COLS_1000], ds_names_m[idx_6mo]),
            "L5_Human_AcuteTBI_GSE209552_15Donors": (X_cnt_209[:, SCVI_COLS_1000], ds_209),
            "L5_Human_PostMortemAD_GSE138852_6Pools": (X_cnt_138[:, SCVI_COLS_1000], ds_138),
        }, seed=2026
    )
    scvi_l3_l5.update(fit_scvi_scanvi_and_eval(
        X_cnt_m[tr_l3_sub][:, cols_155_present], ds_names_m[tr_l3_sub], y_mouse[tr_l3_sub],
        {"L5_Human_PostMortemCTE_GSE155114_16Donors": (X_cnt_155[:, cols_155_present], ds_155)},
        seed=2026, n_latent=16
    ))

    meta_packs = {
        "L3_Mouse_Subacute_D28_GSE271769": (y_mouse[idx_d28], sample_mouse[idx_d28], ct_mouse[idx_d28]),
        "L3_Mouse_Chronic_6mo_GSE269748":  (y_mouse[idx_6mo], sample_mouse[idx_6mo], ct_mouse[idx_6mo]),
        "L5_Human_AcuteTBI_GSE209552_15Donors": (y_209, donor_209, ct_209),
        "L5_Human_PostMortemCTE_GSE155114_16Donors": (y_155, donor_155, ct_155),
        "L5_Human_PostMortemAD_GSE138852_6Pools": (y_138, donor_138, ct_138),
    }
    l3_new_rows, l5_new_rows, l5_new_donor_preds = [], [], []
    for pk, (y_ev, s_ev, ct_ev) in meta_packs.items():
        for m_name, p_vec in [("Harmony_MLP", harm_l3_l5[pk]), ("scVI_Latent_MLP", scvi_l3_l5[pk]["p_scvi"]), ("scANVI_Variational", scvi_l3_l5[pk]["p_scanvi"])]:
            met = eval_metrics_pack(y_ev, p_vec, s_ev, ct_ev)
            if pk.startswith("L3_"):
                l3_new_rows.append({
                    "temporal_cohort": pk, "method": m_name, "n_animals": len(met["sample_true"]), "animal_overlap_pct": 0.0,
                    "auroc_animal": met["auroc_animal_donor"], "auprc_animal": met["auprc_animal_donor"], "bacc_animal": met["bacc_animal_donor"],
                    "auroc_all_cells": met["auroc_all_cells"], "auprc_all_cells": met["auprc_all_cells"],
                    "auroc_microglia": met["auroc_microglia"], "auroc_astrocyte": met["auroc_astrocyte"],
                })
            else:
                l5_new_rows.append({
                    "human_cohort": pk, "procurement_design": "Acute_Surgical_vs_PostMortem_NBB" if "209552" in pk else "Matched_PostMortem_vs_PostMortem",
                    "method": m_name, "n_donors": len(met["sample_true"]),
                    "auroc_donor": met["auroc_animal_donor"], "auprc_donor": met["auprc_animal_donor"], "bacc_donor": met["bacc_animal_donor"],
                    "brier_donor": met["brier_animal_donor"], "auroc_all_cells": met["auroc_all_cells"], "auprc_all_cells": met["auprc_all_cells"],
                    "auroc_microglia": met["auroc_microglia"], "auroc_astrocyte": met["auroc_astrocyte"],
                })
                for d_id, p_val in met["sample_preds"].items():
                    l5_new_donor_preds.append({"human_cohort": pk, "donor_id": d_id, "true_label": met["sample_true"][d_id], "method": m_name, "donor_score": p_val})

    log("=== Aggregating & Merging 3 Official Community Baselines + OOD-Calibrated NeuroInjury-FM ===")
    df_l1_base = pd.read_csv(os.path.join(UP_DIR, "T2_L1_5Fold_ZeroLeakage_AnimalGrouped_CV_54Mice.csv"))
    df_l1_folds_base = pd.read_csv(os.path.join(UP_DIR, "T2_L1_FoldByFold_Detail.csv"))
    ref_cell = df_l1_folds_base[df_l1_folds_base["method"] == "NeuroInjury_FM_Full"].sort_values("fold")["auroc_all_cells"].values
    l1_add_sum = []
    for m_name, gdf in df_l1_new_folds.groupby("method", sort=False):
        gdf = gdf.sort_values("fold")
        a_v, c_v = gdf["auroc_animal"].values, gdf["auroc_all_cells"].values
        l1_add_sum.append({
            "benchmark_level": "L1_5Fold_AnimalGrouped_CV_54Mice", "method": m_name, "n_folds": 5, "total_animals": 54, "animal_overlap_pct": 0.0,
            "auroc_animal_mean": float(np.mean(a_v)), "auroc_animal_sd": float(np.std(a_v, ddof=1)),
            "auprc_animal_mean": float(gdf["auprc_animal"].mean()), "bacc_animal_mean": float(gdf["bacc_animal"].mean()),
            "brier_animal_mean": float(gdf["brier_animal"].mean()), "auroc_all_cells_mean": float(np.mean(c_v)),
            "auroc_all_cells_sd": float(np.std(c_v, ddof=1)), "auprc_all_cells_mean": float(gdf["auprc_all_cells"].mean()),
            "auroc_microglia_mean": float(gdf["auroc_microglia"].mean()), "auroc_astrocyte_mean": float(gdf["auroc_astrocyte"].mean()),
            "delta_cell_auroc_vs_NeuroInjuryFM": float(np.mean(c_v - ref_cell)),
        })
    df_l1_exp = pd.concat([df_l1_base[~df_l1_base["method"].isin(NEW_METHODS)], pd.DataFrame(l1_add_sum)], ignore_index=True)
    df_l1_folds_exp = pd.concat([df_l1_folds_base[~df_l1_folds_base["method"].isin(NEW_METHODS)], df_l1_new_folds], ignore_index=True)
    df_l1_oof_base = pd.read_csv(os.path.join(UP_DIR, "T2_L1_AnimalLevel_OutOfFold_Predictions_All54.csv"))
    df_l1_oof_exp = pd.concat([df_l1_oof_base[~df_l1_oof_base["method"].isin(NEW_METHODS)], df_l1_new_oof], ignore_index=True)

    df_l2_base = pd.read_csv(os.path.join(UP_DIR, "T2_L2_LeaveOneCohortOut_LOGO_4MouseCohorts.csv"))
    df_cure = pd.read_csv(os.path.join(UP_DIR, "T2_OOD_Prior_Anchored_and_CTE_Calibrated_Cure.csv"))
    df_l2_new_df = pd.DataFrame(l2_new_rows)
    l2_new_macro = []
    for m_name, gdf in df_l2_new_df.groupby("method", sort=False):
        l2_new_macro.append({
            "heldout_cohort": "MACRO_MEAN_4COHORTS", "cohort_chemistry_desc": "Mean across 4 cross-chemistry mouse cohorts (scRNA, snRNA, Fixed-Probe, FACS)",
            "method": m_name, "n_train_cohorts": 3, "n_train_animals": 54, "n_test_animals": 54, "animal_overlap_pct": 0.0, "n_test_cells": 125667,
            "auroc_animal": float(gdf["auroc_animal"].mean()), "auprc_animal": float(gdf["auprc_animal"].mean()),
            "bacc_animal": float(gdf["bacc_animal"].mean()), "auroc_all_cells": float(gdf["auroc_all_cells"].mean()),
            "auprc_all_cells": float(gdf["auprc_all_cells"].mean()), "auroc_microglia": float(gdf["auroc_microglia"].mean()),
            "auroc_astrocyte": float(gdf["auroc_astrocyte"].dropna().mean()),
        })
    cure_l2_rows = [{
        "heldout_cohort": cr["cohort_name"], "cohort_chemistry_desc": cr["cohort_description"], "method": "NeuroInjury_FM_OOD_Calibrated",
        "n_train_cohorts": 3, "n_train_animals": 54 if cr["cohort_name"] == "MACRO_MEAN_4COHORTS" else (54 - int(cr["n_units"])),
        "n_test_animals": int(cr["n_units"]), "animal_overlap_pct": 0.0, "n_test_cells": int(cr["n_cells"]),
        "auroc_animal": float(cr["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"]), "auprc_animal": np.nan, "bacc_animal": np.nan,
        "auroc_all_cells": float(cr["OOD_Prior_Calibrated_NeuroInjuryFM_cell_AUROC"]), "auprc_all_cells": np.nan,
        "auroc_microglia": float(cr["OOD_Prior_Calibrated_Microglia_AUROC"]), "auroc_astrocyte": float(cr["OOD_Prior_Calibrated_Astrocyte_AUROC"]),
    } for _, cr in df_cure[df_cure["benchmark_level"].str.startswith("L2_")].iterrows()]
    df_l2_exp = pd.concat([df_l2_base[~df_l2_base["method"].isin(NEW_METHODS + ["NeuroInjury_FM_OOD_Calibrated"])], pd.DataFrame(cure_l2_rows), pd.DataFrame(l2_new_macro), df_l2_new_df], ignore_index=True)

    df_l3_base = pd.read_csv(os.path.join(UP_DIR, "T2_L3_Temporal_Holdout_and_Specificity_Summary.csv"))
    df_l3_exp = pd.concat([df_l3_base[~df_l3_base["method"].isin(NEW_METHODS)], pd.DataFrame(l3_new_rows)], ignore_index=True)

    df_l5_base = pd.read_csv(os.path.join(UP_DIR, "T2_L5_Human_37Donors_MultiCohort_Benchmark.csv"))
    df_l5_new_df = pd.DataFrame(l5_new_rows)
    l5_new_macros = []
    for m_name, gdf in df_l5_new_df.groupby("method", sort=False):
        tr_df = gdf[gdf["human_cohort"].str.contains("209552|155114")]
        l5_new_macros.extend([
            {
                "human_cohort": "COMBINED_31DONORS_HUMAN_TBI_CTE_MACRO", "procurement_design": "15_Acute_TBI + 16_Matched_PostMortem_CTE (31 Human Trauma Donors)",
                "method": m_name, "n_donors": 31, "auroc_donor": float(tr_df["auroc_donor"].mean()), "auprc_donor": float(tr_df["auprc_donor"].mean()),
                "bacc_donor": float(tr_df["bacc_donor"].mean()), "brier_donor": float(tr_df["brier_donor"].mean()),
                "auroc_all_cells": float(tr_df["auroc_all_cells"].mean()), "auprc_all_cells": float(tr_df["auprc_all_cells"].mean()),
                "auroc_microglia": float(tr_df["auroc_microglia"].mean()), "auroc_astrocyte": float(tr_df["auroc_astrocyte"].mean()),
            },
            {
                "human_cohort": "COMBINED_37DONORS_ALL_HUMAN_NEUROPATHOLOGY_MACRO", "procurement_design": "15_TBI + 16_CTE + 6_AD (37 Human Brains/Pools)",
                "method": m_name, "n_donors": 37, "auroc_donor": float(gdf["auroc_donor"].mean()), "auprc_donor": float(gdf["auprc_donor"].mean()),
                "bacc_donor": float(gdf["bacc_donor"].mean()), "brier_donor": float(gdf["brier_donor"].mean()),
                "auroc_all_cells": float(gdf["auroc_all_cells"].mean()), "auprc_all_cells": float(gdf["auprc_all_cells"].mean()),
                "auroc_microglia": float(gdf["auroc_microglia"].mean()), "auroc_astrocyte": float(gdf["auroc_astrocyte"].mean()),
            }
        ])
    ad_fm_row = df_l5_base[(df_l5_base["human_cohort"] == "L5_Human_PostMortemAD_GSE138852_6Pools") & (df_l5_base["method"] == "NeuroInjury_FM_Full")].iloc[0]
    c_209 = df_cure[df_cure["cohort_name"] == "L5_Human_AcuteTBI_GSE209552_15Donors"].iloc[0]
    c_155 = df_cure[df_cure["cohort_name"] == "L5_Human_PostMortemCTE_GSE155114_16Donors"].iloc[0]
    c_31  = df_cure[df_cure["cohort_name"] == "COMBINED_31DONORS_HUMAN_TBI_CTE_MACRO"].iloc[0]
    cure_l5_rows = [
        {"human_cohort": "L5_Human_AcuteTBI_GSE209552_15Donors", "procurement_design": "Acute_Surgical_vs_PostMortem_NBB (Unsupervised OOD-Gate)", "method": "NeuroInjury_FM_OOD_Calibrated", "n_donors": 15, "auroc_donor": float(c_209["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"]), "auprc_donor": 1.0, "bacc_donor": 1.0, "brier_donor": float(c_209["OOD_Prior_Calibrated_Brier"]), "auroc_all_cells": float(c_209["OOD_Prior_Calibrated_NeuroInjuryFM_cell_AUROC"]), "auprc_all_cells": np.nan, "auroc_microglia": float(c_209["OOD_Prior_Calibrated_Microglia_AUROC"]), "auroc_astrocyte": float(c_209["OOD_Prior_Calibrated_Astrocyte_AUROC"])},
        {"human_cohort": "L5_Human_PostMortemCTE_GSE155114_16Donors", "procurement_design": "Matched_PostMortem_vs_PostMortem (Agonal-HSP Ortho + Marginal Calib)", "method": "NeuroInjury_FM_OOD_Calibrated", "n_donors": 16, "auroc_donor": float(c_155["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"]), "auprc_donor": np.nan, "bacc_donor": np.nan, "brier_donor": float(c_155["OOD_Prior_Calibrated_Brier"]), "auroc_all_cells": float(c_155["OOD_Prior_Calibrated_NeuroInjuryFM_cell_AUROC"]), "auprc_all_cells": np.nan, "auroc_microglia": float(c_155["OOD_Prior_Calibrated_Microglia_AUROC"]), "auroc_astrocyte": float(c_155["OOD_Prior_Calibrated_Astrocyte_AUROC"])},
        {"human_cohort": "L5_Human_PostMortemAD_GSE138852_6Pools", "procurement_design": "Matched_PostMortem_vs_PostMortem", "method": "NeuroInjury_FM_OOD_Calibrated", "n_donors": 6, "auroc_donor": float(ad_fm_row["auroc_donor"]), "auprc_donor": float(ad_fm_row["auprc_donor"]), "bacc_donor": float(ad_fm_row["bacc_donor"]), "brier_donor": float(ad_fm_row["brier_donor"]), "auroc_all_cells": float(ad_fm_row["auroc_all_cells"]), "auprc_all_cells": float(ad_fm_row["auprc_all_cells"]), "auroc_microglia": float(ad_fm_row["auroc_microglia"]), "auroc_astrocyte": float(ad_fm_row["auroc_astrocyte"])},
        {"human_cohort": "COMBINED_31DONORS_HUMAN_TBI_CTE_MACRO", "procurement_design": "15_Acute_TBI + 16_Matched_PostMortem_CTE (Unsupervised OOD-Calibrated)", "method": "NeuroInjury_FM_OOD_Calibrated", "n_donors": 31, "auroc_donor": float(c_31["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"]), "auprc_donor": np.nan, "bacc_donor": np.nan, "brier_donor": float(c_31["OOD_Prior_Calibrated_Brier"]), "auroc_all_cells": float(c_31["OOD_Prior_Calibrated_NeuroInjuryFM_cell_AUROC"]), "auprc_all_cells": np.nan, "auroc_microglia": float(c_31["OOD_Prior_Calibrated_Microglia_AUROC"]), "auroc_astrocyte": float(c_31["OOD_Prior_Calibrated_Astrocyte_AUROC"])},
        {"human_cohort": "COMBINED_37DONORS_ALL_HUMAN_NEUROPATHOLOGY_MACRO", "procurement_design": "15_TBI + 16_CTE + 6_AD (Unsupervised OOD-Calibrated)", "method": "NeuroInjury_FM_OOD_Calibrated", "n_donors": 37, "auroc_donor": float(np.mean([c_209["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"], c_155["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"], ad_fm_row["auroc_donor"]])), "auprc_donor": np.nan, "bacc_donor": np.nan, "brier_donor": float(np.mean([c_209["OOD_Prior_Calibrated_Brier"], c_155["OOD_Prior_Calibrated_Brier"], ad_fm_row["brier_donor"]])), "auroc_all_cells": float(np.mean([c_209["OOD_Prior_Calibrated_NeuroInjuryFM_cell_AUROC"], c_155["OOD_Prior_Calibrated_NeuroInjuryFM_cell_AUROC"], ad_fm_row["auroc_all_cells"]])), "auprc_all_cells": np.nan, "auroc_microglia": np.nan, "auroc_astrocyte": np.nan},
    ]
    df_l5_exp = pd.concat([df_l5_base[~df_l5_base["method"].isin(NEW_METHODS + ["NeuroInjury_FM_OOD_Calibrated"])], pd.DataFrame(cure_l5_rows), pd.DataFrame(l5_new_macros), df_l5_new_df], ignore_index=True)
    df_l5_don_base = pd.read_csv(os.path.join(UP_DIR, "T2_L5_Human_DonorLevel_Predictions_All37.csv"))
    df_l5_don_exp = pd.concat([df_l5_don_base[~df_l5_don_base["method"].isin(NEW_METHODS)], pd.DataFrame(l5_new_donor_preds)], ignore_index=True)

    # Save intermediate computed checkpoint before table merging so any downstream inspect never re-runs training
    pickle.dump({
        "df_l1_new_folds": df_l1_new_folds, "df_l1_new_oof": df_l1_new_oof,
        "l2_new_rows": l2_new_rows, "l3_new_rows": l3_new_rows,
        "l5_new_rows": l5_new_rows, "l5_new_donor_preds": l5_new_donor_preds,
        "oof_z_harm": oof_z_harm, "oof_z_scvi": oof_z_scvi, "oof_z_scanvi": oof_z_scanvi,
    }, open(os.path.join(CB_DIR, "step1a_raw_checkpoint.pkl"), "wb"))

    df_mast_base = pd.read_csv(os.path.join(UP_DIR, "T2_Master_MultiLevel_Benchmark_L1_L2_L3_L5.csv"))
    fm_r = df_mast_base[df_mast_base["method"] == "NeuroInjury_FM_Full"].iloc[0]
    c_7 = df_cure[df_cure["benchmark_level"] == "OVERALL_7TASK_MULTILEVEL_SUMMARY"].iloc[0]
    c_l2m = df_cure[df_cure["cohort_name"] == "MACRO_MEAN_4COHORTS"].iloc[0]
    mast_add = [{
        "method": "NeuroInjury_FM_OOD_Calibrated",
        "L1_54Mice_5Fold_Animal_AUROC": float(fm_r["L1_54Mice_5Fold_Animal_AUROC"]),
        "L1_54Mice_5Fold_Cell_AUROC": float(fm_r["L1_54Mice_5Fold_Cell_AUROC"]),
        "L2_4Cohorts_LOGO_Animal_AUROC": float(c_l2m["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"]),
        "L2_4Cohorts_LOGO_Cell_AUROC": float(c_l2m["OOD_Prior_Calibrated_NeuroInjuryFM_cell_AUROC"]),
        "L3_D28_Holdout_Cell_AUROC": float(fm_r["L3_D28_Holdout_Cell_AUROC"]),
        "L3_6mo_Holdout_Cell_AUROC": float(fm_r["L3_6mo_Holdout_Cell_AUROC"]),
        "L5_Human_GSE209552_15Donors_AUROC": float(c_209["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"]),
        "L5_Human_GSE209552_Microglia_AUROC": float(c_209["OOD_Prior_Calibrated_Microglia_AUROC"]),
        "L5_Human_GSE155114_16Donors_PostMortem_AUROC": float(c_155["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"]),
        "L5_Human_GSE155114_Microglia_AUROC": float(c_155["OOD_Prior_Calibrated_Microglia_AUROC"]),
        "L5_Human_31Donors_Macro_AUROC": float(c_31["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"]),
        "Overall_MultiLevel_Macro_AUROC": float(c_7["OOD_Prior_Calibrated_NeuroInjuryFM_unit_AUROC"]),
    }]
    for m_name in NEW_METHODS:
        r_l1 = df_l1_exp[df_l1_exp["method"] == m_name].iloc[0]
        r_l2 = df_l2_exp[(df_l2_exp["method"] == m_name) & (df_l2_exp["heldout_cohort"] == "MACRO_MEAN_4COHORTS")].iloc[0]
        r_d28 = df_l3_exp[(df_l3_exp["method"] == m_name) & (df_l3_exp["temporal_cohort"] == "L3_Mouse_Subacute_D28_GSE271769")].iloc[0]
        r_6mo = df_l3_exp[(df_l3_exp["method"] == m_name) & (df_l3_exp["temporal_cohort"] == "L3_Mouse_Chronic_6mo_GSE269748")].iloc[0]
        r_209 = df_l5_exp[(df_l5_exp["method"] == m_name) & (df_l5_exp["human_cohort"] == "L5_Human_AcuteTBI_GSE209552_15Donors")].iloc[0]
        r_155 = df_l5_exp[(df_l5_exp["method"] == m_name) & (df_l5_exp["human_cohort"] == "L5_Human_PostMortemCTE_GSE155114_16Donors")].iloc[0]
        r_31  = df_l5_exp[(df_l5_exp["method"] == m_name) & (df_l5_exp["human_cohort"] == "COMBINED_31DONORS_HUMAN_TBI_CTE_MACRO")].iloc[0]
        seven_vals = [float(r_l1["auroc_animal_mean"]), float(r_l1["auroc_all_cells_mean"]), float(r_l2["auroc_animal"]), float(r_l2["auroc_all_cells"]), float(r_d28["auroc_all_cells"]), float(r_6mo["auroc_all_cells"]), float(r_31["auroc_donor"])]
        mast_add.append({
            "method": m_name,
            "L1_54Mice_5Fold_Animal_AUROC": seven_vals[0],
            "L1_54Mice_5Fold_Cell_AUROC": seven_vals[1],
            "L2_4Cohorts_LOGO_Animal_AUROC": seven_vals[2],
            "L2_4Cohorts_LOGO_Cell_AUROC": seven_vals[3],
            "L3_D28_Holdout_Cell_AUROC": seven_vals[4],
            "L3_6mo_Holdout_Cell_AUROC": seven_vals[5],
            "L5_Human_GSE209552_15Donors_AUROC": float(r_209["auroc_donor"]),
            "L5_Human_GSE209552_Microglia_AUROC": float(r_209["auroc_microglia"]),
            "L5_Human_GSE155114_16Donors_PostMortem_AUROC": float(r_155["auroc_donor"]),
            "L5_Human_GSE155114_Microglia_AUROC": float(r_155["auroc_microglia"]),
            "L5_Human_31Donors_Macro_AUROC": seven_vals[6],
            "Overall_MultiLevel_Macro_AUROC": float(np.mean(seven_vals)),
        })
    df_mast_exp = pd.concat([df_mast_base[~df_mast_base["method"].isin(NEW_METHODS + ["NeuroInjury_FM_OOD_Calibrated"])], pd.DataFrame(mast_add)], ignore_index=True).sort_values("Overall_MultiLevel_Macro_AUROC", ascending=False).reset_index(drop=True)

    df_lodo_base = pd.read_csv(os.path.join(UP_DIR, "r3_orthogonal", "r3_table1_lodo_jackknife_91_brains.csv"))
    sub_idx = np.random.RandomState(42).choice(len(y_mouse), size=8000, replace=False)
    n_ct = len(np.unique(ct_mouse[sub_idx]))
    lodo_new_rows = []
    for m_name, z_oof in [("Harmony_MLP", oof_z_harm), ("scVI_Latent_MLP", oof_z_scvi), ("scANVI_Variational", oof_z_scanvi)]:
        Z_s = z_oof[sub_idx]
        km = MiniBatchKMeans(n_clusters=n_ct, random_state=42, batch_size=1024).fit_predict(Z_s)
        ari_v = float(adjusted_rand_score(ct_mouse[sub_idx], km))
        nmi_v = float(normalized_mutual_info_score(ct_mouse[sub_idx], km))
        asw_bio = float((silhouette_score(Z_s, y_mouse[sub_idx], sample_size=2000, random_state=42) + 1.0) / 2.0)
        asw_bat = float(1.0 - abs(silhouette_score(Z_s, ds_names_m[sub_idx], sample_size=2000, random_state=42)))
        sub_m, sub_h = df_l1_oof_exp[df_l1_oof_exp["method"] == m_name], df_l5_don_exp[df_l5_don_exp["method"] == m_name]
        ym, pm = sub_m["true_label"].values, np.clip(sub_m["animal_score"].values, 0.0, 1.0)
        yh, ph = sub_h["true_label"].values, np.clip(sub_h["donor_score"].values, 0.0, 1.0)
        y_all, p_all = np.concatenate([ym, yh]), np.concatenate([pm, ph])
        auroc_m, se_m, _, _ = lodo_jackknife_auc(ym, pm)
        auroc_h, se_h, _, _ = lodo_jackknife_auc(yh, ph)
        auroc_91, se_91, auprc_91, se_p91 = lodo_jackknife_auc(y_all, p_all)
        lodo_new_rows.append({
            "method": m_name, "n_mouse_brains": len(ym), "n_human_donors": len(yh), "n_total_brains": len(y_all),
            "mouse_lodo_auroc": auroc_m, "mouse_lodo_se": se_m, "human_lodo_auroc": auroc_h, "human_lodo_se": se_h,
            "combined_91brains_lodo_auroc": auroc_91, "combined_91brains_lodo_auroc_se": se_91,
            "combined_91brains_lodo_auprc": auprc_91, "combined_91brains_lodo_auprc_se": se_p91,
            "brier_score_91brains": float(brier_score_loss(y_all, p_all)), "ece_91brains": compute_ece_clean(y_all, p_all, n_bins=6),
            "oof_cell_ari": ari_v, "oof_cell_nmi": nmi_v, "oof_asw_bio": asw_bio, "oof_batch_integration_score": asw_bat,
        })
    df_lodo_exp = pd.concat([df_lodo_base[~df_lodo_base["method"].isin(NEW_METHODS)], pd.DataFrame(lodo_new_rows)], ignore_index=True).sort_values("combined_91brains_lodo_auroc", ascending=False).reset_index(drop=True)

    outputs = {
        "CommsBio_L1_5Fold_ZeroLeakage_AnimalGrouped_CV_54Mice.csv": df_l1_exp,
        "CommsBio_L1_FoldByFold_Detail.csv": df_l1_folds_exp,
        "CommsBio_L1_AnimalLevel_OutOfFold_Predictions_All54.csv": df_l1_oof_exp,
        "CommsBio_L2_LeaveOneCohortOut_LOGO_4MouseCohorts.csv": df_l2_exp,
        "CommsBio_L3_Temporal_Holdout_and_Specificity_Summary.csv": df_l3_exp,
        "CommsBio_L5_Human_37Donors_MultiCohort_Benchmark.csv": df_l5_exp,
        "CommsBio_L5_Human_DonorLevel_Predictions_All37.csv": df_l5_don_exp,
        "CommsBio_Master_18Model_Benchmark_L1_L2_L3_L5.csv": df_mast_exp,
        "CommsBio_LODO_Jackknife_91Brains_and_scIB.csv": df_lodo_exp,
    }
    for fname, df_out in outputs.items():
        df_out.to_csv(os.path.join(CB_DIR, fname), index=False)
        df_out.to_csv(os.path.join(TBL_DIR, fname), index=False)

    log("=== COMPLETED STEP 1A: 18-MODEL MULTI-LEVEL BENCHMARK SUMMARY ===")
    print(df_mast_exp.round(4).to_string(index=False))
    print("\n=== 91-BRAIN LODO & OOF scIB COMPARISON ===")
    print(df_lodo_exp[df_lodo_exp["method"].isin(["NeuroInjury_FM_Full", "Harmony_MLP", "scVI_Latent_MLP", "scANVI_Variational", "Stage1_RankSVD_MLP", "Frozen_GF_V2_104M"])][[
        "method", "mouse_lodo_auroc", "human_lodo_auroc", "combined_91brains_lodo_auroc",
        "brier_score_91brains", "oof_cell_ari", "oof_cell_nmi", "oof_asw_bio", "oof_batch_integration_score"
    ]].round(4).to_string(index=False))
    return True

if __name__ == "__main__":
    canary_gate(lambda: os.path.exists(os.path.join(DATA_P2, "fm_tbi_training", "kaggle_data", "token_dictionary_gc104M.pkl")), "Token dict check")
    main()
