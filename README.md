# NeuroInjury-FM: Count-Calibrated Foundation Modeling Maps Glial Niche Remodeling Across Mouse and Human Brain Trauma

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

Open-source Python package (`neuroinjury_fm`), multi-task Stage-1 Transformer fine-tuning scripts, zero-leakage multi-level out-of-distribution (OOD) benchmark pipelines, glial-purity-deconfounded 10x Visium spatial communication tools, and reproducible figure generation code accompanying:

> **Count-calibrated foundation modeling maps glial niche remodeling across mouse and human brain trauma**  
> Jiangtao Sheng\*, Xueer Liu, Runmin Lin, Xiaoxuan Chen, Kangsheng Li\*, Weiqiang Chen\*  
> *Department of Microbiology and Immunology, Shantou University Medical College & Department of Neurosurgery, First Affiliated Hospital of Shantou University Medical College*

---

## Key Capabilities & Scientific Summary

Pretrained single-cell foundation models (scFMs) represent transcriptomes as rank-ordered token sequences without conditioning on nuclear capture depth or disentangling procurement stress, causing calibration loss across sequencing chemistries, post-mortem human white matter, and low-abundance signaling receptors. **NeuroInjury-FM** resolves these barriers through a decoupled two-stage architecture evaluated across **803,537 single cells, single nuclei, and spatial transcriptomic spots** (`797,506` benchmark-evaluated profiles) from **115 independent mouse and human brains/donor pools** plus **3 pooled astrocytic CRISPR libraries (`GSE333879`)**:

1. **Stage-1 Specialist Transformer Backbone (`104.3M` parameters)**: Fine-tunes layers `2–11` of `Geneformer-V2-104M` across **536,619 mouse singlet profiles** mapped via `16,320` 1:1 mouse–human Ensembl orthologs (`97.67%` 14-lineage and `98.58%` injury accuracy on held-out internal test singlets).
2. **Stage-2 Modular Calibration & Dual-Axis Head (`neuroinjury_fm`, `<0.013%` trainable parameters)**:
   - **Count-Residual Low-Rank Adapter**: Conditions representations on quadratic $\log_{10}\text{UMI}$ count residuals fitted strictly within each training split;
   - **Class-Conditional Covariance Orthogonality ($\lambda_{\text{ortho}} = 0.25$)**: Penalizes within-class cross-covariance against immediate-early, NF-$\kappa$B, and agonal chaperone stress signatures;
   - **Dual-Axis Glial Program Head**: Separates maladaptive **Axis 1 (Neurotoxic Pro-Inflammatory Response)** from adaptive **Axis 2 (Phagocytic Clearance Remodeling)**;
   - **Non-Circular Latent-Gated Sub-Bag AMIL & Unsupervised OOD Prior-Anchored Gate**: Pools cell representations into calibrated animal/donor diagnostic probabilities with `0.0%` test-label leakage.
3. **Zero-Leakage Benchmarks Against 17 Baselines (Including `Harmony`, `scVI`, and `scANVI`)**:
   - **54-Mouse Animal-Grouped 5-Fold Cross-Validation**: `0.9758` animal / `0.9290` single-cell AUROC (`Brier = 0.0667`), outperforming `Harmony + MLP` (`0.9552` / `0.8168`), `scVI + MLP` (`0.7492` / `0.7744`), `scANVI` (`0.7199` / `0.7938`), and `Frozen GF-V2-104M` (`0.6299` / `0.6131`).
   - **4-Cohort Cross-Chemistry Leave-One-Cohort-Out (LOGO)**: `0.8854` animal / `0.7232` single-cell AUROC with unsupervised OOD prior-anchored gating (`0.7742` / `0.6008` uncalibrated).
   - **Zero-Shot Temporal Extrapolation (`<= 7d` Acute Training)**: `0.9214` single-cell AUROC on unseen subacute Day 28 (`GSE271769`, 6 mice) and `0.8465` on unseen chronic 6-month (`GSE269748`, 8 mice) brains (`1.0000` animal AUROC on both).
   - **Zero-Shot Mouse-to-Human Transfer (`37` Clinical Donors/Pools)**: `1.0000` donor AUROC on acute surgical TBI (`GSE209552`, 15 unique donors), recovery of matched post-mortem CTE (`GSE155114`, 16 donors) from `0.2188` in count-uncalibrated rank models to `0.7188` (`0.7656` with agonal chaperone orthogonality and marginal calibration; `Brier = 0.1890`), and `1.0000` pool AUROC in AD (`GSE138852`, 6 pools).
4. **Dual-Axis CRISPR Validation & Spatial Visium Niche Mapping**:
   - In binomial UMI depth-matched (`2,369` median UMI) Day 30 hippocampal CA3 `AAV-PHP.eB-GFAP::SaCas9-sgTgfbr1` snRNA-seq (`GSE333879`, `35,047` nuclei), resolves `+29.11%` astrocytic paracrine ligand and `+25.64%` microglial phagocytic clearance shifts while overcoming the `92.80%` single-nucleus *Tgfbr1* token-dropout floor via continuous activation patching.
   - Across `29` dual-lineage human trauma donors (`GSE209552` + `GSE155114`), identifies **5 BH-FDR-significant conserved paracrine axes** (`THBS4–CD47`, `CSF1–CSF1R`, `TGFB2–TGFBR1/2`, `GAS6–AXL`, `LAMB2–ITGA6/ITGB1`, $q = 0.0119\text{--}0.0142$).
   - Across `24` mouse 10x Visium CytAssist brains (`GSE319409`, `101,984` spots), glial-purity-deconfounded bivariate Moran's $I_{XY}$ with `1,000` autocorrelation-preserving 2D toroidal shifts eliminates pan-parenchymal neuronal false positives (`0.0%` FPR vs. `80.0%` in un-deconfounded Hill mass-action scoring), unmasks perilesional `Bmp6–Acvr1/Bmpr2` ($Z_{\text{tor}} = +3.76, q_{\text{tor}} = 0.00108$), and quantifies a **1.30-fold expansion of global top-10% trauma hotspots** in TBI vs. Sham brains ($P = 0.00048$; top-5% `1.44`-fold, $P = 0.00031$).

---

## Installation & 2-Second Quickstart Verification

```bash
git clone https://github.com/SJT503/tbi-geneformer-foundation-model.git
cd tbi-geneformer-foundation-model
pip install -e .

# Run end-to-end verification of Stage-2 NeuroInjuryFM, OOD gating, and 2D toroidal spatial testing (~2 seconds on CPU):
python examples/quickstart_demo.py
```

---

## Repository Layout

- `neuroinjury_fm/` — Installable Python package:
  - `model.py`: `NeuroInjuryFM` Stage-2 architecture, `class_conditional_ortho_loss`, zero-leakage `fit_neuroinjury_fm_stage2` / `predict_neuroinjury_fm_stage2`, and unsupervised `ood_prior_anchored_gate`
  - `spatial.py`: `ols_compositional_residualize`, hexagonal `bivariate_spatial_morans_i`, and `toroidal_shift_permutation_test`
- `examples/quickstart_demo.py` — Self-contained CPU verification script (`< 2s` runtime)
- `scripts/01_training_and_tokenization/` — Stage-1 `Geneformer-V2-104M` multi-task fine-tuning and 1:1 Ensembl ortholog rank-value tokenization
- `scripts/02_ood_exams_and_isp/` — Stage-1 zero-shot temporal/cross-species evaluations, Layer 8–11 self-attention extraction, and token-deletion *in silico* perturbation
- `scripts/03_dropout_calibration_R/` — Genome-wide 24,515-gene single-nucleus capture-sparsity calibration (`R >= 4.3`, `Seurat v5`)
- `scripts/05_neuroinjury_fm_stage2_and_commsbio/` — Stage-2 `NeuroInjury-FM` zero-leakage benchmarks, `Harmony`/`scVI`/`scANVI` comparisons, 24-brain Visium spatial specificity analyses, and reproducible Main/Supplementary Figure scripts
- `summary_tables/` — Machine-readable CSV benchmark, attribution, human conservation, and spatial summary tables

---

## Data Availability & License

- **Public Cohorts (NCBI GEO)**: `GSE269748`, `GSE277487`, `GSE271769`, `GSE290150`, `GSE209552`, `GSE155114`, `GSE138852`, `GSE140511`, and `GSE319409`.
- **In-House Day 30 Mouse Astrocytic *Tgfbr1*-cKO Cohort**: Publicly available in NCBI GEO under accession **`GSE333879`** (`https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE333879`).
- **License**: Released under the OSI-approved **MIT License** (`LICENSE`).
