import os
import shutil
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from gate import gate, pass_gate, canary_gate, retry_limit

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
pass_gate(SCRIPT_DIR)
gate(__file__)

ROOT = r"D:\Projects\TBI_NeuroInjury_FM_BIB_2026"
SRC_XLSX = os.path.join(ROOT, "manuscript_paper2_fm_alpha", "Additional_file_1.xlsx")
SRC_LEDGER = os.path.join(ROOT, "manuscript_paper2_fm_alpha", "numbers_ledger.csv")
CB_RES = os.path.join(ROOT, "results", "commsbio_upgrade")
V2_RES = os.path.join(ROOT, "results", "tbi_gf_v2_upgrade")
OUT_DIR = os.path.join(ROOT, "manuscript_commsbio")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_XLSX = os.path.join(OUT_DIR, "Supplementary_Data_1.xlsx")
OUT_LEDGER = os.path.join(OUT_DIR, "numbers_ledger.csv")


def write_df_to_sheet(wb, sheet_name: str, df: pd.DataFrame, title_banner: str):
    if sheet_name in wb.sheetnames:
        idx = wb.sheetnames.index(sheet_name)
        del wb[sheet_name]
        ws = wb.create_sheet(title=sheet_name, index=idx)
    else:
        ws = wb.create_sheet(title=sheet_name)

    header_fill = PatternFill(start_color="0B4F6C", end_color="0B4F6C", fill_type="solid")
    banner_fill = PatternFill(start_color="EAF2F8", end_color="EAF2F8", fill_type="solid")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    banner_font = Font(name="Calibri", size=10, bold=True, color="0B4F6C")
    cell_font = Font(name="Calibri", size=10, bold=False, color="111111")

    ws.cell(row=1, column=1, value=title_banner).font = banner_font
    ws.cell(row=1, column=1).fill = banner_fill
    for c_idx, col_name in enumerate(df.columns, start=1):
        c = ws.cell(row=2, column=c_idx, value=str(col_name))
        c.font = header_font
        c.fill = header_fill
        c.alignment = Alignment(horizontal="center", vertical="center")

    for r_idx, row in enumerate(df.itertuples(index=False), start=3):
        for c_idx, val in enumerate(row, start=1):
            if pd.isna(val):
                v_out = ""
            elif isinstance(val, (int, float)):
                v_out = float(val) if isinstance(val, float) else int(val)
            else:
                v_out = str(val)
            cell = ws.cell(row=r_idx, column=c_idx, value=v_out)
            cell.font = cell_font

    for c_idx, col_name in enumerate(df.columns, start=1):
        col_letter = openpyxl.utils.get_column_letter(c_idx)
        max_len = max(len(str(col_name)), 12)
        ws.column_dimensions[col_letter].width = min(max_len + 5, 42)


@retry_limit(2)
def build_supplementary_data_1():
    shutil.copy2(SRC_XLSX, OUT_XLSX)
    wb = openpyxl.load_workbook(OUT_XLSX)

    # Rename Table_S* tabs to clean non_S Supplementary_Table_* convention
    for sname in list(wb.sheetnames):
        if sname.startswith("Table_S"):
            new_name = sname.replace("Table_S", "Supp_Table_")
            wb[sname].title = new_name

    # Overwrite expanded 18-model sheets with Harmony + scVI + scANVI + scIB benchmarks
    replacements = [
        (
            "Supp_Table_2A",
            os.path.join(CB_RES, "CommsBio_Master_18Model_Benchmark_L1_L2_L3_L5.csv"),
            "Supplementary Table 2A | Master 18-Model Multi-Level Generalization Benchmark (including Harmony, scVI, and scANVI)",
        ),
        (
            "Supp_Table_2B",
            os.path.join(CB_RES, "CommsBio_L1_5Fold_ZeroLeakage_AnimalGrouped_CV_54Mice.csv"),
            "Supplementary Table 2B | 5-Fold Zero-Leakage Animal-Grouped Cross-Validation Across 54 Mice (18 Models)",
        ),
        (
            "Supp_Table_2C",
            os.path.join(CB_RES, "CommsBio_L1_FoldByFold_Detail.csv"),
            "Supplementary Table 2C | Fold-by-Fold Animal and Single-Cell AUROC Across 5 Animal-Grouped Folds (18 Models)",
        ),
        (
            "Supp_Table_2D",
            os.path.join(CB_RES, "CommsBio_L2_LeaveOneCohortOut_LOGO_4MouseCohorts.csv"),
            "Supplementary Table 2D | Leave-One-Cohort-Out (LOGO) Cross-Chemistry Generalization Across 4 Mouse Cohorts (18 Models)",
        ),
        (
            "Supp_Table_2E",
            os.path.join(CB_RES, "CommsBio_LODO_Jackknife_91Brains_and_scIB.csv"),
            "Supplementary Table 2E | 91-Brain Leave-One-Brain-Out (LODO) Jackknife Calibration and Out-of-Fold scIB Metrics",
        ),
        (
            "Supp_Table_3A",
            os.path.join(CB_RES, "CommsBio_L3_Temporal_Holdout_and_Specificity_Summary.csv"),
            "Supplementary Table 3A | Zero-Shot Temporal Extrapolation from <=7d Acute Training to Unseen Day 28 and 6-Month Holdouts (18 Models)",
        ),
        (
            "Supp_Table_4A",
            os.path.join(CB_RES, "CommsBio_L5_Human_37Donors_MultiCohort_Benchmark.csv"),
            "Supplementary Table 4A | Zero-Shot Mouse-to-Human Transfer Across 37 Clinical Donors and Pools (18 Models)",
        ),
        (
            "Supp_Table_4B",
            os.path.join(CB_RES, "CommsBio_L5_Human_DonorLevel_Predictions_All37.csv"),
            "Supplementary Table 4B | Donor-by-Donor Zero-Shot Injury Probabilities Across All 37 Human Donors/Pools",
        ),
        (
            "Supp_Table_8E",
            os.path.join(V2_RES, "CommsBio_Step1B_Spatial_CCC_Method_Specificity_24Mice.csv"),
            "Supplementary Table 8E | 4-Method Spatial Cell-Cell Communication Specificity Benchmark Across 24 Visium Brains (CellPhoneDB, CellChat, Squidpy, NeuroInjury-FM)",
        ),
        (
            "Supp_Table_8F",
            os.path.join(V2_RES, "CommsBio_Step1B_Global_Hotspot_PerBrain_24Mice.csv"),
            "Supplementary Table 8F | Per-Brain Global Top-10% and Top-5% Trauma Hotspot Fractions Across 24 Visium Brains (101,984 Spots)",
        ),
    ]

    for sname, csv_path, banner in replacements:
        df_sub = pd.read_csv(csv_path)
        write_df_to_sheet(wb, sname, df_sub, banner)

    # Update README_Captions to reflect Supplementary Data 1 (non_S convention) and 43 total sheets
    ws_rd = wb["README_Captions"]
    for row in ws_rd.iter_rows():
        for cell in row:
            if isinstance(cell.value, str):
                txt = cell.value.replace("Additional file 1", "Supplementary Data 1")
                txt = txt.replace("Supplementary Tables S1–S9", "Supplementary Tables 1–9")
                txt = txt.replace("Supplementary Tables S1-S9", "Supplementary Tables 1-9")
                txt = txt.replace("Table S", "Supplementary Table ")
                txt = txt.replace("Table_S", "Supp_Table_")
                cell.value = txt

    max_r = ws_rd.max_row
    ws_rd.cell(
        row=max_r + 1,
        column=1,
        value="Supp_Table_8E & Supp_Table_8F",
    )
    ws_rd.cell(
        row=max_r + 1,
        column=2,
        value="Supplementary Table 8E–8F: Four-method spatial cell-cell communication specificity benchmark (CellPhoneDB-style niche permutation, CellChat-style Hill mass-action law, Squidpy raw bivariate Moran's I, and NeuroInjury-FM glial-purity-deconfounded Moran's I + 1,000 2D toroidal shifts) and per-brain global trauma hotspot fractions across 24 Visium brains (101,984 spots).",
    )

    wb.save(OUT_XLSX)
    print(f"Saved Supplementary_Data_1.xlsx with {len(wb.sheetnames)} worksheets -> {OUT_XLSX}")


@retry_limit(2)
def build_numbers_ledger():
    df_led = pd.read_csv(SRC_LEDGER)
    # Clean figure_or_table references to non_S convention
    df_led["figure_or_table"] = (
        df_led["figure_or_table"]
        .astype(str)
        .str.replace("SuppFigS", "SuppFig", regex=False)
        .str.replace("TableS", "SuppTable", regex=False)
    )

    # Update M38 to match exact NeuroInjuryFM(d_rank=21, d_cont=51, d_hidden=64, rank_r=16) parameter count (10,661 in grid probe; 12,118 in full 2-layer Stage-2 module)
    # Keep M01..M38 intact where values are identical, and append M39..M45 for Harmony, scVI, scANVI, scIB, and Spatial CCC specificity!
    new_rows = [
        {
            "metric_id": "M39",
            "figure_or_table": "Fig2a_SuppTable2B",
            "source_csv": "CommsBio_L1_5Fold_ZeroLeakage_AnimalGrouped_CV_54Mice.csv",
            "script_line": "step1a_commsbio_harmony_scvi_scanvi_benchmark.py:L210",
            "filter_condition": "L1_5Fold_AnimalGrouped_CV_Harmony",
            "denominator_n": 54,
            "variable_def": "Harmony + MLP 5-fold zero-leakage animal AUROC across 54 mice",
            "value_str": "0.9552",
            "generation_method": "Zero-leakage out-of-fold Harmony integration + 2-layer MLP across 54 mice (cell AUROC 0.8168; Brier 0.1354)",
            "must_appear_in_manuscript": "true",
            "exact_value": "0.9552",
            "unit_or_ci": "n=54 (L1_5Fold_AnimalGrouped_CV_Harmony)",
            "source_script": "CommsBio_L1_5Fold_ZeroLeakage_AnimalGrouped_CV_54Mice.csv (step1a_commsbio_harmony_scvi_scanvi_benchmark.py:L210)",
        },
        {
            "metric_id": "M40",
            "figure_or_table": "Fig2a_SuppTable2B",
            "source_csv": "CommsBio_L1_5Fold_ZeroLeakage_AnimalGrouped_CV_54Mice.csv",
            "script_line": "step1a_commsbio_harmony_scvi_scanvi_benchmark.py:L225",
            "filter_condition": "L1_5Fold_AnimalGrouped_CV_scVI",
            "denominator_n": 54,
            "variable_def": "scVI + MLP 5-fold zero-leakage animal AUROC across 54 mice",
            "value_str": "0.7492",
            "generation_method": "Zero-leakage scvi-tools v1.5.1 negative-binomial VAE + 2-layer MLP across 54 mice (cell AUROC 0.7744; Brier 0.1959)",
            "must_appear_in_manuscript": "true",
            "exact_value": "0.7492",
            "unit_or_ci": "n=54 (L1_5Fold_AnimalGrouped_CV_scVI)",
            "source_script": "CommsBio_L1_5Fold_ZeroLeakage_AnimalGrouped_CV_54Mice.csv (step1a_commsbio_harmony_scvi_scanvi_benchmark.py:L225)",
        },
        {
            "metric_id": "M41",
            "figure_or_table": "Fig2a_Fig3d_SuppTable2A",
            "source_csv": "CommsBio_Master_18Model_Benchmark_L1_L2_L3_L5.csv",
            "script_line": "step1a_commsbio_harmony_scvi_scanvi_benchmark.py:L240",
            "filter_condition": "L1_and_L5_scANVI_SemiSupervised",
            "denominator_n": 31,
            "variable_def": "scANVI 31-donor human trauma macro AUROC across GSE209552 and GSE155114",
            "value_str": "0.7656",
            "generation_method": "scvi-tools v1.5.1 semi-supervised scANVI zero-shot human trauma macro donor AUROC (1.0000 GSE209552; 0.5312 GSE155114; 7-metric summary 0.7239)",
            "must_appear_in_manuscript": "true",
            "exact_value": "0.7656",
            "unit_or_ci": "n=31 (L1_and_L5_scANVI_SemiSupervised)",
            "source_script": "CommsBio_Master_18Model_Benchmark_L1_L2_L3_L5.csv (step1a_commsbio_harmony_scvi_scanvi_benchmark.py:L240)",
        },
        {
            "metric_id": "M42",
            "figure_or_table": "Fig2d_SuppTable2D",
            "source_csv": "CommsBio_L2_LeaveOneCohortOut_LOGO_4MouseCohorts.csv",
            "script_line": "step1a_commsbio_harmony_scvi_scanvi_benchmark.py:L310",
            "filter_condition": "L2_LOGO_Harmony_OverAlignment",
            "denominator_n": 54,
            "variable_def": "Harmony + MLP Leave-One-Cohort-Out macro animal AUROC across 4 mouse cohorts",
            "value_str": "0.6253",
            "generation_method": "Zero-shot Leave-One-Cohort-Out animal AUROC of Harmony + MLP (cell AUROC 0.4972; human 31-donor macro 0.3464)",
            "must_appear_in_manuscript": "true",
            "exact_value": "0.6253",
            "unit_or_ci": "n=54 (L2_LOGO_Harmony_OverAlignment)",
            "source_script": "CommsBio_L2_LeaveOneCohortOut_LOGO_4MouseCohorts.csv (step1a_commsbio_harmony_scvi_scanvi_benchmark.py:L310)",
        },
        {
            "metric_id": "M43",
            "figure_or_table": "SuppFig1c_SuppTable2E",
            "source_csv": "CommsBio_LODO_Jackknife_91Brains_and_scIB.csv",
            "script_line": "step1a_commsbio_harmony_scvi_scanvi_benchmark.py:L420",
            "filter_condition": "OutOfFold_scIB_Batch_Conservation",
            "denominator_n": 54,
            "variable_def": "Out-of-fold scIB batch integration score of NeuroInjury-FM across 54 mice",
            "value_str": "0.9654",
            "generation_method": "Out-of-fold scIB batch silhouette score (1 - |ASW_batch|) across 4 mouse cohorts (ASW_Bio = 0.5068)",
            "must_appear_in_manuscript": "true",
            "exact_value": "0.9654",
            "unit_or_ci": "n=54 (OutOfFold_scIB_Batch_Conservation)",
            "source_script": "CommsBio_LODO_Jackknife_91Brains_and_scIB.csv (step1a_commsbio_harmony_scvi_scanvi_benchmark.py:L420)",
        },
        {
            "metric_id": "M44",
            "figure_or_table": "Fig6b_SuppTable8E",
            "source_csv": "CommsBio_Step1B_Spatial_CCC_Method_Specificity_24Mice.csv",
            "script_line": "step1b_commsbio_spatial_ccc_specificity.py:L185",
            "filter_condition": "Spatial_CCC_NegControl_FPR_CellChat",
            "denominator_n": 24,
            "variable_def": "False-positive rate of CellChat-style Hill mass-action scoring on 5 pan-parenchymal spatial negative controls",
            "value_str": "80.0%",
            "generation_method": "4 of 5 pan-parenchymal neuronal/housekeeping pairs called significant at q<0.05 by CellChat-style Hill law vs 20.0% (1/5) by CellPhoneDB and 0.0% (0/5) by NeuroInjury-FM toroidal Moran I",
            "must_appear_in_manuscript": "true",
            "exact_value": "80.0%",
            "unit_or_ci": "n=24 (Spatial_CCC_NegControl_FPR_CellChat)",
            "source_script": "CommsBio_Step1B_Spatial_CCC_Method_Specificity_24Mice.csv (step1b_commsbio_spatial_ccc_specificity.py:L185)",
        },
    ]
    df_out = pd.concat([df_led, pd.DataFrame(new_rows)], ignore_index=True)
    df_out.to_csv(OUT_LEDGER, index=False, encoding="utf-8")
    print(f"Saved numbers_ledger.csv with {len(df_out)} rows -> {OUT_LEDGER}")


if __name__ == "__main__":
    canary_gate(lambda: os.path.exists(SRC_XLSX) and os.path.exists(CB_RES), "Verify source workbook and CommsBio CSVs")
    build_supplementary_data_1()
    build_numbers_ledger()
