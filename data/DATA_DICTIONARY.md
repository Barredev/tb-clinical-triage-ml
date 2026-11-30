# Data Dictionary — Clinical Pulmonary Tuberculosis Triage Dataset

## 1. Source & Attribution (CC BY 4.0)

- **Original Publication:** Samuels THA, Wyss R, Ongarello S, Moore DAJ, Schumacher SG, Denkinger CM (2021). *"Evaluation of the diagnostic performance of laboratory-based c-reactive protein as a triage test for active pulmonary tuberculosis."* **PLOS ONE**, 16(7): e0254002.
- **DOI:** `10.1371/journal.pone.0254002`
- **Raw Supplementary File:** `data/raw/plos_one_0254002_s014.xlsx` (`S14 Dataset`, sheet `"For analysis"`)
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Cohort:** 765 anonymized adults presenting with presumptive pulmonary tuberculosis across **5 countries** (Vietnam: 267, Peru: 263, South Africa: 140, Cambodia: 48, Georgia: 47).
- **Privacy:** Fully de-identified in source publication (`barcode` stripped in processed CSV; zero PII).

---

## 2. Processed Dataset Schema (`data/processed/tb_clinical_triage.csv`)

Generated deterministically via `src/data_loader.py` (`build_processed_dataset()`).

### A. Pre-Diagnostic Clinical Triage Features (Model Inputs `X`)

| Column | Type | Values / Range | Missing | Clinical Meaning |
| :--- | :--- | :--- | ---: | :--- |
| `age` | float | 17 – 88 years | 1 (0.1%) | Patient age at presentation |
| `crp_mg_l` | float | 0.0 – 383.7 mg/L | 0 (0.0%) | Serum C-reactive protein concentration (point-of-care triage biomarker; transformed via `log1p` inside pipeline) |
| `sex_female` | int | `0` = Male, `1` = Female | 0 (0.0%) | Biological sex |
| `cough` | int | `0` = No, `1` = Yes | 0 (0.0%) | Presence of cough |
| `sputum_production` | float | `0` = No, `1` = Yes | 47 (6.1%)* | Productive cough / expectoration |
| `hemoptysis` | int | `0` = No, `1` = Yes | 0 (0.0%) | Coughing up blood |
| `chest_pain` | float | `0` = No, `1` = Yes | 47 (6.1%)* | Thoracic / chest pain |
| `dyspnea` | float | `0` = No, `1` = Yes | 47 (6.1%)* | Shortness of breath |
| `malaise` | float | `0` = No, `1` = Yes | 47 (6.1%)* | General fatigue / malaise |
| `fever` | int | `0` = No, `1` = Yes | 0 (0.0%) | Reported fever |
| `night_sweats` | int | `0` = No, `1` = Yes | 0 (0.0%) | Drenching night sweats |
| `weight_loss` | int | `0` = No, `1` = Yes | 0 (0.0%) | Unintentional weight loss |
| `lymphadenopathy` | float | `0` = No, `1` = Yes | 47 (6.1%)* | Palpable lymph node swelling |
| `tb_history` | category | `No`, `Yes`, `Unknown` | 0 (0.0%) | History of prior tuberculosis episode |
| `bcg_history` | category | `No`, `Yes`, `Unknown` | 47 (6.1%)* | Prior BCG vaccination status (`Scar` harmonized into `Yes` to prevent `TBDB_export` sub-cohort confounding, where all 78 `Scar` rows originated) |
| `hiv_status` | category | `Negative`, `Positive`, `Unknown` | 0 (0.0%) | Adjudicated HIV infection status |

*\*Missingness note:* All 47 missing entries on the 5 secondary symptoms (`sputum_production`, `chest_pain`, `dyspnea`, `malaise`, `lymphadenopathy`) and `bcg_history` belong to the Georgia (`Ultra`) sub-cohort where only the 5 core symptoms were recorded. Imputation is performed strictly inside cross-validation folds (without missingness indicators) to prevent study-site leakage.

### B. Target Variable (`y`)

| Column | Type | Distribution | Definition |
| :--- | :--- | :--- | :--- |
| `tb_status` | int | `1` = 391 (51.1%), `0` = 374 (48.9%) | Gold-standard microbiologically confirmed pulmonary TB vs confirmed non-TB |

### C. Evaluation-Only Metadata (Strictly Excluded from `X`)

| Column | Role in Evaluation | Why Excluded from Model Training |
| :--- | :--- | :--- |
| `country` | Leave-One-Country-Out (LOCO) external validation | Prevents geographic shortcut learning; forces clinically generalizable triage |
| `microbiology_category` | Subgroup audit (`S+C+` vs `S-C+` sensitivity) | Post-diagnostic confirmatory lab result (direct target leakage) |
| `smear_positive` | Subgroup audit | Post-diagnostic sputum smear microscopy (direct target leakage) |
| `chest_xray_abnormal` | Descriptive context only | Radiology may be unavailable at primary-care triage; 93 missing values |

---

## 3. Leakage Guard Policy

All downstream diagnostic/follow-up columns in the raw 189-column workbook (`SP1_*`, `SP2_*`, `SP3_*`, `Cult_Res_1`, `S+_Overall`, `SC_Overall`, `LC_Overall`, `Xpert*`, `CX_DX`, `CXR_Algo_Res`, `FU_*`, `TB_TX_*`, `STUDY_NAME`, `barcode`) are dropped during ingestion and blocked by `assert_no_leakage_columns()` (verified by `tests/test_pipeline.py`).
