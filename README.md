# Clinical Pulmonary Tuberculosis (TB) Triage with Machine Learning

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset License](https://img.shields.io/badge/Dataset-CC%20BY%204.0-4c1)](https://creativecommons.org/licenses/by/4.0/)
[![No Data Leakage](https://img.shields.io/badge/Validation-Leak--Free%20%2B%20LOCO-2f855a)](#3-methodology--anti-leakage-engineering)

End-to-end, reproducible machine learning pipeline for **early clinical triage of active pulmonary tuberculosis (TB)** using real, microbiologically confirmed multi-country patient data (symptoms, medical history, and point-of-care serum C-reactive protein).

> **Project Evolution (v1 → v2):** This repository is a ground-up engineering and scientific rebuild of our Semester 5 Artificial Intelligence coursework (*Kelompok 1, Teknik Informatika — Universitas Kebangsaan Republik Indonesia*). The original v1 report and notebook are preserved in [`archive/v1-uas-semester5/`](archive/v1-uas-semester5/) for full transparency.

---

## 1. Why Rebuild? Technical Audit (v1 → v2)

| Dimension | Original Coursework (v1) | Rebuilt Clinical Pipeline (v2) |
| :--- | :--- | :--- |
| **Dataset** | Synthetic Kaggle CSV (`20,000` rows) where all 13 symptom features had near-zero correlation (`\|r\| ≤ 0.011`) with `Class` | **Real peer-reviewed clinical cohort** (*PLOS ONE*, DOI `10.1371/journal.pone.0254002`, CC BY 4.0) — **765 adults** across **5 countries** |
| **Ground-Truth Label** | Overwritten via circular synthetic formula (`0.45*Blood + 0.35*Cough + 0.20*Weight + N(0, 0.12)`) | **Microbiologically confirmed** sputum culture/smear diagnosis (**391 Confirmed TB** [`289 S+C+`, `102 S-C+`] vs **374 Confirmed Non-TB**) |
| **Data Leakage & Confounding** | Baseline ran SMOTE before train/test split; missing `predict()` call in final notebook | Strict inside-fold `Pipeline` + `ColumnTransformer`; post-diagnostic labs & `country` blocked via unit-tested guard; harmonized `BCG_HX == "Scar" → "Yes"` to eliminate `TBDB_export` site confounding |
| **Modeling & Thresholds** | Single RBF SVM with default `0.50` threshold | **6-model Repeated CV ablation**, **4-model `GridSearchCV`**, **WHO Triage TPP** threshold tuning (`Sensitivity ≥ 90%` via train OOF) |
| **Validation & Interpretability** | Single random split only | Untouched 80/20 holdout, **Leave-One-Country-Out (LOCO)** external validation, **Smear+/- & HIV subgroup audits**, **Permutation Importance**, & **Adjusted Odds Ratios** |
| **Codebase & Reproducibility** | Monolithic notebook + duplicated CSVs (>430 MB clutter) | Modular `src/` package, single CLI command (`python -m src.train_pipeline`), automated `unittest` suite, fully executed clean notebook |

---

## 2. Dataset & Clinical Overview

- **Source:** Samuels THA, Wyss R, Ongarello S, Moore DAJ, Schumacher SG, Denkinger CM (2021). *"Evaluation of the diagnostic performance of laboratory-based c-reactive protein as a triage test for active pulmonary tuberculosis."* **PLOS ONE**, 16(7): e0254002. DOI: [`10.1371/journal.pone.0254002`](https://doi.org/10.1371/journal.pone.0254002) (**CC BY 4.0**).
- **Cohort (`n = 765`):** Adults presenting with presumptive pulmonary TB across **Vietnam (`267`)**, **Peru (`263`)**, **South Africa (`140`)**, **Cambodia (`48`)**, and **Georgia (`47`)**.
- **Pre-Diagnostic Features (`16` raw inputs):** Age, sex, 10 clinical symptoms (`cough`, `sputum_production`, `hemoptysis`, `chest_pain`, `dyspnea`, `malaise`, `fever`, `night_sweats`, `weight_loss`, `lymphadenopathy`), medical history (`tb_history`, `bcg_history`, `hiv_status`), and point-of-care serum **C-reactive protein (`crp_mg_l`)**.
- Full variable definitions and leakage-exclusion rules are documented in [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md).

![Clinical Cohort EDA](reports/figures/01_eda_clinical_profile.png)

---

## 3. Methodology & Anti-Leakage Engineering

1. **Strict Feature Allowlist (`src/data_loader.py`):** All confirmatory microbiology columns (smear grades, culture, GeneXpert, follow-up treatment) and site identifiers (`country`, `STUDY_NAME`, `barcode`) are programmatically blocked from entering `X` (`assert_no_leakage_columns()`, verified by `tests/test_pipeline.py`).
2. **Sub-Cohort Confounding Audit (`BCG_HX` Harmonization):** During initial explainability inspection, `bcg_history == "Scar"` appeared as the #2 predictor (`aOR = 3.79`). Cross-tabulating against `STUDY_NAME` revealed that **100% (`78/78`) of `"Scar"` records originated exclusively from a single 87%-TB-enriched sub-study (`TBDB_export`)**, whereas other sites encoded BCG vaccination as `"Yes"`. Harmonizing `"Scar" → "Yes"` eliminated this shortcut and aligned feature importances with clinical biology.
3. **Inside-Fold Preprocessing (`src/preprocessing.py`):**
   - `ClinicalFeatureEngineer`: `log1p(crp_mg_l)` (skew stabilization) + `who_4_symptom_count` (official WHO 4-symptom TB screen count: cough + fever + night sweats + weight loss).
   - `ColumnTransformer`: Median imputation + `StandardScaler` for numeric features; mode imputation for binary symptoms; mode imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical history.
4. **No-Peeking Model Selection & WHO TPP Calibration (`src/modeling.py`):**
   - 80/20 stratified split (`n_train = 612`, `n_test = 153`).
   - Hyperparameter tuning (`GridSearchCV`, 5-fold CV) and WHO triage probability threshold selection (targeting **Sensitivity ≥ 90%** via out-of-fold training predictions) run **strictly on the training split**.
   - The primary model is selected solely by **Training CV ROC-AUC**, then evaluated once on the untouched holdout test set.

---

## 4. Key Experimental Results

### A. Feature Ablation & 3×5 Repeated Stratified CV (`n = 765`, 15 Folds)

Combining clinical symptoms + history with point-of-care serum CRP produces a substantial **+0.05 to +0.10 ROC-AUC gain** over either modality alone across all 6 model families:

| Feature Set | Best Model | ROC-AUC (Mean ± SD) | PR-AUC | Accuracy | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. CRP Biomarker Only** (`1` feat) | `SVM_RBF` | `0.7769 ± 0.0376` | `0.7645` | `71.9%` | `0.7222` |
| **2. Symptoms + History Only** (`15` feat) | `RandomForest` | `0.7352 ± 0.0242` | `0.7218` | `67.8%` | `0.7092` |
| **3. Primary Triage: Symptoms + History + CRP** (`16` feat) | **`RandomForest`** | **`0.8308 ± 0.0260`** | `0.8258` | **`77.1%`** | **`0.7739`** |
| **3. Primary Triage: Symptoms + History + CRP** (`16` feat) | **`SVM_RBF`** | **`0.8292 ± 0.0335`** | **`0.8268`** | `76.1%` | `0.7645` |
| **3. Primary Triage: Symptoms + History + CRP** (`16` feat) | `HistGradientBoosting` | `0.8248 ± 0.0313` | `0.8226` | `76.2%` | `0.7650` |
| **3. Primary Triage: Symptoms + History + CRP** (`16` feat) | `LogisticRegression` | `0.8171 ± 0.0346` | `0.8180` | `75.4%` | `0.7583` |

![Feature Ablation and CV Benchmark](reports/figures/02_ablation_and_cv_benchmark.png)

---

### B. Tuned Holdout Test Evaluation (`n = 153`) & WHO Triage Operating Point

Based strictly on 5-fold Training CV ROC-AUC, **`SVM_RBF`** (`C=1.0, gamma=0.1`, Train CV AUC = **`0.8510`**) was selected as the primary model:

| Model (Tuned on Train Split) | Train CV AUC | Holdout AUC | Holdout PR-AUC | Default (`0.50`) Acc / Sens / Spec | WHO Triage Thr (OOF Train) | WHO Triage Sens / Spec / NPV | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SVM_RBF`** *(Selected)* | **`0.8510`** | `0.7768` | `0.7424` | `75.2%` / `71.8%` / `78.7%` | `0.26` | **`88.5%`** / `48.0%` / **`80.0%`** | `0.1907` |
| `RandomForest` | `0.8449` | `0.7829` | `0.7349` | `74.5%` / `69.2%` / `80.0%` | `0.305` | `83.3%` / `56.0%` / `76.4%` | `0.1909` |
| `HistGradientBoosting` | `0.8408` | **`0.7940`** | **`0.7524`** | `75.2%` / `73.1%` / `77.3%` | `0.275` | `84.6%` / `54.7%` / `77.4%` | **`0.1891`** |
| `LogisticRegression` | `0.8344` | `0.7617` | `0.7308` | `73.2%` / `70.5%` / `76.0%` | `0.275` | **`89.7%`** / `40.0%` / `79.0%` | `0.1994` |

![Holdout ROC and PR Curves](reports/figures/03_holdout_roc_pr_curves.png)
![Confusion Matrix and Calibration](reports/figures/04_confusion_and_calibration.png)

> **Clinical Interpretation of WHO TPP:** Tuning the operating point strictly on training folds lifts holdout sensitivity to **88.5%–89.7%** (reducing missed active TB cases in `SVM_RBF` from `22` down to `9` out of `78`), while specificity (`40%–56%`) remains below the WHO TPP ideal of `≥ 70%`. This faithfully reproduces the clinical literature: symptom + CRP triage achieves high rule-out sensitivity (NPV ~80%) and works best alongside digital chest X-ray (CAD) prior to confirmatory GeneXpert/culture testing.

---

### C. Geographic External Validation — Leave-One-Country-Out (LOCO)

Training on 4 countries and evaluating on the unseen 5th country exposes genuine **clinical domain shift**:

| Held-Out Country (`n`) | `HistGradientBoosting` | `SVM_RBF` | `RandomForest` | `LogisticRegression` |
| :--- | :---: | :---: | :---: | :---: |
| **Peru** (`n=263`) | `0.8752` | `0.8786` | **`0.9006`** | `0.8926` |
| **Georgia** (`n=47`) | **`0.7980`** | `0.7745` | `0.7765` | `0.7588` |
| **South Africa** (`n=140`) | `0.7780` | `0.7596` | **`0.7806`** | `0.6998` |
| **Vietnam** (`n=267`) | `0.6272` | `0.6838` | `0.6517` | **`0.6999`** |
| **Cambodia** (`n=48`) | **`0.6352`** | `0.6000` | `0.5852` | `0.5944` |
| **Mean LOCO ROC-AUC** | **`0.7427`** | `0.7393` | `0.7389` | `0.7291` |

*Why did Cambodia drop (`AUC ~0.60`)?* Exploratory analysis showed Cambodian Non-TB controls had a median serum CRP of **`22.3 mg/L`** (vs `2.1 mg/L` in Peru), almost identical to TB cases (`25.6 mg/L`), indicating a high burden of non-TB acute inflammatory respiratory infections in that clinic cohort.

![LOCO External Validation](reports/figures/05_external_validation_loco.png)

---

### D. Clinical Subgroup Audit (`SVM_RBF`, Holdout Test) & Explainability

- **Smear-Positive (`S+C+`, `n=53`) vs Smear-Negative (`S-C+`, `n=25`) TB:** Switching from the default `0.50` threshold to the WHO triage operating point (`0.26`) boosts detection of hard **smear-negative culture-positive TB** from **`60.0%` → `84.0%`**, and smear-positive TB from **`77.4%` → `90.6%`**.
- **HIV Status:** At the WHO triage operating point, **`HIV-Positive`** patients achieve **`90.9%`** sensitivity, **`60.0%`** specificity, and **`78.4%`** accuracy (matching WHO sensitivity targets in a high-risk subpopulation).
- **Biologically Faithful Drivers:** After harmonizing `bcg_history`, **serum CRP** (`Permutation AUC drop = +0.177`, `aOR = 3.55`, 95% CI `2.92–4.89`), **hemoptysis** (`aOR = 1.84`, 95% CI `1.23–2.70`), and **WHO 4-symptom count** (`aOR = 1.25`, 95% CI `1.04–1.60`) emerge as the primary positive TB predictors, while isolated **dyspnea** (`aOR = 0.43`) and older **age** (`aOR = 0.59`) favor non-TB cardiopulmonary differentials.

![Explainability Permutation Importance and Adjusted Odds Ratios](reports/figures/06_explainability_importance_or.png)

---

## 5. Repository Structure

```text
├── README.md                                  # Project overview, audit, results, & reproduction guide
├── requirements.txt                           # Python dependencies
├── .gitignore                                 # Excludes temp files, checkpoints, and binary model artifacts
├── data/
│   ├── raw/plos_one_0254002_s014.xlsx         # Original unmodified CC BY 4.0 PLOS ONE dataset
│   ├── processed/tb_clinical_triage.csv       # Clean, harmonized, leak-free clinical dataset (765 rows)
│   └── DATA_DICTIONARY.md                     # Feature schema, harmonization notes, & leakage guard policy
├── src/
│   ├── data_loader.py                         # Raw-to-clean ETL, schema checks, & forbidden-column guard
│   ├── preprocessing.py                       # ClinicalFeatureEngineer + inside-fold ColumnTransformer
│   ├── modeling.py                            # 6-model CV ablation, GridSearchCV, & WHO TPP threshold tuning
│   ├── evaluation.py                          # Metrics, LOCO validation, subgroup audits, permutation & ORs
│   ├── visualization.py                       # Publication-quality matplotlib/seaborn figure generators
│   └── train_pipeline.py                      # Single CLI entrypoint to reproduce all metrics & figures
├── notebooks/
│   └── 01_tb_clinical_triage_ml.ipynb         # Clean, fully executed end-to-end interactive analysis
├── reports/
│   ├── metrics/                               # Reproducible CSV/JSON evaluation outputs
│   └── figures/                               # High-DPI PNG figures referenced in this README
├── tests/
│   └── test_pipeline.py                       # Automated leakage-guard & pipeline regression tests
└── archive/
    └── v1-uas-semester5/                      # Preserved original Semester 5 UAS reports & v1 notebook
```

---

## 6. How to Reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full end-to-end pipeline (rebuilds processed CSV, metrics, and figures; saves no model binaries)
python -m src.train_pipeline

# 3. Run automated schema & leakage-prevention tests
python -m unittest discover -s tests -v

# 4. Explore or re-run the interactive notebook
jupyter notebook notebooks/01_tb_clinical_triage_ml.ipynb
```

---

## 7. Citation & Ethical Disclaimer

- **Dataset Citation:** Samuels THA, Wyss R, Ongarello S, Moore DAJ, Schumacher SG, Denkinger CM (2021). *Evaluation of the diagnostic performance of laboratory-based c-reactive protein as a triage test for active pulmonary tuberculosis.* PLOS ONE 16(7): e0254002. https://doi.org/10.1371/journal.pone.0254002 (CC BY 4.0).
- **Medical Disclaimer:** This codebase is developed strictly for **academic research and machine learning engineering education**. It is **not** a validated or approved clinical diagnostic device and must never be used to make real patient care decisions without qualified medical evaluation and confirmatory microbiological testing.
