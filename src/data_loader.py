"""Data ingestion, clinical curation, and strict leakage-prevention utilities.

Source dataset:
    Samuels THA, Wyss R, Ongarello S, Moore DAJ, Schumacher SG, Denkinger CM (2021).
    "Evaluation of the diagnostic performance of laboratory-based c-reactive protein
    as a triage test for active pulmonary tuberculosis." PLOS ONE, 16(7): e0254002.
    DOI: 10.1371/journal.pone.0254002 (CC BY 4.0).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "plos_one_0254002_s014.xlsx"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "tb_clinical_triage.csv"

TARGET_COL = "tb_status"

# Strict allowlist of pre-diagnostic clinical features (available at point of triage).
NUMERIC_FEATURES: list[str] = ["age", "crp_mg_l"]
BINARY_FEATURES: list[str] = [
    "sex_female",
    "cough",
    "sputum_production",
    "hemoptysis",
    "chest_pain",
    "dyspnea",
    "malaise",
    "fever",
    "night_sweats",
    "weight_loss",
    "lymphadenopathy",
]
CATEGORICAL_FEATURES: list[str] = ["tb_history", "bcg_history", "hiv_status"]

ALL_CLINICAL_FEATURES: list[str] = (
    NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
)

# Metadata kept ONLY for external validation (LOCO) and clinical subgroup audits.
METADATA_COLS: list[str] = [
    "country",
    "microbiology_category",
    "smear_positive",
    "chest_xray_abnormal",
]

# Feature subsets for structured ablation experiments.
FEATURE_SETS: dict[str, list[str]] = {
    "crp_only": ["crp_mg_l"],
    "symptoms_history": [
        "age",
        *BINARY_FEATURES,
        *CATEGORICAL_FEATURES,
    ],
    "clinical_triage": ALL_CLINICAL_FEATURES,
}

# Explicit guard against post-diagnostic or confounding columns entering model X.
FORBIDDEN_FEATURE_COLS: set[str] = {
    TARGET_COL,
    *METADATA_COLS,
    "barcode",
    "STUDY_NAME",
    "Cult_Res_1",
    "S+_Overall",
    "SC_Overall",
    "LC_Overall",
    "Smear status2",
    "p_cat",
    "TB Status",
    "Xpert_Pos1",
    "Xpert_Pos_Any",
    "CXR_Algo_Res",
}


def build_processed_dataset(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Curate raw PLOS ONE Excel file into a clean, leak-free clinical triage CSV.

    Only pre-diagnostic clinical variables (demographics, symptoms, TB/BCG/HIV history,
    and point-of-care serum CRP) plus evaluation-only metadata and the confirmed
    microbiological target are retained.
    """
    raw = pd.read_excel(raw_path, sheet_name="For analysis")

    # Map adjudicated study codes into clear, self-documenting categorical values.
    # Harmonize BCG code 2.0 ("Scar") -> "Yes": clinically a visible BCG scar confirms
    # vaccination, and all 78 "Scar" records originate exclusively from the TBDB_export
    # sub-cohort (87% TB-enriched), so keeping "Scar" separate introduces site confounding.
    tb_hx_map = {0: "No", 1: "Yes", 2: "Unknown"}
    bcg_map = {0.0: "No", 1.0: "Yes", 2.0: "Yes", 3.0: "Unknown"}
    hiv_map = {0: "Negative", 1: "Positive", 2: "Unknown"}

    cx_norm = raw["CX_NORMAL"].astype(str).str.strip().str.lower()
    cxr_abnormal = np.where(cx_norm == "no", 1.0, np.where(cx_norm == "yes", 0.0, np.nan))

    clean = pd.DataFrame(
        {
            # Pre-diagnostic clinical triage features
            "age": pd.to_numeric(raw["Age"], errors="coerce"),
            "crp_mg_l": pd.to_numeric(raw["Result"], errors="coerce").clip(lower=0.0),
            "sex_female": pd.to_numeric(raw["SexCode"], errors="coerce"),
            "cough": pd.to_numeric(raw["Cough_Code"], errors="coerce"),
            "sputum_production": pd.to_numeric(raw["Sput_Code"], errors="coerce"),
            "hemoptysis": pd.to_numeric(raw["Haemop_Code"], errors="coerce"),
            "chest_pain": pd.to_numeric(raw["CP_Code"], errors="coerce"),
            "dyspnea": pd.to_numeric(raw["Dysp_Code"], errors="coerce"),
            "malaise": pd.to_numeric(raw["Mala_Code"], errors="coerce"),
            "fever": pd.to_numeric(raw["Fev_Code"], errors="coerce"),
            "night_sweats": pd.to_numeric(raw["Sweat_Code"], errors="coerce"),
            "weight_loss": pd.to_numeric(raw["WtLoss_Code"], errors="coerce"),
            "lymphadenopathy": pd.to_numeric(raw["LN_Code"], errors="coerce"),
            "tb_history": raw["TB_Hx_Code"].map(tb_hx_map),
            "bcg_history": raw["BCGhx_code"].map(bcg_map),
            "hiv_status": raw["HIVStatus"].map(hiv_map),
            # Evaluation-only metadata (excluded from model features)
            "country": raw["Country"].astype(str).str.strip(),
            "microbiology_category": raw["p_cat"].astype(str).str.strip(),
            "smear_positive": pd.to_numeric(raw["Smear status2"], errors="coerce").astype(int),
            "chest_xray_abnormal": cxr_abnormal,
            # Gold-standard microbiologically confirmed target
            TARGET_COL: pd.to_numeric(raw["TB Status"], errors="coerce").astype(int),
        }
    )

    validate_schema(clean)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output_path, index=False)
    return clean


def load_processed_dataset(
    processed_path: Path = PROCESSED_DATA_PATH,
    raw_path: Path = RAW_DATA_PATH,
) -> pd.DataFrame:
    """Load processed clinical TB CSV, building it from raw Excel if missing."""
    if not processed_path.exists():
        return build_processed_dataset(raw_path=raw_path, output_path=processed_path)
    df = pd.read_csv(processed_path)
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Validate dataset columns, target values, and clinical feature ranges."""
    expected = set(ALL_CLINICAL_FEATURES + METADATA_COLS + [TARGET_COL])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Processed dataset is missing columns: {sorted(missing)}")

    unique_targets = set(df[TARGET_COL].dropna().unique())
    if unique_targets != {0, 1}:
        raise ValueError(f"Target column {TARGET_COL!r} must be binary {{0, 1}}, got {unique_targets}")

    if (df["crp_mg_l"].dropna() < 0).any():
        raise ValueError("CRP values cannot be negative.")


def assert_no_leakage_columns(feature_cols: list[str]) -> None:
    """Raise ValueError if any target, post-diagnostic, or metadata column enters X."""
    leaked = set(feature_cols) & FORBIDDEN_FEATURE_COLS
    if leaked:
        raise ValueError(f"Data leakage detected! Forbidden columns in features: {sorted(leaked)}")


def split_features_target(
    df: pd.DataFrame,
    feature_set: str = "clinical_triage",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (X, y, metadata) for a specified feature ablation set."""
    if feature_set not in FEATURE_SETS:
        raise KeyError(f"Unknown feature_set={feature_set!r}. Choose from {list(FEATURE_SETS)}")
    cols = FEATURE_SETS[feature_set]
    assert_no_leakage_columns(cols)
    X = df[cols].copy()
    y = df[TARGET_COL].astype(int).copy()
    meta = df[METADATA_COLS].copy()
    return X, y, meta
