"""Leak-free scikit-learn preprocessing and domain feature engineering pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_SETS,
    NUMERIC_FEATURES,
    assert_no_leakage_columns,
)


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless domain feature transformer executed strictly inside CV folds.

    Transformations:
    - Applies `log1p` to right-skewed serum C-reactive protein (`crp_mg_l`) when present.
    - Computes the WHO 4-symptom tuberculosis screening count (`who_4_symptom_count`:
      cough + fever + night sweats + weight loss) when all 4 symptoms are present.
    """

    WHO_4_SYMPTOMS = ("cough", "fever", "night_sweats", "weight_loss")

    def fit(self, X: pd.DataFrame, y=None) -> "ClinicalFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "crp_mg_l" in df.columns:
            df["log_crp"] = np.log1p(pd.to_numeric(df["crp_mg_l"], errors="coerce").clip(lower=0.0))
            df = df.drop(columns=["crp_mg_l"])

        if all(col in df.columns for col in self.WHO_4_SYMPTOMS):
            df["who_4_symptom_count"] = df[list(self.WHO_4_SYMPTOMS)].fillna(0).sum(axis=1)

        return df


def build_preprocessor(feature_set: str = "clinical_triage") -> Pipeline:
    """Build a leak-free preprocessing pipeline for the requested feature subset."""
    if feature_set not in FEATURE_SETS:
        raise KeyError(f"Unknown feature_set={feature_set!r}. Choose from {list(FEATURE_SETS)}")

    raw_cols = FEATURE_SETS[feature_set]
    assert_no_leakage_columns(raw_cols)

    # Determine engineered column names produced by ClinicalFeatureEngineer.
    num_cols: list[str] = []
    if "age" in raw_cols:
        num_cols.append("age")
    if "crp_mg_l" in raw_cols:
        num_cols.append("log_crp")
    if all(col in raw_cols for col in ClinicalFeatureEngineer.WHO_4_SYMPTOMS):
        num_cols.append("who_4_symptom_count")

    bin_cols = [c for c in BINARY_FEATURES if c in raw_cols]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in raw_cols]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if num_cols:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if bin_cols:
        transformers.append(
            (
                "binary",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                    ]
                ),
                bin_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            )
        )

    col_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", ClinicalFeatureEngineer()),
            ("column_transform", col_transformer),
        ]
    )
