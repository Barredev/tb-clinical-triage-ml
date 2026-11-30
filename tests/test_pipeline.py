"""Automated tests verifying clinical schema integrity, leakage prevention, and pipeline execution."""

from __future__ import annotations

import unittest
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.data_loader import (
    ALL_CLINICAL_FEATURES,
    FEATURE_SETS,
    FORBIDDEN_FEATURE_COLS,
    assert_no_leakage_columns,
    load_processed_dataset,
    split_features_target,
)
from src.modeling import build_model_pipeline, find_who_tpp_threshold


class TestClinicalTBPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_processed_dataset()

    def test_dataset_shape_and_binary_target(self) -> None:
        self.assertEqual(len(self.df), 765)
        self.assertEqual(set(self.df["tb_status"].unique()), {0, 1})
        self.assertGreater(self.df["tb_status"].sum(), 300)
        self.assertNotIn("Scar", set(self.df["bcg_history"].dropna().unique()))

    def test_no_leakage_columns_in_any_feature_set(self) -> None:
        for fs_name, cols in FEATURE_SETS.items():
            assert_no_leakage_columns(cols)
            self.assertTrue(set(cols).isdisjoint(FORBIDDEN_FEATURE_COLS), f"Leakage in {fs_name}")

    def test_leakage_guard_blocks_post_diagnostic_columns(self) -> None:
        with self.assertRaises(ValueError):
            assert_no_leakage_columns(["age", "crp_mg_l", "microbiology_category"])
        with self.assertRaises(ValueError):
            assert_no_leakage_columns(["age", "country"])
        with self.assertRaises(ValueError):
            assert_no_leakage_columns(["age", "smear_positive"])

    def test_end_to_end_pipeline_fit_predict_no_nans(self) -> None:
        X, y, _ = split_features_target(self.df, feature_set="clinical_triage")
        self.assertEqual(list(X.columns), ALL_CLINICAL_FEATURES)

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        pipe = build_model_pipeline(LogisticRegression(max_iter=1000, random_state=42), "clinical_triage")
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)[:, 1]

        self.assertEqual(len(probs), len(y_te))
        self.assertFalse(np.isnan(probs).any())
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

    def test_who_tpp_threshold_selection(self) -> None:
        X, y, _ = split_features_target(self.df, feature_set="clinical_triage")
        pipe = build_model_pipeline(LogisticRegression(max_iter=1000, random_state=42), "clinical_triage")
        thr, sens, spec = find_who_tpp_threshold(pipe, X, y, target_sensitivity=0.90, cv_splits=5)
        self.assertGreater(thr, 0.0)
        self.assertLess(thr, 1.0)
        self.assertGreaterEqual(sens, 0.90)
        self.assertGreater(spec, 0.40)


if __name__ == "__main__":
    unittest.main()
