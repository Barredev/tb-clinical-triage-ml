"""Model definitions, cross-validation benchmarking, hyperparameter tuning, and WHO TPP threshold selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC

from src.data_loader import FEATURE_SETS, split_features_target
from src.preprocessing import build_preprocessor

RANDOM_STATE = 42


def get_base_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return 6 diverse, well-regularized classifiers for clinical TB triage."""
    return {
        "LogisticRegression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=random_state,
        ),
        "LinearSVM": LinearSVC(
            C=1.0,
            max_iter=5000,
            random_state=random_state,
        ),
        # probability=False uses decision_function directly for ROC-AUC/PR-AUC (6x faster in CV)
        "SVM_RBF": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=False,
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        ),
    }


def build_model_pipeline(
    estimator: Any,
    feature_set: str = "clinical_triage",
) -> Pipeline:
    """Wrap preprocessing and classifier in a single leak-free scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_set=feature_set)),
            ("classifier", estimator),
        ]
    )


def run_ablation_benchmark(
    df: pd.DataFrame,
    n_splits: int = 5,
    n_repeats: int = 3,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Benchmark all 6 models across 3 clinical feature sets using Repeated Stratified CV."""
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    specificity_scorer = make_scorer(recall_score, pos_label=0)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "accuracy": "accuracy",
        "f1": "f1",
        "sensitivity": "recall",
        "specificity": specificity_scorer,
    }

    rows: list[dict[str, Any]] = []
    for fs_name in FEATURE_SETS:
        X, y, _ = split_features_target(df, feature_set=fs_name)
        for model_name, estimator in get_base_models(random_state=random_state).items():
            pipe = build_model_pipeline(estimator, feature_set=fs_name)
            scores = cross_validate(
                pipe,
                X,
                y,
                cv=cv,
                scoring=scoring,
                n_jobs=1 if model_name == "HistGradientBoosting" else 4,
            )
            rows.append(
                {
                    "feature_set": fs_name,
                    "n_features": X.shape[1],
                    "model": model_name,
                    "roc_auc_mean": float(scores["test_roc_auc"].mean()),
                    "roc_auc_std": float(scores["test_roc_auc"].std()),
                    "pr_auc_mean": float(scores["test_pr_auc"].mean()),
                    "pr_auc_std": float(scores["test_pr_auc"].std()),
                    "accuracy_mean": float(scores["test_accuracy"].mean()),
                    "f1_mean": float(scores["test_f1"].mean()),
                    "sensitivity_mean": float(scores["test_sensitivity"].mean()),
                    "specificity_mean": float(scores["test_specificity"].mean()),
                }
            )

    return (
        pd.DataFrame(rows)
        .sort_values(by=["feature_set", "roc_auc_mean"], ascending=[True, False])
        .reset_index(drop=True)
    )


def get_tuning_specs(random_state: int = RANDOM_STATE) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return focused hyperparameter grids for the 4 core model families."""
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            {
                "classifier__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        # Use probability=False during GridSearchCV (roc_auc uses decision_function directly),
        # then refit winning hyperparameters with probability=True for calibrated probabilities.
        "SVM_RBF": (
            SVC(kernel="rbf", probability=False, random_state=random_state),
            {
                "classifier__C": [0.25, 0.5, 1.0, 2.0, 5.0],
                "classifier__gamma": ["scale", 0.02, 0.05, 0.1],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=random_state, n_jobs=1),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [6, 10, None],
                "classifier__min_samples_leaf": [2, 5, 10],
                "classifier__max_features": ["sqrt", 0.5],
            },
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=random_state),
            {
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [3, 5],
                "classifier__min_samples_leaf": [15, 30],
                "classifier__l2_regularization": [0.5, 2.0],
            },
        ),
    }


@dataclass
class TunedModelResult:
    name: str
    best_estimator: Pipeline
    best_params: dict[str, Any]
    cv_roc_auc: float
    who_threshold: float
    oof_sensitivity_at_who: float
    oof_specificity_at_who: float


def find_who_tpp_threshold(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_sensitivity: float = 0.90,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[float, float, float]:
    """Select the highest probability threshold achieving target sensitivity on OOF train folds.

    Aligns with the WHO Target Product Profile (TPP) for a TB triage test:
    minimum Sensitivity >= 90% and minimum Specificity >= 70%.
    Threshold is tuned strictly on training data (out-of-fold) to prevent test leakage.
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    oof_probs = cross_val_predict(
        estimator,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    y_arr = np.asarray(y_train)
    thresholds = np.linspace(0.05, 0.90, 171)
    best_thr = 0.50
    best_sens = 0.0
    best_spec = -1.0

    for thr in thresholds:
        preds = (oof_probs >= thr).astype(int)
        tp = ((preds == 1) & (y_arr == 1)).sum()
        fn = ((preds == 0) & (y_arr == 1)).sum()
        tn = ((preds == 0) & (y_arr == 0)).sum()
        fp = ((preds == 1) & (y_arr == 0)).sum()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        if sens >= target_sensitivity and spec >= best_spec:
            best_thr = float(thr)
            best_sens = float(sens)
            best_spec = float(spec)

    return best_thr, best_sens, best_spec


def tune_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_set: str = "clinical_triage",
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, TunedModelResult]:
    """Run leak-free Stratified GridSearchCV + OOF WHO threshold tuning on training split only."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    results: dict[str, TunedModelResult] = {}

    for name, (base_est, param_grid) in get_tuning_specs(random_state=random_state).items():
        print(f"      -> Tuning {name}...", flush=True)
        pipe = build_model_pipeline(base_est, feature_set=feature_set)
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=1 if name == "HistGradientBoosting" else 4,
            refit=True,
        )
        search.fit(X_train, y_train)
        clean_params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}

        if name == "SVM_RBF":
            # Refit winning SVC with probability=True (Platt scaling) for calibrated probabilities
            best_pipe = build_model_pipeline(
                SVC(kernel="rbf", probability=True, random_state=random_state, **clean_params),
                feature_set=feature_set,
            )
            best_pipe.fit(X_train, y_train)
        else:
            best_pipe = search.best_estimator_

        who_thr, oof_sens, oof_spec = find_who_tpp_threshold(
            estimator=best_pipe,
            X_train=X_train,
            y_train=y_train,
            target_sensitivity=0.90,
            cv_splits=cv_splits,
            random_state=random_state,
        )
        print(
            f"         Done {name}: CV AUC={search.best_score_:.4f}, "
            f"WHO thr={who_thr:.2f} (OOF Sens={oof_sens:.2f}, Spec={oof_spec:.2f})",
            flush=True,
        )

        results[name] = TunedModelResult(
            name=name,
            best_estimator=best_pipe,
            best_params=clean_params,
            cv_roc_auc=float(search.best_score_),
            who_threshold=who_thr,
            oof_sensitivity_at_who=oof_sens,
            oof_specificity_at_who=oof_spec,
        )

    return results
