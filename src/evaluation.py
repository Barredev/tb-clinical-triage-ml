"""Clinical evaluation metrics, external geographic validation (LOCO), subgroup audits, and explainability."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline

from src.data_loader import split_features_target
from src.preprocessing import build_preprocessor


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float | int]:
    """Compute comprehensive binary clinical classification & calibration metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_arr, prob)) if len(np.unique(y_arr)) == 2 else float("nan")
    pr_auc = float(average_precision_score(y_arr, prob)) if len(np.unique(y_arr)) == 2 else float("nan")

    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
        "f1_score": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        "sensitivity_recall": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "ppv_precision": round(float(ppv), 4),
        "npv": round(float(npv), 4),
        "brier_score": round(float(brier_score_loss(y_arr, prob)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "n_samples": int(len(y_arr)),
    }


def run_leave_one_country_out(
    df: pd.DataFrame,
    estimators: dict[str, Pipeline],
    feature_set: str = "clinical_triage",
) -> pd.DataFrame:
    """Evaluate geographic generalizability via Leave-One-Country-Out (LOCO) validation.

    Each model is trained on 4 countries and evaluated on the completely unseen 5th country.
    """
    X, y, meta = split_features_target(df, feature_set=feature_set)
    groups = meta["country"].values
    logo = LeaveOneGroupOut()

    rows: list[dict[str, Any]] = []
    for model_name, pipe in estimators.items():
        for train_idx, test_idx in logo.split(X, y, groups=groups):
            country = str(groups[test_idx[0]])
            model = clone(pipe)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            probs = model.predict_proba(X.iloc[test_idx])[:, 1]
            metrics = compute_classification_metrics(y.iloc[test_idx], probs, threshold=0.50)
            rows.append(
                {
                    "model": model_name,
                    "held_out_country": country,
                    "n_patients": metrics["n_samples"],
                    "tb_prevalence": round(float(y.iloc[test_idx].mean()), 4),
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"],
                    "accuracy": metrics["accuracy"],
                    "sensitivity": metrics["sensitivity_recall"],
                    "specificity": metrics["specificity"],
                    "brier_score": metrics["brier_score"],
                }
            )

    return pd.DataFrame(rows).sort_values(["model", "held_out_country"]).reset_index(drop=True)


def run_subgroup_analysis(
    y_true: pd.Series,
    y_prob: np.ndarray,
    X_test: pd.DataFrame,
    meta_test: pd.DataFrame,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Audit clinical performance across microbiology, HIV, and sex subgroups on holdout test set."""
    y_arr = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)

    rows: list[dict[str, Any]] = []

    # 1. Microbiology TB subtype sensitivity (Smear-Positive S+C+ vs Smear-Negative S-C+)
    for cat in ["S+C+", "S-C+"]:
        mask = (meta_test["microbiology_category"].values == cat)
        if mask.sum() > 0:
            rows.append(
                {
                    "subgroup_type": "TB Microbiology Subtype (Sensitivity Only)",
                    "subgroup": f"Smear+ Culture+ (S+C+)" if cat == "S+C+" else "Smear- Culture+ (S-C+)",
                    "n_samples": int(mask.sum()),
                    "tb_cases": int(y_arr[mask].sum()),
                    "roc_auc": float("nan"),
                    "sensitivity": round(float(recall_score(y_arr[mask], y_pred[mask], zero_division=0)), 4),
                    "specificity": float("nan"),
                    "accuracy": round(float(accuracy_score(y_arr[mask], y_pred[mask])), 4),
                }
            )

    # 2. HIV status subgroups
    for status in ["Negative", "Positive"]:
        mask = (X_test["hiv_status"].values == status)
        if mask.sum() >= 5:
            m = compute_classification_metrics(y_arr[mask], prob[mask], threshold=threshold)
            rows.append(
                {
                    "subgroup_type": "HIV Status",
                    "subgroup": f"HIV {status}",
                    "n_samples": m["n_samples"],
                    "tb_cases": int(y_arr[mask].sum()),
                    "roc_auc": m["roc_auc"],
                    "sensitivity": m["sensitivity_recall"],
                    "specificity": m["specificity"],
                    "accuracy": m["accuracy"],
                }
            )

    # 3. Sex subgroups
    for sex_val, label in [(0, "Male"), (1, "Female")]:
        mask = (X_test["sex_female"].values == sex_val)
        if mask.sum() >= 5:
            m = compute_classification_metrics(y_arr[mask], prob[mask], threshold=threshold)
            rows.append(
                {
                    "subgroup_type": "Sex",
                    "subgroup": label,
                    "n_samples": m["n_samples"],
                    "tb_cases": int(y_arr[mask].sum()),
                    "roc_auc": m["roc_auc"],
                    "sensitivity": m["sensitivity_recall"],
                    "specificity": m["specificity"],
                    "accuracy": m["accuracy"],
                }
            )

    return pd.DataFrame(rows)


def compute_permutation_feature_importance(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 25,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute model-agnostic permutation importance (ROC-AUC drop) on raw holdout features."""
    perm = permutation_importance(
        estimator,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    return (
        pd.DataFrame(
            {
                "feature": list(X_test.columns),
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def compute_logistic_odds_ratios(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_bootstrap: int = 200,
    random_state: int = 42,
) -> pd.DataFrame:
    """Estimate clinical Adjusted Odds Ratios (aOR) with 95% bootstrap CIs via Logistic Regression."""
    pre = build_preprocessor(feature_set="clinical_triage")
    X_tr = pre.fit_transform(X_train)
    feature_names = list(pre.named_steps["column_transform"].get_feature_names_out())

    clf = LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)
    clf.fit(X_tr, y_train)
    point_coefs = clf.coef_[0]

    rng = np.random.default_rng(random_state)
    n = len(y_train)
    y_arr = np.asarray(y_train)
    boot_coefs = np.zeros((n_bootstrap, len(feature_names)))

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_arr[idx])) < 2:
            boot_coefs[i] = point_coefs
            continue
        b_clf = LogisticRegression(C=0.5, max_iter=1000, random_state=random_state + i)
        b_clf.fit(X_tr[idx], y_arr[idx])
        boot_coefs[i] = b_clf.coef_[0]

    ci_low = np.percentile(boot_coefs, 2.5, axis=0)
    ci_high = np.percentile(boot_coefs, 97.5, axis=0)

    df_or = pd.DataFrame(
        {
            "feature": feature_names,
            "log_odds": np.round(point_coefs, 4),
            "odds_ratio": np.round(np.exp(point_coefs), 4),
            "ci_lower_95": np.round(np.exp(ci_low), 4),
            "ci_upper_95": np.round(np.exp(ci_high), 4),
        }
    )
    return df_or.sort_values("odds_ratio", ascending=False).reset_index(drop=True)
