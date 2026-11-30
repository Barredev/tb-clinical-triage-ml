"""End-to-end reproducible CLI pipeline for clinical TB triage classification.

Usage:
    python -m src.train_pipeline

Outputs:
    - data/processed/tb_clinical_triage.csv
    - reports/metrics/*.csv and reports/metrics/summary.json
    - reports/figures/*.png

Note: By design, no binary model artifacts (.joblib/.pkl) are saved to disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import PROJECT_ROOT, build_processed_dataset, split_features_target
from src.evaluation import (
    compute_classification_metrics,
    compute_logistic_odds_ratios,
    compute_permutation_feature_importance,
    run_leave_one_country_out,
    run_subgroup_analysis,
)
from src.modeling import RANDOM_STATE, run_ablation_benchmark, tune_models
from src.visualization import (
    plot_ablation_cv_benchmark,
    plot_confusion_and_calibration,
    plot_eda_clinical_profile,
    plot_explainability,
    plot_holdout_roc_pr,
    plot_loco_external_validation,
)

METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def run_full_pipeline() -> dict:
    """Execute the full clinical ML workflow and save reproducible metrics & figures."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/7] Building clean, leak-free clinical dataset from raw PLOS ONE source...")
    df = build_processed_dataset()
    print(f"      Saved {len(df)} patient records (TB+: {df['tb_status'].sum()}, Non-TB: {(df['tb_status']==0).sum()}).")

    print("[2/7] Generating clinical cohort EDA figure...")
    plot_eda_clinical_profile(df, FIGURES_DIR / "01_eda_clinical_profile.png")

    print("[3/7] Running Repeated 5-Fold Stratified CV ablation benchmark (3 feature sets × 6 models)...")
    ablation_df = run_ablation_benchmark(df, n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    ablation_df.to_csv(METRICS_DIR / "ablation_cv_benchmark.csv", index=False)
    plot_ablation_cv_benchmark(ablation_df, FIGURES_DIR / "02_ablation_and_cv_benchmark.png")

    print("[4/7] Splitting 80/20 stratified train/test and running GridSearchCV + WHO TPP threshold tuning...")
    X, y, meta = split_features_target(df, feature_set="clinical_triage")
    X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
        X,
        y,
        meta,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    tuned_results = tune_models(X_train, y_train, feature_set="clinical_triage", cv_splits=5, random_state=RANDOM_STATE)

    holdout_rows = []
    who_rows = []
    model_probs: dict[str, any] = {}
    for name, res in tuned_results.items():
        probs = res.best_estimator.predict_proba(X_test)[:, 1]
        model_probs[name] = probs

        m_def = compute_classification_metrics(y_test, probs, threshold=0.50)
        m_who = compute_classification_metrics(y_test, probs, threshold=res.who_threshold)

        holdout_rows.append(
            {
                "model": name,
                "cv_roc_auc": round(res.cv_roc_auc, 4),
                **m_def,
                "best_params": json.dumps(res.best_params),
            }
        )
        who_rows.append(
            {
                "model": name,
                "oof_train_sens": round(res.oof_sensitivity_at_who, 4),
                "oof_train_spec": round(res.oof_specificity_at_who, 4),
                **m_who,
            }
        )

    holdout_df = pd.DataFrame(holdout_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    who_df = pd.DataFrame(who_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    holdout_df.to_csv(METRICS_DIR / "holdout_test_metrics.csv", index=False)
    who_df.to_csv(METRICS_DIR / "who_tpp_threshold_metrics.csv", index=False)

    # Select best model strictly by training CV ROC-AUC (no test-set peeking!).
    best_model_name = max(tuned_results, key=lambda k: tuned_results[k].cv_roc_auc)
    best_res = tuned_results[best_model_name]
    print(
        f"      Selected best model (by Train CV AUC): {best_model_name} "
        f"(Train CV AUC={best_res.cv_roc_auc:.4f}, Holdout Test AUC={holdout_df.loc[holdout_df['model']==best_model_name, 'roc_auc'].iloc[0]:.4f})"
    )

    plot_holdout_roc_pr(
        y_test=y_test,
        model_probs=model_probs,
        best_model_name=best_model_name,
        who_threshold=best_res.who_threshold,
        out_path=FIGURES_DIR / "03_holdout_roc_pr_curves.png",
    )
    plot_confusion_and_calibration(
        y_test=y_test,
        model_probs=model_probs,
        best_model_name=best_model_name,
        who_threshold=best_res.who_threshold,
        out_path=FIGURES_DIR / "04_confusion_and_calibration.png",
    )

    print("[5/7] Running Leave-One-Country-Out (LOCO) geographic external validation...")
    tuned_estimators = {k: v.best_estimator for k, v in tuned_results.items()}
    loco_df = run_leave_one_country_out(df, estimators=tuned_estimators, feature_set="clinical_triage")
    loco_df.to_csv(METRICS_DIR / "loco_external_validation.csv", index=False)
    plot_loco_external_validation(loco_df, FIGURES_DIR / "05_external_validation_loco.png")

    print("[6/7] Running clinical subgroup audits (Smear+/-, HIV, Sex) & explainability...")
    subgroup_def = run_subgroup_analysis(
        y_test, model_probs[best_model_name], X_test, meta_test, threshold=0.50
    )
    subgroup_who = run_subgroup_analysis(
        y_test, model_probs[best_model_name], X_test, meta_test, threshold=best_res.who_threshold
    )
    subgroup_def["operating_point"] = "Default (0.50)"
    subgroup_who["operating_point"] = f"WHO Triage ({best_res.who_threshold:.2f})"
    subgroup_df = pd.concat([subgroup_def, subgroup_who], ignore_index=True)
    subgroup_df.to_csv(METRICS_DIR / "subgroup_audit.csv", index=False)

    perm_df = compute_permutation_feature_importance(
        best_res.best_estimator, X_test, y_test, n_repeats=25, random_state=RANDOM_STATE
    )
    perm_df.to_csv(METRICS_DIR / "permutation_importance.csv", index=False)

    or_df = compute_logistic_odds_ratios(X_train, y_train, n_bootstrap=200, random_state=RANDOM_STATE)
    or_df.to_csv(METRICS_DIR / "logistic_odds_ratios.csv", index=False)

    plot_explainability(
        perm_df=perm_df,
        or_df=or_df,
        best_model_name=best_model_name,
        out_path=FIGURES_DIR / "06_explainability_importance_or.png",
    )

    print("[7/7] Writing consolidated summary report (reports/metrics/summary.json)...")
    loco_means = loco_df.groupby("model")["roc_auc"].mean().round(4).to_dict()
    summary = {
        "dataset": {
            "source_doi": "10.1371/journal.pone.0254002",
            "license": "CC BY 4.0",
            "n_patients": int(len(df)),
            "n_tb_positive": int(df["tb_status"].sum()),
            "n_tb_negative": int((df["tb_status"] == 0).sum()),
            "countries": df["country"].value_counts().to_dict(),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
        },
        "selected_best_model": {
            "name": best_model_name,
            "selection_criterion": "5-Fold Stratified Train CV ROC-AUC (no test peeking)",
            "best_params": best_res.best_params,
            "train_cv_roc_auc": round(best_res.cv_roc_auc, 4),
            "holdout_default_050": compute_classification_metrics(
                y_test, model_probs[best_model_name], threshold=0.50
            ),
            "holdout_who_triage": compute_classification_metrics(
                y_test, model_probs[best_model_name], threshold=best_res.who_threshold
            ),
            "mean_loco_roc_auc": loco_means[best_model_name],
        },
        "mean_loco_roc_auc_by_model": loco_means,
    }
    with open(METRICS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Done! All metrics & figures saved to reports/.")
    return summary


if __name__ == "__main__":
    run_full_pipeline()
