"""Publication-quality visualization generators for clinical TB triage ML experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
PALETTE = {
    "non_tb": "#2b6cb0",
    "tb": "#c53030",
    "accent": "#2f855a",
    "muted": "#718096",
}


def plot_eda_clinical_profile(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: 3-panel clinical cohort EDA (microbiology, CRP distribution, symptom prevalence)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    fig.suptitle(
        "Clinical Cohort Overview — Presumptive Pulmonary TB (n = 765, 5 Countries)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Microbiology breakdown
    order = ["S+C+", "S-C+", "NonTB", "NonTB_NonLTBI"]
    labels = ["TB: Smear+\nCulture+", "TB: Smear-\nCulture+", "Non-TB\n(Other Resp.)", "Non-TB\n(Non-LTBI)"]
    counts = [int((df["microbiology_category"] == k).sum()) for k in order]
    colors = [PALETTE["tb"], "#ed8936", PALETTE["non_tb"], "#63b3ed"]
    bars = axes[0].bar(labels, counts, color=colors, edgecolor="black", alpha=0.9)
    axes[0].set_title("A. Microbiologically Confirmed Categories", fontweight="bold")
    axes[0].set_ylabel("Number of Patients")
    axes[0].set_ylim(0, max(counts) * 1.18)
    for bar, val in zip(bars, counts):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 6,
            f"{val}\n({val / len(df) * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # Panel B: Log-CRP distribution by TB Status
    df_plot = df.copy()
    df_plot["log_crp"] = np.log1p(df_plot["crp_mg_l"])
    df_plot["Diagnosis"] = df_plot["tb_status"].map({0: "Non-TB (n=374)", 1: "Confirmed TB (n=391)"})
    sns.violinplot(
        data=df_plot,
        x="Diagnosis",
        y="log_crp",
        hue="Diagnosis",
        palette={"Non-TB (n=374)": PALETTE["non_tb"], "Confirmed TB (n=391)": PALETTE["tb"]},
        legend=False,
        inner="quartile",
        ax=axes[1],
    )
    med0 = df.loc[df["tb_status"] == 0, "crp_mg_l"].median()
    med1 = df.loc[df["tb_status"] == 1, "crp_mg_l"].median()
    axes[1].set_title(
        f"B. Serum CRP Biomarker (Median: {med0:.1f} vs {med1:.1f} mg/L)",
        fontweight="bold",
    )
    axes[1].set_xlabel("")
    axes[1].set_ylabel("log(1 + CRP [mg/L])")

    # Panel C: Symptom prevalence TB vs Non-TB
    symp_cols = [
        ("hemoptysis", "Hemoptysis"),
        ("weight_loss", "Weight Loss"),
        ("night_sweats", "Night Sweats"),
        ("fever", "Fever"),
        ("malaise", "Malaise"),
        ("chest_pain", "Chest Pain"),
        ("dyspnea", "Dyspnea"),
        ("sputum_production", "Sputum Prod."),
        ("lymphadenopathy", "Lymphadenopathy"),
    ]
    rows = []
    for col, lbl in symp_cols:
        p0 = df.loc[df["tb_status"] == 0, col].mean() * 100
        p1 = df.loc[df["tb_status"] == 1, col].mean() * 100
        rows.append({"Symptom": lbl, "Non-TB": p0, "Confirmed TB": p1, "diff": p1 - p0})
    symp_df = pd.DataFrame(rows).sort_values("diff", ascending=True)
    y_pos = np.arange(len(symp_df))
    h = 0.36
    axes[2].barh(y_pos - h / 2, symp_df["Non-TB"], height=h, color=PALETTE["non_tb"], label="Non-TB")
    axes[2].barh(y_pos + h / 2, symp_df["Confirmed TB"], height=h, color=PALETTE["tb"], label="Confirmed TB")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(symp_df["Symptom"])
    axes[2].set_xlabel("Prevalence (%)")
    axes[2].set_xlim(0, 105)
    axes[2].set_title("C. Clinical Symptom Prevalence by Diagnosis", fontweight="bold")
    axes[2].legend(loc="lower right", frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_cv_benchmark(ablation_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: Repeated 5-Fold CV ROC-AUC comparison across 3 feature sets and 6 models."""
    label_map = {
        "crp_only": "1. CRP Biomarker Only (1 feat)",
        "symptoms_history": "2. Symptoms + History Only (15 feat)",
        "clinical_triage": "3. Primary Triage: Symptoms + History + CRP (16 feat)",
    }
    df_p = ablation_df.copy()
    df_p["Feature Set"] = df_p["feature_set"].map(label_map)

    model_order = (
        df_p[df_p["feature_set"] == "clinical_triage"]
        .sort_values("roc_auc_mean", ascending=False)["model"]
        .tolist()
    )
    fs_order = [label_map["crp_only"], label_map["symptoms_history"], label_map["clinical_triage"]]
    colors = ["#a0aec0", "#4299e1", "#2f855a"]

    fig, ax = plt.subplots(figsize=(12, 5.8))
    x = np.arange(len(model_order))
    width = 0.26

    for i, (fs_lbl, col) in enumerate(zip(fs_order, colors)):
        sub = df_p[df_p["Feature Set"] == fs_lbl].set_index("model").loc[model_order]
        bars = ax.bar(
            x + (i - 1) * width,
            sub["roc_auc_mean"],
            yerr=sub["roc_auc_std"],
            width=width,
            label=fs_lbl,
            color=col,
            capsize=3,
            edgecolor="black",
            linewidth=0.6,
            alpha=0.92,
        )
        for bar, mean_v, std_v in zip(bars, sub["roc_auc_mean"], sub["roc_auc_std"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean_v + std_v + 0.008,
                f"{mean_v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(model_order, fontweight="bold")
    ax.set_ylim(0.55, 0.98)
    ax.set_ylabel("ROC-AUC (3×5 Repeated Stratified CV)")
    ax.set_title(
        "Feature Ablation & Multi-Model Cross-Validation Benchmark (No Data Leakage)",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_holdout_roc_pr(
    y_test: pd.Series,
    model_probs: dict[str, np.ndarray],
    best_model_name: str,
    who_threshold: float,
    out_path: Path,
) -> None:
    """Figure 3: Holdout Test ROC Curves (with WHO TPP zone) and Precision-Recall Curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    y_arr = np.asarray(y_test, dtype=int)
    colors = ["#2b6cb0", "#c53030", "#2f855a", "#805ad5"]

    # Panel A: ROC Curves
    for (name, prob), color in zip(model_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_arr, prob)
        auc_v = roc_auc_score(y_arr, prob)
        lw = 2.8 if name == best_model_name else 1.8
        axes[0].plot(fpr, tpr, color=color, lw=lw, label=f"{name} (AUC = {auc_v:.3f})")

    # Mark WHO TPP target region (Sensitivity >= 0.90, Specificity >= 0.70 -> FPR <= 0.30)
    axes[0].axvspan(0.0, 0.30, ymin=0.90 / 1.03, ymax=1.0, color="#c6f6d5", alpha=0.45, label="WHO TPP Target Zone\n(Sens ≥ 90%, Spec ≥ 70%)")
    axes[0].axhline(0.90, color="#2f855a", linestyle=":", lw=1.2)
    axes[0].axvline(0.30, color="#2f855a", linestyle=":", lw=1.2)

    # Mark best model WHO operating point
    best_prob = model_probs[best_model_name]
    best_pred_who = (best_prob >= who_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, best_pred_who).ravel()
    op_tpr = tp / (tp + fn)
    op_fpr = fp / (fp + tn)
    axes[0].scatter(
        [op_fpr],
        [op_tpr],
        s=110,
        color="black",
        zorder=5,
        marker="D",
        label=f"{best_model_name} @ WHO thr={who_threshold:.2f}\n(Sens={op_tpr:.2f}, Spec={1 - op_fpr:.2f})",
    )

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, lw=1.2)
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(0.0, 1.03)
    axes[0].set_xlabel("False Positive Rate (1 − Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].set_title("A. Holdout Test ROC Curves & WHO Triage Target", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel B: Precision-Recall Curves
    for (name, prob), color in zip(model_probs.items(), colors):
        prec, rec, _ = precision_recall_curve(y_arr, prob)
        ap = average_precision_score(y_arr, prob)
        lw = 2.8 if name == best_model_name else 1.8
        axes[1].plot(rec, prec, color=color, lw=lw, label=f"{name} (AP = {ap:.3f})")

    baseline_prev = y_arr.mean()
    axes[1].axhline(baseline_prev, color="gray", linestyle="--", lw=1.2, label=f"Prevalence Baseline ({baseline_prev:.2f})")
    axes[1].set_xlim(0.0, 1.02)
    axes[1].set_ylim(0.4, 1.03)
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].set_title("B. Holdout Test Precision–Recall Curves", fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=9, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_and_calibration(
    y_test: pd.Series,
    model_probs: dict[str, np.ndarray],
    best_model_name: str,
    who_threshold: float,
    out_path: Path,
) -> None:
    """Figure 4: Confusion matrices (Default 0.50 vs WHO Triage threshold) + Calibration Curve."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    y_arr = np.asarray(y_test, dtype=int)
    best_prob = model_probs[best_model_name]

    # Panel A: Default threshold 0.50
    cm_def = confusion_matrix(y_arr, (best_prob >= 0.50).astype(int))
    sns.heatmap(
        cm_def,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
        xticklabels=["Pred: Non-TB", "Pred: TB"],
        yticklabels=["Actual: Non-TB", "Actual: TB"],
        ax=axes[0],
    )
    sens_d = cm_def[1, 1] / (cm_def[1, 0] + cm_def[1, 1])
    spec_d = cm_def[0, 0] / (cm_def[0, 0] + cm_def[0, 1])
    axes[0].set_title(
        f"A. {best_model_name} (Threshold = 0.50)\nSens = {sens_d:.1%}, Spec = {spec_d:.1%}",
        fontweight="bold",
    )

    # Panel B: WHO Triage threshold
    cm_who = confusion_matrix(y_arr, (best_prob >= who_threshold).astype(int))
    sns.heatmap(
        cm_who,
        annot=True,
        fmt="d",
        cmap="Greens",
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
        xticklabels=["Pred: Non-TB", "Pred: TB"],
        yticklabels=["Actual: Non-TB", "Actual: TB"],
        ax=axes[1],
    )
    sens_w = cm_who[1, 1] / (cm_who[1, 0] + cm_who[1, 1])
    spec_w = cm_who[0, 0] / (cm_who[0, 0] + cm_who[0, 1])
    axes[1].set_title(
        f"B. {best_model_name} (WHO Triage thr = {who_threshold:.2f})\nSens = {sens_w:.1%}, Spec = {spec_w:.1%}",
        fontweight="bold",
    )

    # Panel C: Calibration Curves
    colors = ["#2b6cb0", "#c53030", "#2f855a", "#805ad5"]
    for (name, prob), color in zip(model_probs.items(), colors):
        frac_pos, mean_pred = calibration_curve(y_arr, prob, n_bins=8, strategy="quantile")
        brier = brier_score_loss(y_arr, prob)
        lw = 2.5 if name == best_model_name else 1.5
        axes[2].plot(mean_pred, frac_pos, "o-", color=color, lw=lw, label=f"{name} (Brier={brier:.3f})")
    axes[2].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Fraction of TB Positives")
    axes[2].set_title("C. Probability Calibration (Holdout Test)", fontweight="bold")
    axes[2].legend(loc="lower right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_loco_external_validation(loco_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 5: Leave-One-Country-Out geographic generalizability heatmap/bar comparison."""
    pivot = loco_df.pivot(index="held_out_country", columns="model", values="roc_auc")
    country_n = loco_df.groupby("held_out_country")["n_patients"].first()
    country_order = pivot.mean(axis=1).sort_values(ascending=False).index.tolist()
    pivot = pivot.loc[country_order]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Grouped bar chart per country
    pivot.plot(kind="bar", ax=axes[0], width=0.75, edgecolor="black", linewidth=0.5, colormap="Set2")
    axes[0].axhline(0.75, color="gray", linestyle="--", lw=1.2, label="AUC = 0.75 reference")
    axes[0].set_ylim(0.45, 1.0)
    axes[0].set_ylabel("External Validation ROC-AUC")
    axes[0].set_xlabel("")
    axes[0].set_xticklabels(
        [f"{c}\n(n={int(country_n[c])})" for c in country_order],
        rotation=0,
        fontweight="bold",
    )
    axes[0].set_title("A. Leave-One-Country-Out (LOCO) ROC-AUC by Country", fontweight="bold")
    axes[0].legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel B: Heatmap of LOCO AUC
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.50,
        vmax=0.92,
        linewidths=0.6,
        ax=axes[1],
    )
    axes[1].set_title("B. Geographic Generalization Matrix (ROC-AUC)", fontweight="bold")
    axes[1].set_xlabel("Model")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="y", rotation=0)
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_explainability(
    perm_df: pd.DataFrame,
    or_df: pd.DataFrame,
    best_model_name: str,
    out_path: Path,
) -> None:
    """Figure 6: Permutation Importance (holdout test) + Adjusted Odds Ratios Forest Plot."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))

    # Panel A: Top 12 Permutation Feature Importance
    top_perm = perm_df.head(12).iloc[::-1]
    axes[0].barh(
        top_perm["feature"],
        top_perm["importance_mean"],
        xerr=top_perm["importance_std"],
        color="#2b6cb0",
        edgecolor="black",
        linewidth=0.5,
        capsize=3,
        alpha=0.9,
    )
    axes[0].axvline(0.0, color="black", lw=0.9, linestyle="--")
    axes[0].set_xlabel("Mean ROC-AUC Drop When Feature Permuted (25 repeats)")
    axes[0].set_title(f"A. Permutation Importance — {best_model_name} (Holdout Test)", fontweight="bold")

    # Panel B: Adjusted Odds Ratios (top impactful features, excluding rare Unknown categories)
    or_clean = or_df[~or_df["feature"].str.contains("Unknown", case=False)].copy()
    or_clean["abs_log"] = or_clean["log_odds"].abs()
    or_top = or_clean.sort_values("abs_log", ascending=False).head(12).sort_values("odds_ratio", ascending=True)

    y_pos = np.arange(len(or_top))
    colors = [PALETTE["tb"] if v > 1.0 else PALETTE["non_tb"] for v in or_top["odds_ratio"]]
    xerr_low = np.clip(or_top["odds_ratio"] - or_top["ci_lower_95"], 0, None)
    xerr_high = np.clip(or_top["ci_upper_95"] - or_top["odds_ratio"], 0, None)

    axes[1].errorbar(
        or_top["odds_ratio"],
        y_pos,
        xerr=[xerr_low, xerr_high],
        fmt="o",
        color="black",
        ecolor="#4a5568",
        elinewidth=1.4,
        capsize=3,
        markersize=0,
    )
    axes[1].scatter(or_top["odds_ratio"], y_pos, c=colors, s=65, zorder=4, edgecolor="black")
    axes[1].axvline(1.0, color="black", linestyle="--", lw=1.0)
    axes[1].set_xscale("log")
    ticks = [0.25, 0.5, 1.0, 2.0, 4.0, 6.0]
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels([f"{t:g}×" for t in ticks])
    axes[1].minorticks_off()
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(or_top["feature"])
    axes[1].set_xlabel("Adjusted Odds Ratio (95% Bootstrap CI, log scale)")
    axes[1].set_title("B. Clinical Risk Factors — Adjusted Odds Ratios (LogReg)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
