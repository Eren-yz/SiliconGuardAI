"""Stage 2A held-out figures: PR/ROC, confusion, risk budgets, importance."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from . import config

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "font.size": 9})


def plot_pr_roc(y_true: np.ndarray, curves: dict, target_path) -> None:
    y_true = np.asarray(y_true)
    prevalence = float((y_true == config.FAIL_LABEL).mean())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    for name, scores in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, scores)
        axes[0].plot(
            recall, precision, lw=1.4,
            label=f"{name} (AP {average_precision_score(y_true, scores):.3f})",
        )
        fpr, tpr, _ = roc_curve(y_true, scores)
        axes[1].plot(
            fpr, tpr, lw=1.4,
            label=f"{name} (AUC {roc_auc_score(y_true, scores):.3f})",
        )

    axes[0].axhline(prevalence, ls="--", color="#c00000", lw=1,
                    label=f"prevalence ({prevalence:.3f})")
    axes[0].set_xlabel("Recall (failures)")
    axes[0].set_ylabel("Precision (failures)")
    axes[0].set_title("Held-out precision-recall")
    axes[0].legend(loc="lower left", fontsize=6.5, framealpha=0.9)

    axes[1].plot([0, 1], [0, 1], ls=":", color="#666666", lw=1)
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].set_title("Held-out ROC")
    axes[1].legend(loc="lower right", fontsize=6.5, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(target_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(metrics: dict, target_path) -> None:
    names = list(metrics)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6))
    for ax, name in zip(axes.ravel(), names):
        record = metrics[name]
        matrix = np.array([[record["tn"], record["fp"]], [record["fn"], record["tp"]]])
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["pred pass", "pred fail"],
            yticklabels=["true pass", "true fail"],
            annot_kws={"size": 11},
        )
        ax.set_title(f"{name}\n(threshold 0.5)", fontsize=8)
    fig.suptitle("Held-out confusion matrices")
    fig.tight_layout()
    fig.savefig(target_path, bbox_inches="tight")
    plt.close(fig)


def plot_risk_budget(budget_frame: pd.DataFrame, capture: pd.DataFrame, target_path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(capture["fraction_inspected"], capture["coverage"],
                 color="#1f4e79", lw=1.6, label="Random Forest ranking")
    axes[0].plot([0, 1], [0, 1], ls=":", color="#666666", lw=1, label="random inspection")
    axes[0].scatter(budget_frame["records_inspected"] / 313,
                    budget_frame["failure_coverage"], color="#c00000", zorder=3, s=28)
    for row in budget_frame.itertuples():
        axes[0].annotate(f"{row.budget_pct}%", (row.records_inspected / 313,
                         row.failure_coverage), textcoords="offset points",
                         xytext=(4, 4), fontsize=7, color="#c00000")
    axes[0].set_xlabel("Fraction of held-out records inspected")
    axes[0].set_ylabel("Share of the 17 failures found")
    axes[0].set_title("Risk-ranking capture")
    axes[0].legend(loc="lower right", fontsize=7)

    bars = axes[1].bar(budget_frame["budget_pct"].astype(str) + "%",
                       budget_frame["lift"], color="#2e75b6")
    for bar, value in zip(bars, budget_frame["lift"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.05, f"{value:.2f}x",
                     ha="center", va="bottom", fontsize=8)
    axes[1].axhline(1.0, ls="--", color="#c00000", lw=1)
    axes[1].set_xlabel("Inspection budget")
    axes[1].set_ylabel("Lift over random inspection")
    axes[1].set_title("Lift at fixed budgets")

    fig.tight_layout()
    fig.savefig(target_path, bbox_inches="tight")
    plt.close(fig)


def plot_cv_vs_test(cv_frame: pd.DataFrame, target_path) -> None:
    frame = cv_frame[cv_frame["metric"] == "average_precision"].copy()
    frame = frame.sort_values("test_value", ascending=True)
    positions = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.barh(positions - 0.2, frame["cv_mean"], height=0.36, color="#8faadc",
            label="Stage 1 5-fold CV (training partition)")
    ax.errorbar(frame["cv_mean"], positions - 0.2, xerr=frame["cv_std"],
                fmt="none", ecolor="#12395f", elinewidth=1, capsize=2)
    ax.barh(positions + 0.2, frame["test_value"], height=0.36, color="#c00000",
            label="Stage 2A held-out (313 records)")
    ax.set_yticks(positions)
    ax.set_yticklabels(frame["model"], fontsize=7.5)
    ax.set_xlabel("Average Precision")
    ax.set_title("Random CV versus chronological held-out")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(target_path, bbox_inches="tight")
    plt.close(fig)


def plot_rf_importance(top_features: list[dict], target_path) -> None:
    frame = pd.DataFrame(top_features).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.barh(frame["feature_id"], frame["importance"], color="#2e75b6")
    ax.set_xlabel("Mean decrease in impurity (Random Forest)")
    ax.set_title("Top-20 anonymous feature importances")
    fig.tight_layout()
    fig.savefig(target_path, bbox_inches="tight")
    plt.close(fig)
