"""Essential Stage 1 figures (missingness, class balance, model comparison)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "font.size": 9})


def plot_missingness(features: pd.DataFrame, target_path) -> None:
    ratio = features.isna().mean(axis=0).sort_values(ascending=False).to_numpy() * 100
    rows_missing = features.isna().sum(axis=1).to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(np.arange(len(ratio)), ratio, lw=1.2, color="#1f4e79")
    axes[0].axhline(config.MISSING_COLUMN_THRESHOLD * 100, ls="--", color="#c00000", lw=1)
    axes[0].set_xlabel("Feature rank")
    axes[0].set_ylabel("Missing values (%)")
    axes[0].set_title("Per-feature missingness")

    axes[1].hist(rows_missing, bins=40, color="#2e75b6", edgecolor="white")
    axes[1].set_xlabel("Missing features per row")
    axes[1].set_ylabel("Rows")
    axes[1].set_title("Per-row missingness")

    fig.tight_layout()
    fig.savefig(target_path, bbox_inches="tight")
    plt.close(fig)


def plot_class_balance(target: pd.Series, target_path) -> None:
    counts = target.value_counts().sort_index()
    labels = ["Pass (-1)", "Fail (+1)"]
    colors = ["#8faadc", "#c00000"]

    fig, ax = plt.subplots(figsize=(5.2, 4))
    bars = ax.bar(labels, counts.values, color=colors)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 15, str(int(value)),
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Rows")
    ax.set_title("Class distribution")
    fig.tight_layout()
    fig.savefig(target_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(fold_scores: pd.DataFrame, target_path) -> None:
    order = (
        fold_scores.groupby("model")["average_precision"].mean().sort_values().index
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    sns.boxplot(data=fold_scores, x="average_precision", y="model", order=order,
                ax=ax, color="#8faadc", width=0.55)
    sns.stripplot(data=fold_scores, x="average_precision", y="model", order=order,
                  ax=ax, color="#12395f", size=4, alpha=0.8)
    ax.axvline(104 / 1567, ls="--", color="#c00000", lw=1,
               label="failure rate (6.6%)")
    ax.set_xlabel("Average Precision (training-partition CV)")
    ax.set_ylabel("")
    ax.set_title("Model comparison")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(target_path, bbox_inches="tight")
    plt.close(fig)


def plot_variant_comparison(fold_scores: pd.DataFrame, target_path) -> None:
    order = fold_scores.groupby("variant")["average_precision"].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    sns.barplot(data=fold_scores, x="variant", y="average_precision", order=order,
                ax=ax, color="#2e75b6", errorbar="sd", capsize=0.15)
    sns.stripplot(data=fold_scores, x="variant", y="average_precision", order=order,
                  ax=ax, color="#12395f", size=4, alpha=0.8)
    ax.set_xlabel("Preprocessing variant (Logistic Regression)")
    ax.set_ylabel("Average Precision")
    ax.set_title("Dimensionality reduction comparison")
    fig.tight_layout()
    fig.savefig(target_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_distributions(features: pd.DataFrame, target_path) -> None:
    relative = (features.std() / (features.mean().abs() + 1e-12)).dropna()
    top = relative.sort_values(ascending=False).head(6).index
    fig, axes = plt.subplots(2, 3, figsize=(11, 5))
    for ax, column in zip(axes.ravel(), top):
        values = features[column].dropna()
        ax.hist(values, bins=40, color="#2e75b6", edgecolor="white")
        ax.set_title(column, fontsize=9)
        ax.set_ylabel("Rows")
    fig.suptitle("Distributions of six anonymous features with the highest relative spread")
    fig.tight_layout()
    fig.savefig(target_path, bbox_inches="tight")
    plt.close(fig)
