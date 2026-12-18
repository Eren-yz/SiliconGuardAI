"""Held-out evaluation, risk ranking, and feature analysis (Stage 2A).

Frozen inputs only: persisted Stage 1 pipelines are loaded with ``joblib`` and
never re-fitted. The default 0.5 decision threshold is used everywhere; no
threshold is tuned on the held-out partition.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config
from .artifact_security import ModelIntegrityError, load_verified_pipeline

THRESHOLD = 0.5
INSPECTION_BUDGETS = (0.05, 0.10, 0.20, 0.30)
BOOTSTRAP_ROUNDS = 2000
METRIC_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "failure_precision",
    "failure_recall",
    "failure_f1",
    "roc_auc",
    "average_precision",
    "mcc",
)

PERSISTED_PIPELINES = (
    ("random_forest", "best_model.joblib", "full"),
    ("logistic_regression_full", "lr_full.joblib", "full"),
    ("logistic_regression_select20", "lr_select20.joblib", "select20"),
    ("logistic_regression_select40", "lr_select40.joblib", "select40"),
    ("logistic_regression_pca95", "lr_pca95.joblib", "pca95"),
)

STAGE1_NOT_PERSISTED = (
    "decision_tree",
    "knn",
    "dummy_prior (Stage 1 majority/prior baseline)",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def failure_scores(pipeline, features: pd.DataFrame) -> np.ndarray:
    """Score of the failure class; uncalibrated, not a verified probability."""
    probabilities = pipeline.predict_proba(features)
    classes = list(pipeline.classes_)
    if config.FAIL_LABEL not in classes:
        raise ValueError("Pipeline cannot score the failure class")
    return np.asarray(probabilities[:, classes.index(config.FAIL_LABEL)], dtype=float)


def evaluate_predictions(
    y_true: np.ndarray, scores: np.ndarray, threshold: float = THRESHOLD
) -> dict:
    """Metrics at a fixed threshold, with the confusion matrix in label order."""
    y_true = np.asarray(y_true)
    predicted = np.where(scores >= threshold, config.FAIL_LABEL, config.PASS_LABEL)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predicted, labels=[config.PASS_LABEL, config.FAIL_LABEL]
    ).ravel()
    failure = config.FAIL_LABEL
    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "failure_precision": float(
            precision_score(y_true, predicted, pos_label=failure, zero_division=0)
        ),
        "failure_recall": float(
            recall_score(y_true, predicted, pos_label=failure, zero_division=0)
        ),
        "failure_f1": float(
            f1_score(y_true, predicted, pos_label=failure, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "mcc": float(matthews_corrcoef(y_true, predicted)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_failures": int(tp + fp),
    }


def majority_baseline_scores(y_train: pd.Series) -> np.ndarray:
    """Constant failure score from a majority-class baseline fitted on train labels."""
    model = DummyClassifier(strategy="most_frequent")
    model.fit(np.zeros((len(y_train), 1)), np.asarray(y_train))
    classes = list(model.classes_)
    index = classes.index(config.FAIL_LABEL)
    return np.full(1, float(model.predict_proba(np.zeros((1, 1)))[0, index]))


def bootstrap_confidence(
    y_true: np.ndarray,
    scores: np.ndarray,
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = config.RANDOM_STATE,
) -> dict:
    """Percentile IID bootstrap over held-out rows (post-hoc descriptive only).

    Resampling individual rows ignores timestamp grouping and chronological
    dependence, so these intervals are not time-aware and are reported only as
    post-hoc descriptive uncertainty summaries (fixed seed, no tuning).
    """
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    values = {key: [] for key in METRIC_KEYS}
    skipped = 0
    for _ in range(rounds):
        sample = rng.integers(0, len(y_true), len(y_true))
        y_sample = y_true[sample]
        if len(np.unique(y_sample)) < 2:
            skipped += 1
            continue
        scores_sample = scores[sample]
        predicted = np.where(scores_sample >= THRESHOLD, config.FAIL_LABEL, config.PASS_LABEL)
        values["accuracy"].append(accuracy_score(y_sample, predicted))
        values["balanced_accuracy"].append(balanced_accuracy_score(y_sample, predicted))
        values["failure_precision"].append(
            precision_score(y_sample, predicted, pos_label=config.FAIL_LABEL, zero_division=0)
        )
        values["failure_recall"].append(
            recall_score(y_sample, predicted, pos_label=config.FAIL_LABEL, zero_division=0)
        )
        values["failure_f1"].append(
            f1_score(y_sample, predicted, pos_label=config.FAIL_LABEL, zero_division=0)
        )
        values["roc_auc"].append(roc_auc_score(y_sample, scores_sample))
        values["average_precision"].append(average_precision_score(y_sample, scores_sample))
        values["mcc"].append(matthews_corrcoef(y_sample, predicted))
    intervals = {}
    for key, collected in values.items():
        array = np.asarray(collected, dtype=float)
        intervals[key] = {
            "lower": float(np.percentile(array, 2.5)),
            "upper": float(np.percentile(array, 97.5)),
        }
    return {
        "rounds": int(rounds),
        "seed": int(seed),
        "skipped_samples": int(skipped),
        "intervals": intervals,
    }


def inspected_count(n_rows: int, budget: float) -> int:
    return max(1, int(np.floor(n_rows * budget + 0.5)))


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a small-sample proportion (17 failures)."""
    if total <= 0:
        return (0.0, 0.0)
    proportion = successes / total
    denominator = 1 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    margin = z * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return (float(max(0.0, centre - margin)), float(min(1.0, centre + margin)))


def risk_budget_table(
    y_true: np.ndarray,
    scores: np.ndarray,
    budgets: tuple[float, ...] = INSPECTION_BUDGETS,
) -> pd.DataFrame:
    """Rank records by failure score and report capture at fixed budgets.

    Ties are broken deterministically by input row order via a stable sort.
    ``risk_budget_tie_sensitivity`` reports the worst/best tie-break range.
    """
    y_true = np.asarray(y_true)
    n_rows = len(y_true)
    failures = int((y_true == config.FAIL_LABEL).sum())
    prevalence = failures / n_rows
    order = np.argsort(-scores, kind="stable")
    rows = []
    for budget in budgets:
        inspected = inspected_count(n_rows, budget)
        selected = order[:inspected]
        found = int((y_true[selected] == config.FAIL_LABEL).sum())
        expected = inspected * prevalence
        coverage = found / failures if failures else 0.0
        rows.append(
            {
                "budget": budget,
                "budget_pct": int(round(budget * 100)),
                "records_inspected": inspected,
                "failures_inspected": found,
                "failures_remaining": failures - found,
                "failure_coverage": round(coverage, 4),
                "precision_inspected": round(found / inspected, 4),
                "expected_failures_if_random": round(expected, 3),
                "lift": round(found / expected, 3) if expected else None,
                "held_out_failure_rate": round(prevalence, 4),
            }
        )
    return pd.DataFrame(rows)


def risk_budget_tie_sensitivity(
    y_true: np.ndarray,
    scores: np.ndarray,
    budgets: tuple[float, ...] = INSPECTION_BUDGETS,
) -> pd.DataFrame:
    """Failure capture at each budget under worst/best tie-breaking at cutoff."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    n_rows = len(y_true)
    failures = int((y_true == config.FAIL_LABEL).sum())
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    ordered_failures = y_true[order] == config.FAIL_LABEL
    rows = []
    for budget in budgets:
        inspected = inspected_count(n_rows, budget)
        cutoff = float(ordered_scores[inspected - 1])
        above = ordered_scores > cutoff
        tied = ordered_scores == cutoff
        needed = inspected - int(above.sum())
        above_failures = int(ordered_failures[above].sum())
        tied_failures = int(ordered_failures[tied].sum())
        tied_total = int(tied.sum())
        deterministic = int(ordered_failures[:inspected].sum())
        min_found = above_failures + max(0, needed - (tied_total - tied_failures))
        max_found = above_failures + min(needed, tied_failures)
        boundary_tie = bool(
            inspected < n_rows and ordered_scores[inspected] == cutoff
        )
        rows.append(
            {
                "budget": budget,
                "budget_pct": int(round(budget * 100)),
                "records_inspected": inspected,
                "cutoff_score": round(cutoff, 6),
                "boundary_tie": boundary_tie,
                "tied_at_cutoff": tied_total,
                "deterministic_failures_found": deterministic,
                "min_failures_found": int(min_found),
                "max_failures_found": int(max_found),
                "min_failure_coverage": round(
                    min_found / failures if failures else 0.0, 4
                ),
                "max_failure_coverage": round(
                    max_found / failures if failures else 0.0, 4
                ),
            }
        )
    return pd.DataFrame(rows)


def capture_curve(y_true: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Coverage as a function of the inspected fraction (risk ranking)."""
    y_true = np.asarray(y_true)
    order = np.argsort(-scores, kind="stable")
    ordered = (y_true[order] == config.FAIL_LABEL).astype(int)
    failures = int(ordered.sum())
    coverage = np.cumsum(ordered) / failures if failures else np.zeros(len(ordered))
    fraction = np.arange(1, len(ordered) + 1) / len(ordered)
    return pd.DataFrame(
        {
            "fraction_inspected": np.concatenate(([0.0], fraction)),
            "coverage": np.concatenate(([0.0], coverage)),
        }
    )


def load_frozen_pipelines(model_dir: Path) -> dict:
    """Load persisted pipelines after frozen-record and checksum verification."""
    freeze = json.loads((config.META_DIR / "stage2a_freeze.json").read_text(encoding="utf-8"))
    checksums = json.loads((config.META_DIR / "checksums.json").read_text(encoding="utf-8"))
    pipelines = {}
    for name, filename, variant in PERSISTED_PIPELINES:
        record = freeze["persisted_pipelines"].get(name)
        if record is None:
            raise ModelIntegrityError(f"Missing frozen artifact record for {name}")
        artifact = record.get("artifact")
        if not artifact or Path(artifact).name != filename:
            raise ModelIntegrityError(
                f"Frozen artifact path for {name} does not match expected filename {filename}"
            )
        if record.get("variant") != variant:
            raise ModelIntegrityError(f"Frozen variant mismatch for {name}")
        pipeline = load_verified_pipeline(
            artifact,
            record.get("sha256"),
            checksums,
            model_dir=model_dir,
        )
        pipelines[name] = {
            "pipeline": pipeline,
            "artifact": artifact,
            "sha256": record["sha256"],
            "variant": variant,
        }
    return pipelines


def feature_analysis(
    best_pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame, schema: dict
) -> dict:
    """Importance, selected identifiers, missing-value handling, PCA summary."""
    from .preprocessing import DropHighMissingColumns, preprocessing_trace

    names, _ = preprocessing_trace(best_pipeline, X_train)
    importances = best_pipeline.named_steps["model"].feature_importances_
    frame = pd.DataFrame({"feature_id": names, "importance": importances})
    frame = frame.sort_values("importance", ascending=False).reset_index(drop=True)
    top20 = frame.head(20)

    drop_step = best_pipeline.named_steps["drop_high_missing"]
    variance_step = best_pipeline.named_steps["variance"]
    kept_columns = list(drop_step.kept_columns_)
    retained = [
        column
        for column, keep in zip(kept_columns, variance_step.get_support())
        if keep
    ]
    train_after_drop = drop_step.transform(X_train)
    test_after_drop = drop_step.transform(X_test)
    train_missing = int(train_after_drop.isna().sum().sum())
    test_missing = int(test_after_drop.isna().sum().sum())

    anova20 = schema["variants"]["select20"]["selected_feature_ids"]
    anova40 = schema["variants"]["select40"]["selected_feature_ids"]
    pca_record = schema["variants"]["pca95"]

    return {
        "model_input_features": int(len(names)),
        "anonymous_identifiers_only": bool(
            all(str(name).startswith("S") for name in names)
        ),
        "dropped_high_missing_train": int(len(drop_step.dropped_columns_)),
        "dropped_high_missing_ids": list(drop_step.dropped_columns_),
        "constant_removed_train": int((~variance_step.get_support()).sum()),
        "retained_after_filters": int(len(retained)),
        "random_forest_top_features": [
            {"feature_id": str(row.feature_id), "importance": round(float(row.importance), 6)}
            for row in top20.itertuples()
        ],
        "random_forest_top20_importance_share": round(
            float(top20["importance"].sum() / frame["importance"].sum()), 4
        ),
        "anova20_ids": anova20,
        "anova40_ids": anova40,
        "anova20_within_anova40": int(len(set(anova20) & set(anova40))),
        "anova20_shared_with_retained": int(len(set(anova20) & set(retained))),
        "rf_top20_overlap_with_anova20": int(
            len(set(top20["feature_id"]) & set(anova20))
        ),
        "pca95": {
            "components": int(pca_record["description"]["pca_components"]),
            "explained_variance_sum": round(
                float(pca_record["description"]["pca_explained_variance_ratio_sum"]), 5
            ),
            "input_features": int(pca_record["description"]["n_after_variance_filter"]),
        },
        "missing_value_handling": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_cells_after_column_filter": int(train_after_drop.size),
            "test_cells_after_column_filter": int(test_after_drop.size),
            "train_imputed_cells": train_missing,
            "test_imputed_cells": test_missing,
            "train_imputed_pct": round(100.0 * train_missing / train_after_drop.size, 3),
            "test_imputed_pct": round(100.0 * test_missing / test_after_drop.size, 3),
            "test_rows_with_missing": int(test_after_drop.isna().any(axis=1).sum()),
            "imputation_source": "training-fold medians stored inside the persisted pipeline",
        },
    }


def metrics_to_frame(per_model: dict) -> pd.DataFrame:
    rows = []
    for model, metrics in per_model.items():
        row = {"model": model}
        row.update({key: metrics[key] for key in METRIC_KEYS})
        row.update(
            {
                "threshold": metrics["threshold"],
                "n": metrics["n"],
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tp": metrics["tp"],
                "predicted_failures": metrics["predicted_failures"],
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def cv_vs_test_frame(per_model: dict, cv_models: pd.DataFrame, cv_variants: pd.DataFrame) -> pd.DataFrame:
    """Pair held-out scores with the matching Stage 1 CV configuration."""
    sources = {
        "random_forest": (cv_models, "random_forest", "full"),
        "logistic_regression_full": (cv_variants, "logistic_regression", "full"),
        "logistic_regression_select20": (cv_variants, "logistic_regression", "select20"),
        "logistic_regression_select40": (cv_variants, "logistic_regression", "select40"),
        "logistic_regression_pca95": (cv_variants, "logistic_regression", "pca95"),
    }
    rows = []
    for model, (frame, model_name, variant) in sources.items():
        match = frame[(frame["model"] == model_name) & (frame["variant"] == variant)]
        if match.empty:
            raise ValueError(f"Missing Stage 1 CV row for {model}")
        cv_row = match.iloc[0]
        for metric in METRIC_KEYS:
            cv_mean = float(cv_row[f"mean_{metric}"])
            test_value = float(per_model[model][metric])
            rows.append(
                {
                    "model": model,
                    "variant": variant,
                    "metric": metric,
                    "cv_mean": round(cv_mean, 4),
                    "cv_std": round(float(cv_row[f"std_{metric}"]), 4),
                    "test_value": round(test_value, 4),
                    "delta_test_minus_cv": round(test_value - cv_mean, 4),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_frame(per_model: dict, intervals: dict) -> pd.DataFrame:
    rows = []
    for model, record in intervals.items():
        for metric, bounds in record["intervals"].items():
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "point_estimate": round(float(per_model[model][metric]), 4),
                    "bootstrap_lower": round(bounds["lower"], 4),
                    "bootstrap_upper": round(bounds["upper"], 4),
                    "rounds": record["rounds"],
                    "seed": record["seed"],
                }
            )
    return pd.DataFrame(rows)


def freeze_manifest(
    pipelines: dict, split_path: Path, raw_paths: list[Path], package_versions: dict
) -> dict:
    """Configuration snapshot written before any held-out metric is computed."""
    return {
        "stage": "2A",
        "frozen_before_heldout_evaluation": True,
        "held_out_partition": "test",
        "decision_threshold": THRESHOLD,
        "threshold_policy": "default 0.5 kept for every model; not tuned on held-out data",
        "retraining": "none - persisted Stage 1 pipelines are loaded and used as fitted",
        "metrics": list(METRIC_KEYS),
        "inspection_budgets": list(INSPECTION_BUDGETS),
        "bootstrap": {"rounds": BOOTSTRAP_ROUNDS, "seed": config.RANDOM_STATE},
        "persisted_pipelines": {
            name: {
                "artifact": record["artifact"],
                "sha256": record["sha256"],
                "variant": record["variant"],
            }
            for name, record in pipelines.items()
        },
        "majority_baseline": "DummyClassifier(strategy='most_frequent') fitted on training labels",
        "stage1_models_not_persisted": list(STAGE1_NOT_PERSISTED),
        "frozen_inputs": {
            "split": {
                "path": str(split_path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
                "sha256": sha256_file(split_path),
            },
            "raw_files": [
                {
                    "path": str(path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
                    "sha256": sha256_file(path),
                }
                for path in raw_paths
            ],
        },
        "package_versions": package_versions,
        "notes": [
            "Failure scores are uncalibrated; they are not verified failure probabilities.",
            "Held-out labels are not present in this manifest.",
        ],
    }
