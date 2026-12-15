"""Model zoo, deterministic cross-validation, and metric reporting."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocessing import build_pipeline

METRIC_ORDER = (
    "accuracy",
    "balanced_accuracy",
    "failure_precision",
    "failure_recall",
    "failure_f1",
    "roc_auc",
    "average_precision",
    "mcc",
)


@dataclass(frozen=True)
class ModelSpec:
    """One candidate model with a small hyperparameter grid."""

    name: str
    estimator: object
    param_grid: dict = field(default_factory=dict)
    scale: bool = True
    tuned: bool = True


def model_zoo() -> list[ModelSpec]:
    """Baseline and lightweight classical models (CPU only)."""
    return [
        ModelSpec("dummy", DummyClassifier(strategy="prior"), {}, scale=False, tuned=False),
        ModelSpec(
            "logistic_regression",
            LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
            {"alpha": [1.0, 10.0, 100.0], "class_weight": [None, "balanced"]},
        ),
        ModelSpec(
            "decision_tree",
            DecisionTreeClassifier(random_state=config.RANDOM_STATE),
            {"max_depth": [3, 5], "class_weight": [None, "balanced"]},
            scale=False,
        ),
        ModelSpec(
            "knn",
            KNeighborsClassifier(),
            {"n_neighbors": [5, 15], "weights": ["uniform", "distance"]},
        ),
        ModelSpec(
            "random_forest",
            RandomForestClassifier(
                n_estimators=300,
                max_features="sqrt",
                random_state=config.RANDOM_STATE,
                n_jobs=1,
            ),
            {"max_depth": [None, 10], "class_weight": [None, "balanced_subsample"]},
            scale=False,
        ),
    ]


def scoring_dict() -> dict:
    """Scorers used for every cross-validation run."""
    failure = config.FAIL_LABEL
    return {
        "accuracy": make_scorer(accuracy_score),
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
        "failure_precision": make_scorer(
            precision_score, pos_label=failure, zero_division=0
        ),
        "failure_recall": make_scorer(recall_score, pos_label=failure, zero_division=0),
        "failure_f1": make_scorer(f1_score, pos_label=failure, zero_division=0),
        "roc_auc": make_scorer(roc_auc_score, response_method="predict_proba"),
        "average_precision": make_scorer(
            average_precision_score, response_method="predict_proba"
        ),
        "mcc": make_scorer(matthews_corrcoef),
    }


def build_folds(y_train: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """Identical stratified k-fold folds, reused by every search and evaluation.

    These folds are random within the training partition and are therefore NOT
    a temporal validation estimate.
    """
    splitter = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    return [(train, test) for train, test in splitter.split(np.zeros(len(y_train)), y_train)]


def _row_from_scores(model: str, variant: str, params: dict, scores: dict, seconds: float) -> dict:
    row = {
        "model": model,
        "variant": variant,
        "params": json.dumps(params, sort_keys=True),
        "cv_folds": config.CV_FOLDS,
        "fit_seconds": round(seconds, 3),
    }
    for metric in METRIC_ORDER:
        values = np.asarray(scores[f"test_{metric}"], dtype=float)
        row[f"mean_{metric}"] = round(float(values.mean()), 4)
        row[f"std_{metric}"] = round(float(values.std(ddof=0)), 4)
    return row


def _fold_rows(model: str, variant: str, scores: dict) -> list[dict]:
    rows = []
    for fold in range(config.CV_FOLDS):
        row = {"model": model, "variant": variant, "fold": fold + 1}
        for metric in METRIC_ORDER:
            row[metric] = round(float(np.asarray(scores[f"test_{metric}"])[fold]), 4)
        rows.append(row)
    return rows


def evaluate_spec(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    variant: str = "full",
    fixed_params: dict | None = None,
) -> tuple[dict, list[dict], Pipeline]:
    """Tune (optionally) with Average Precision, then score on the same folds."""
    pipeline = build_pipeline(spec.estimator, variant=variant, scale=spec.scale)
    start = time.perf_counter()

    if spec.tuned and fixed_params is None:
        grid = {f"model__{key}": values for key, values in spec.param_grid.items()}
        search = GridSearchCV(
            pipeline,
            grid,
            scoring="average_precision",
            cv=folds,
            refit=False,
            n_jobs=1,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        best_params = search.best_params_
    else:
        params = fixed_params or {}
        best_params = {f"model__{key}": value for key, value in params.items()}

    tuned_pipeline = pipeline.set_params(**best_params)
    scores = cross_validate(
        tuned_pipeline,
        X_train,
        y_train,
        cv=folds,
        scoring=scoring_dict(),
        n_jobs=1,
        error_score="raise",
    )
    seconds = time.perf_counter() - start
    readable = {key.replace("model__", ""): value for key, value in best_params.items()}
    row = _row_from_scores(spec.name, variant, readable, scores, seconds)
    return row, _fold_rows(spec.name, variant, scores), tuned_pipeline


def evaluate_zoo(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    variant: str = "full",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Evaluate every zoo model on the full-feature pipeline."""
    rows, fold_rows = [], []
    for spec in model_zoo():
        row, folds_rows, _ = evaluate_spec(spec, X_train, y_train, folds, variant=variant)
        rows.append(row)
        fold_rows.extend(folds_rows)
    results = pd.DataFrame(rows).sort_values("mean_average_precision", ascending=False)
    results = results.reset_index(drop=True)
    best = results[results["model"] != "dummy"].iloc[0]
    best_config = {
        "model": str(best["model"]),
        "variant": str(best["variant"]),
        "params": best["params"],
        "selection_metric": "mean_average_precision",
        "selection_note": (
            "DummyClassifier is a baseline only; selection is restricted to real models "
            "and uses the training-partition cross-validation score."
        ),
    }
    return results, pd.DataFrame(fold_rows), best_config


def evaluate_variants(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    lr_params: dict,
    variants: tuple[str, ...] = ("full", "select20", "select40", "pca95"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare preprocessing variants with one fixed Logistic Regression config."""
    spec = ModelSpec(
        "logistic_regression",
        LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
        {},
        scale=True,
        tuned=False,
    )
    rows, fold_rows = [], []
    for variant in variants:
        row, variant_folds, _ = evaluate_spec(
            spec, X_train, y_train, folds, variant=variant, fixed_params=lr_params
        )
        rows.append(row)
        fold_rows.extend(variant_folds)
    results = pd.DataFrame(rows).sort_values("mean_average_precision", ascending=False)
    return results.reset_index(drop=True), pd.DataFrame(fold_rows)


def evaluate_best_pipeline(
    name: str,
    model,
    params: dict,
    variant: str,
    scale: bool,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Score the already-selected configuration once more for the saved record."""
    spec = ModelSpec(name, model, {}, scale=scale, tuned=False)
    row, _, _ = evaluate_spec(spec, X_train, y_train, folds, variant=variant, fixed_params=params)
    return row
