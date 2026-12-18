"""Leakage-safe preprocessing pipelines.

Every learned operation (missing-column filter, imputation, variance filter,
scaling, ANOVA F-test selection, PCA) lives inside the sklearn pipeline, so it
is fitted only on the data passed to ``fit`` - i.e. one training fold.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config

VARIANTS = ("full", "select20", "select40", "pca95")


def _as_frame(X) -> tuple:
    import pandas as pd

    if isinstance(X, pd.DataFrame):
        return X, True
    return pd.DataFrame(np.asarray(X)), False


class DropHighMissingColumns(TransformerMixin, BaseEstimator):
    """Drop columns whose missing ratio exceeds ``threshold`` on the fit data."""

    def __init__(self, threshold: float = config.MISSING_COLUMN_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y=None):
        frame, _ = _as_frame(X)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        ratio = frame.isna().mean(axis=0).to_numpy()
        self.keep_mask_ = ratio <= self.threshold
        self.kept_columns_ = list(self.feature_names_in_[self.keep_mask_])
        self.dropped_columns_ = list(self.feature_names_in_[~self.keep_mask_])
        if not self.keep_mask_.any():
            raise ValueError("Every column exceeds the missing-value threshold")
        return self

    def transform(self, X):
        frame, is_frame = _as_frame(X)
        if is_frame and frame.columns.duplicated().any():
            raise ValueError("Input columns contain duplicate names")
        if frame.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of input columns")
        if is_frame:
            expected = [str(column) for column in self.feature_names_in_]
            actual = [str(column) for column in frame.columns]
            missing = sorted(set(expected) - set(actual))
            unexpected = sorted(set(actual) - set(expected))
            if missing or unexpected:
                details = []
                if missing:
                    details.append(f"missing: {missing[:8]}")
                if unexpected:
                    details.append(f"unexpected: {unexpected[:8]}")
                raise ValueError(
                    "Input columns do not match the fitted feature schema ("
                    + "; ".join(details)
                    + ")"
                )
            # Select fitted columns by name; input column order does not matter.
            return frame.loc[:, self.kept_columns_]
        result = frame.iloc[:, np.flatnonzero(self.keep_mask_)]
        return result.to_numpy()

    def get_feature_names_out(self, input_features=None):
        names = self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)
        return np.asarray(names, dtype=object)[self.keep_mask_]


class ClampedSelectKBest(SelectKBest):
    """``SelectKBest`` that records the effective ``k`` without mutating ``k``.

    ``k`` is the requested configuration value and must stay unchanged so that
    cloning and introspection remain faithful. The fitted number of selected
    features is stored separately as ``k_``.
    """

    def fit(self, X, y):
        n_features = np.asarray(X).shape[1]
        if self.k == "all" or int(self.k) > n_features:
            self.k_ = n_features
        else:
            self.k_ = int(self.k)
        return super().fit(X, y)


def build_pipeline(model, variant: str = "full", scale: bool = True) -> Pipeline:
    """Assemble the preprocessing pipeline for one configuration variant."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown preprocessing variant: {variant}")

    steps = [
        ("drop_high_missing", DropHighMissingColumns(config.MISSING_COLUMN_THRESHOLD)),
        ("impute", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(0.0)),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))

    if variant == "select20":
        steps.append(("select", ClampedSelectKBest(f_classif, k=20)))
    elif variant == "select40":
        steps.append(("select", ClampedSelectKBest(f_classif, k=40)))
    elif variant == "pca95":
        steps.append(("pca", PCA(n_components=config.PCA_EXPLAINED_VARIANCE, random_state=config.RANDOM_STATE)))
    steps.append(("model", model))
    return Pipeline(steps)


def preprocessing_trace(pipeline: Pipeline, fit_features) -> tuple[list[str], list[dict]]:
    """Return the identifiers reaching the model and the per-step feature counts."""
    names = np.asarray(pipeline.steps[0][1].feature_names_in_, dtype=object)
    trace = []
    for step_name, step in pipeline.steps[:-1]:
        if isinstance(step, DropHighMissingColumns):
            names = np.asarray(step.kept_columns_, dtype=object)
        elif isinstance(step, PCA):
            names = np.asarray([f"PC{i + 1}" for i in range(step.n_components_)], dtype=object)
        elif hasattr(step, "get_support"):
            names = names[step.get_support()]
        trace.append({"step": step_name, "n_features": int(len(names))})
    return [str(name) for name in names], trace


def variant_description(pipeline: Pipeline) -> dict:
    """Summarise what a fitted pipeline learned (counts, PCA variance)."""
    description = {"preprocessing_steps": [name for name, _ in pipeline.steps[:-1]]}
    for step_name, step in pipeline.steps[:-1]:
        if isinstance(step, DropHighMissingColumns):
            description["n_features_in"] = int(step.n_features_in_)
            description["n_dropped_high_missing"] = int(len(step.dropped_columns_))
            description["n_after_missing_filter"] = int(step.keep_mask_.sum())
        elif isinstance(step, VarianceThreshold):
            description["n_constant_removed"] = int((~step.get_support()).sum())
            description["n_after_variance_filter"] = int(step.get_support().sum())
        elif isinstance(step, ClampedSelectKBest):
            description["selected_k"] = int(getattr(step, "k_", step.k))
        elif isinstance(step, PCA):
            description["pca_components"] = int(step.n_components_)
            description["pca_explained_variance_ratio_sum"] = float(
                step.explained_variance_ratio_.sum()
            )
    return description
