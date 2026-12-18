"""Preprocessing, missing-value handling, and leakage-prevention tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from silicon_guard import config
from silicon_guard.preprocessing import (
    ClampedSelectKBest,
    DropHighMissingColumns,
    build_pipeline,
    preprocessing_trace,
    variant_description,
)


def synthetic_frame(n_rows: int = 60) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(n_rows, 8)), columns=[f"F{i}" for i in range(8)])
    frame.loc[:5, "F1"] = np.nan      # 10% missing -> kept
    frame.loc[:, "F7"] = np.nan       # 100% missing -> dropped
    frame.loc[:40, "F6"] = np.nan     # ~68% missing -> dropped
    frame["F5"] = 3.5                 # constant -> removed by variance filter
    target = pd.Series([0] * (n_rows - 5) + [1] * 5, name="label")
    return frame, target


def test_missing_threshold_is_learned_from_fit_data():
    frame, _ = synthetic_frame()
    step = DropHighMissingColumns(0.5).fit(frame)
    assert set(step.dropped_columns_) == {"F6", "F7"}
    assert step.transform(frame).shape == (len(frame), 6)
    assert list(step.get_feature_names_out()) == step.kept_columns_


def test_exactly_fifty_percent_missing_is_kept():
    frame = pd.DataFrame({"a": [1.0, 2.0, np.nan, np.nan], "b": [1.0, 2.0, 3.0, 4.0]})
    step = DropHighMissingColumns(0.5).fit(frame)
    assert step.kept_columns_ == ["a", "b"]


def test_median_imputation_uses_training_statistics(train_arrays):
    features, target = train_arrays
    pipeline = build_pipeline(DummyClassifier(strategy="prior"), variant="full", scale=True)
    pipeline.fit(features, target)

    after_drop = pipeline.named_steps["drop_high_missing"].transform(features)
    expected_median = np.nanmedian(after_drop.to_numpy(dtype=float), axis=0)
    assert_allclose(pipeline.named_steps["impute"].statistics_, expected_median)

    imputed = pipeline.named_steps["impute"].transform(after_drop)
    support = pipeline.named_steps["variance"].get_support()
    assert_allclose(
        pipeline.named_steps["scale"].mean_, imputed[:, support].mean(axis=0), rtol=1e-6
    )
    assert not np.isnan(imputed).any()


def test_transform_never_updates_fitted_statistics(train_arrays, test_features):
    features, target = train_arrays
    pipeline = build_pipeline(DummyClassifier(strategy="prior"), variant="select20")
    pipeline.fit(features, target)

    imputer = pipeline.named_steps["impute"].statistics_.copy()
    scaler = pipeline.named_steps["scale"].mean_.copy()
    support = pipeline.named_steps["variance"].get_support().copy()
    selector = pipeline.named_steps["select"].get_support().copy()

    preprocessor = pipeline[:-1]
    preprocessor.transform(test_features)
    preprocessor.transform(test_features + 1_000.0)

    assert_allclose(pipeline.named_steps["impute"].statistics_, imputer)
    assert_allclose(pipeline.named_steps["scale"].mean_, scaler)
    assert np.array_equal(pipeline.named_steps["variance"].get_support(), support)
    assert np.array_equal(pipeline.named_steps["select"].get_support(), selector)


def test_column_dropping_is_not_rederived_from_test_data():
    frame, target = synthetic_frame()
    train = frame.copy()
    test = frame.copy()
    test["F7"] = 1.0  # complete in the test partition, fully missing in train
    test["F6"] = np.nan

    step = DropHighMissingColumns(0.5).fit(train)
    transformed = step.transform(test)
    assert "F7" not in step.kept_columns_
    assert transformed.shape[1] == len(step.kept_columns_)


def test_column_dropping_selects_by_fitted_names_when_reordered():
    frame, _ = synthetic_frame()
    step = DropHighMissingColumns(0.5).fit(frame)
    reordered = frame.loc[:, list(reversed(frame.columns))]
    transformed = step.transform(reordered)
    expected = step.transform(frame)
    pd.testing.assert_frame_equal(transformed, expected)
    assert list(transformed.columns) == step.kept_columns_


def test_column_dropping_rejects_unexpected_or_duplicate_columns():
    frame, _ = synthetic_frame()
    step = DropHighMissingColumns(0.5).fit(frame)
    renamed = frame.rename(columns={"F0": "unexpected"})
    with pytest.raises(ValueError, match="do not match the fitted feature schema"):
        step.transform(renamed)
    duplicated = pd.concat([frame, frame[["F0"]]], axis=1)
    with pytest.raises(ValueError, match="duplicate names"):
        step.transform(duplicated)


def test_transform_is_row_independent(train_arrays, test_features):
    features, target = train_arrays
    pipeline = build_pipeline(DummyClassifier(strategy="prior"), variant="select20")
    pipeline.fit(features, target)

    preprocessor = pipeline[:-1]
    full = np.asarray(preprocessor.transform(test_features), dtype=float)
    single = np.asarray(preprocessor.transform(test_features.iloc[[0]]), dtype=float)
    assert_allclose(full[0], single[0], rtol=1e-9)
    assert_allclose(
        np.asarray(preprocessor.transform(test_features.iloc[[0, 1]]), dtype=float),
        full[:2],
        rtol=1e-9,
    )


def test_selection_of_20_and_40_features_is_the_anova_top_k(train_arrays):
    features, target = train_arrays
    for variant, k in (("select20", 20), ("select40", 40)):
        pipeline = build_pipeline(
            LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
            variant=variant,
        )
        pipeline.fit(features, target)
        names, _ = preprocessing_trace(pipeline, features)
        assert len(names) == k
        assert set(names) <= set(features.columns)

        selector: ClampedSelectKBest = pipeline.named_steps["select"]
        available = np.asarray(pipeline.named_steps["drop_high_missing"].kept_columns_)
        available = available[pipeline.named_steps["variance"].get_support()]
        top_k = set(available[np.argsort(selector.scores_)[::-1][:k]])
        assert set(names) == top_k
        assert np.isfinite(selector.scores_).all()


def test_pca_retains_at_least_95_percent_variance(train_arrays):
    features, target = train_arrays
    pipeline = build_pipeline(
        LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
        variant="pca95",
    )
    pipeline.fit(features, target)
    pca = pipeline.named_steps["pca"]
    available = int(pipeline.named_steps["variance"].get_support().sum())
    assert pca.explained_variance_ratio_.sum() >= config.PCA_EXPLAINED_VARIANCE
    assert 1 <= pca.n_components_ < available
    names, trace = preprocessing_trace(pipeline, features)
    assert names == [f"PC{i + 1}" for i in range(pca.n_components_)]
    assert "select" not in [name for name, _ in pipeline.steps]
    assert variant_description(pipeline)["pca_components"] == pca.n_components_


def test_constant_features_are_removed(train_arrays):
    features, target = train_arrays
    pipeline = build_pipeline(DummyClassifier(strategy="prior"))
    pipeline.fit(features, target)
    assert variant_description(pipeline)["n_constant_removed"] >= 1
    kept = pipeline.named_steps["variance"].get_support().sum()
    assert kept == pipeline.named_steps["variance"].n_features_in_ - variant_description(pipeline)["n_constant_removed"]


def test_clamped_select_k_handles_small_feature_sets():
    frame = pd.DataFrame(
        np.random.default_rng(1).normal(size=(30, 3)), columns=list("abc")
    )
    target = pd.Series([0] * 20 + [1] * 10)
    with pytest.warns(UserWarning, match="greater than n_features"):
        selector = ClampedSelectKBest(k=40).fit(frame, target)
    assert selector.k == 40
    assert selector.k_ == 3
    assert selector.transform(frame).shape[1] == 3
    assert clone(selector).get_params()["k"] == 40
    pipeline = Pipeline(
        [
            ("select", ClampedSelectKBest(k=40)),
            ("model", DummyClassifier(strategy="prior")),
        ]
    )
    with pytest.warns(UserWarning, match="greater than n_features"):
        pipeline.fit(frame, target)
    assert variant_description(pipeline)["selected_k"] == 3
    assert pipeline.named_steps["select"].k == 40


def test_pipeline_excludes_timestamp_and_label(train_arrays):
    features, target = train_arrays
    pipeline = build_pipeline(DummyClassifier(strategy="prior"))
    pipeline.fit(features, target)
    names, _ = preprocessing_trace(pipeline, features)
    assert "timestamp" not in names and "label" not in names
    assert set(features.columns) == {f"S{i:03d}" for i in range(590)}
