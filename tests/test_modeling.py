"""Prediction validity, serialization, and artifact-consistency tests."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from silicon_guard import config, dataset, preprocessing


def test_best_model_predicts_only_valid_labels(best_model, train_arrays):
    features, _ = train_arrays
    sample = features.iloc[:40]
    predictions = best_model.predict(sample)
    assert predictions.shape == (40,)
    assert set(np.unique(predictions)) <= {config.PASS_LABEL, config.FAIL_LABEL}


def test_probabilities_are_valid(best_model, train_arrays):
    features, _ = train_arrays
    probabilities = best_model.predict_proba(features.iloc[:40])
    assert probabilities.shape == (40, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-8)
    assert list(best_model.classes_) == [config.PASS_LABEL, config.FAIL_LABEL]


def test_transform_accepts_frozen_test_features(best_model, test_features):
    transformed = best_model[:-1].transform(test_features)
    assert transformed.shape[0] == len(test_features)
    assert np.isfinite(np.asarray(transformed, dtype=float)).all()


def test_model_serialization_roundtrip(best_model, train_arrays, tmp_path):
    features, _ = train_arrays
    sample = features.iloc[:30]
    path = tmp_path / "roundtrip.joblib"
    joblib.dump(best_model, path, compress=3)
    restored = joblib.load(path)
    assert list(restored.predict(sample)) == list(best_model.predict(sample))
    assert_allclose(restored.predict_proba(sample), best_model.predict_proba(sample))


@pytest.mark.parametrize("variant", ["full", "select20", "select40", "pca95"])
def test_saved_variant_pipelines_are_loadable(variant, feature_schema):
    record = feature_schema["variants"][variant]
    pipeline = joblib.load(config.PROJECT_ROOT / record["pipeline_artifact"])
    assert pipeline.predict_proba is not None
    assert record["n_model_inputs"] == len(record["selected_feature_ids"])


def test_feature_schema_matches_fitted_pipeline(feature_schema, best_model, train_arrays):
    features, _ = train_arrays
    names, _ = preprocessing.preprocessing_trace(best_model, features)
    assert names == feature_schema["best_model"]["selected_feature_ids"]
    assert feature_schema["best_model"]["n_model_inputs"] == len(names)
    assert feature_schema["excluded_from_model_inputs"] == ["timestamp", "label"]


def test_artifact_checksums_are_consistent():
    checksums = json.loads((config.META_DIR / "checksums.json").read_text(encoding="utf-8"))
    assert checksums
    for relative, digest in checksums.items():
        path = config.PROJECT_ROOT / relative
        assert path.exists(), relative
        assert dataset.sha256_file(path) == digest, relative


def test_cv_results_are_plausible(cv_tables):
    models = cv_tables["models"]
    variants = cv_tables["variants"]
    metric_columns = [
        c for c in models.columns if c.startswith("mean_") and c != "mean_mcc"
    ]
    assert {"dummy", "logistic_regression", "decision_tree", "knn", "random_forest"} <= set(models["model"])
    for frame in (models, variants):
        for column in metric_columns:
            values = frame[column].dropna()
            assert values.between(0.0, 1.0).all(), column
        assert frame["mean_mcc"].between(-1.0, 1.0).all()
    dummy_ap = models.loc[models["model"] == "dummy", "mean_average_precision"].iloc[0]
    assert 0.05 <= dummy_ap <= 0.12  # close to the overall failure rate
    assert set(variants["variant"]) == {"full", "select20", "select40", "pca95"}


def test_summary_marks_test_partition_unevaluated():
    summary = json.loads((config.META_DIR / "stage1_summary.json").read_text(encoding="utf-8"))
    assert summary["test_partition_evaluated"] is False
    assert summary["cv_folds"]["interpretation"].startswith("random CV")
    assert summary["split"]["train_rows"] + summary["split"]["test_rows"] == 1567
