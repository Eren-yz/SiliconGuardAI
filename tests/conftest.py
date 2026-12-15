"""Shared fixtures for the Stage 1 test suite."""

from __future__ import annotations

import json

import joblib
import pandas as pd
import pytest

from silicon_guard import config, dataset, splitting


@pytest.fixture(scope="session")
def raw_data():
    return dataset.load_dataset()


@pytest.fixture(scope="session")
def provenance():
    path = config.META_DIR / "provenance.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def split_frame():
    return splitting.load_split()


@pytest.fixture(scope="session")
def train_arrays(raw_data, split_frame):
    features, target, _ = raw_data
    train_ids = split_frame.loc[split_frame["partition"] == "train", "row_id"].to_numpy()
    return (
        features.iloc[train_ids].reset_index(drop=True),
        target.iloc[train_ids].reset_index(drop=True),
    )


@pytest.fixture(scope="session")
def test_features(raw_data, split_frame):
    features, _, _ = raw_data
    test_ids = split_frame.loc[split_frame["partition"] == "test", "row_id"].to_numpy()
    return features.iloc[test_ids].reset_index(drop=True)


@pytest.fixture(scope="session")
def best_model():
    return joblib.load(config.MODEL_DIR / "best_model.joblib")


@pytest.fixture(scope="session")
def feature_schema():
    path = config.META_DIR / "feature_schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def cv_tables():
    return {
        "models": pd.read_csv(config.CV_DIR / "model_comparison.csv"),
        "variants": pd.read_csv(config.CV_DIR / "variant_comparison.csv"),
    }
