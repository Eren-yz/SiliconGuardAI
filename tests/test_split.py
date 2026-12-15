"""Chronological split integrity and leakage-audit tests."""

from __future__ import annotations

import numpy as np

from silicon_guard import config, splitting


def test_split_is_complete_and_disjoint(split_frame):
    assert len(split_frame) == 1567
    assert set(split_frame["partition"]) == {config.PARTITION_TRAIN, config.PARTITION_TEST}
    assert split_frame["row_id"].is_unique
    train = set(split_frame.loc[split_frame["partition"] == "train", "row_id"])
    test = set(split_frame.loc[split_frame["partition"] == "test", "row_id"])
    assert not train & test
    assert train | test == set(range(1567))


def test_identical_timestamps_stay_in_one_partition(split_frame):
    grouped = split_frame.groupby("timestamp")["partition"].nunique()
    assert grouped.max() == 1


def test_train_is_strictly_earlier_than_test(split_frame):
    train_time = split_frame.loc[split_frame["partition"] == "train", "timestamp"]
    test_time = split_frame.loc[split_frame["partition"] == "test", "timestamp"]
    assert train_time.max() < test_time.min()


def test_split_is_reproducible_from_timestamps(raw_data):
    _, target, timestamps = raw_data
    train_idx, test_idx, info = splitting.build_chronological_split(timestamps)
    frozen = splitting.load_split()
    expected = np.where(np.isin(np.arange(len(target)), train_idx), "train", "test")
    assert (frozen["partition"].to_numpy() == expected).all()
    assert info["timestamp_overlap_rows"] == 0
    assert info["max_train_timestamp_lt_min_test_timestamp"] is True


def test_split_sizes_and_class_counts(split_frame):
    train = split_frame[split_frame["partition"] == "train"]
    test = split_frame[split_frame["partition"] == "test"]
    assert len(train) + len(test) == 1567
    assert 0.15 <= len(test) / 1567 <= 0.25
    assert train["label"].eq(config.FAIL_LABEL).sum() > 50
    assert test["label"].eq(config.FAIL_LABEL).sum() > 10


def test_duplicate_leakage_is_audited(split_frame):
    import json

    info = json.loads((config.META_DIR / "split_metadata.json").read_text(encoding="utf-8"))
    assert "duplicate_leakage" in info
    assert info["duplicate_leakage"]["test_rows_duplicating_train_rows"] >= 0


def test_test_labels_stay_inside_split_file(split_frame):
    assert set(split_frame["label"].unique()) == {config.PASS_LABEL, config.FAIL_LABEL}
