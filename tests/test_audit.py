"""Dataset audit metadata integrity tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from silicon_guard import audit, config


def test_duplicate_column_groups_are_verified_by_exact_equality():
    frame = pd.DataFrame(
        {
            "S000": [1.0, np.nan, 3.0, 4.0],
            "S001": [5.0, 6.0, 7.0, 8.0],
            "S002": [1.0, np.nan, 3.0, 4.0],
            "S003": [1.0, np.nan, 3.0, 4.0],
            "S004": [5.0, 6.0, 7.0, 9.0],
        }
    )
    target = pd.Series([-1, -1, 1, -1])
    summary = audit.degeneracy_summary(frame, target)
    groups = summary["duplicate_column_groups"]
    assert summary["duplicate_column_group_count"] == 1
    assert groups == [["S000", "S002", "S003"]]
    for group in groups:
        filled = frame.loc[:, group[0]].fillna(audit._SENTINEL)
        for column in group[1:]:
            assert filled.equals(frame.loc[:, column].fillna(audit._SENTINEL))


def test_saved_audit_duplicate_groups_actually_match(raw_data):
    saved = json.loads(
        (config.META_DIR / "audit.json").read_text(encoding="utf-8")
    )
    groups = saved["degeneracy"]["duplicate_column_groups"]
    assert saved["degeneracy"]["duplicate_column_group_count"] == len(groups) == 7
    assert sorted(len(group) for group in groups) == [3, 4, 5, 10, 15, 33, 41]
    flat = [column for group in groups for column in group]
    assert len(flat) == len(set(flat))
    features, target, _ = raw_data
    filled = features.fillna(audit._SENTINEL)
    for group in groups:
        for column in group[1:]:
            assert filled[group[0]].equals(filled[column])
    recomputed = audit.degeneracy_summary(features, target)["duplicate_column_groups"]
    assert {tuple(sorted(group)) for group in recomputed} == {
        tuple(sorted(group)) for group in groups
    }


def test_audit_saved_shapes_and_duplicate_count_are_consistent():
    saved = json.loads(
        (config.META_DIR / "audit.json").read_text(encoding="utf-8")
    )
    assert saved["shape"]["rows"] == 1567
    assert saved["shape"]["features"] == 590
    assert saved["degeneracy"]["duplicate_row_count"] == 0
    assert saved["missingness"]["columns_fully_missing"] == 0
