"""Chronological, timestamp-grouped train/test split with leakage audit."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .audit import class_balance, row_hashes


def build_chronological_split(
    timestamps: pd.Series, test_size: float = config.TEST_SIZE
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Split by time, keeping every identical timestamp inside one partition.

    Timestamp groups are taken in ascending time order until the training
    share reaches ``1 - test_size``; the boundary is never cut through a group.
    """
    timestamps = pd.Series(timestamps).reset_index(drop=True)
    if timestamps.isna().any():
        raise ValueError("Timestamps must not contain missing values")

    unique, group_sizes = np.unique(timestamps.to_numpy(), return_counts=True)
    cumulative = np.cumsum(group_sizes)
    target_rows = int(round((1.0 - test_size) * len(timestamps)))
    cut = int(np.searchsorted(cumulative, target_rows, side="left")) + 1
    cut = max(1, min(cut, len(unique) - 1))

    train_timestamps = pd.Index(unique[:cut])
    train_mask = timestamps.isin(train_timestamps).to_numpy()

    train_idx = np.flatnonzero(train_mask)
    test_idx = np.flatnonzero(~train_mask)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Split produced an empty partition")

    info = {
        "rule": "chronological by timestamp group (identical timestamps never split)",
        "test_size_requested": test_size,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "total_rows": int(len(timestamps)),
        "test_fraction_actual": round(len(test_idx) / len(timestamps), 4),
        "train_timestamp_groups": int(cut),
        "test_timestamp_groups": int(len(unique) - cut),
        "train_time_range": [
            pd.Timestamp(unique[0]).isoformat(),
            pd.Timestamp(unique[cut - 1]).isoformat(),
        ],
        "test_time_range": [
            pd.Timestamp(unique[cut]).isoformat(),
            pd.Timestamp(unique[-1]).isoformat(),
        ],
        "boundary_gap_seconds": float(
            (pd.Timestamp(unique[cut]) - pd.Timestamp(unique[cut - 1])).total_seconds()
        ),
        "timestamp_overlap_rows": int(
            timestamps.iloc[train_idx].isin(timestamps.iloc[test_idx]).sum()
        ),
        "max_train_timestamp_lt_min_test_timestamp": bool(
            timestamps.iloc[train_idx].max() < timestamps.iloc[test_idx].min()
        ),
    }
    return train_idx, test_idx, info


def duplicate_leakage(
    features: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray
) -> dict:
    """Audit exact feature-vector duplicates that span the two partitions."""
    hashes = row_hashes(features)
    train_hashes = set(hashes.iloc[train_idx].tolist())
    test_hashes = hashes.iloc[test_idx]
    spanning = test_hashes.isin(train_hashes)
    return {
        "test_rows_duplicating_train_rows": int(spanning.sum()),
        "duplicate_groups_spanning_partitions": int(test_hashes[spanning].nunique()),
        "action": "reported only; split is frozen and the test partition is not used in Stage 1",
    }


def persist_split(
    features: pd.DataFrame, target: pd.Series, timestamps: pd.Series
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Freeze the split on disk and write split metadata."""
    train_idx, test_idx, info = build_chronological_split(timestamps)
    info["train_class_balance"] = class_balance(target.iloc[train_idx])
    info["test_class_balance"] = class_balance(target.iloc[test_idx])
    info["duplicate_leakage"] = duplicate_leakage(features, train_idx, test_idx)

    split = pd.DataFrame(
        {
            "row_id": np.arange(len(features)),
            "timestamp": timestamps.dt.strftime(config.TIMESTAMP_FORMAT),
            "label": target.to_numpy(),
            "partition": np.where(np.isin(np.arange(len(features)), train_idx), config.PARTITION_TRAIN, config.PARTITION_TEST),
        }
    )
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    split.to_csv(config.PROCESSED_DIR / "split.csv", index=False)
    config.META_DIR.mkdir(parents=True, exist_ok=True)
    (config.META_DIR / "split_metadata.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    return train_idx, test_idx, info


def load_split() -> pd.DataFrame:
    """Load the frozen split assignment."""
    path = config.PROCESSED_DIR / "split.csv"
    if not path.exists():
        raise FileNotFoundError("Frozen split not found; run scripts/run_stage1.py first")
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format=config.TIMESTAMP_FORMAT)
    return frame
