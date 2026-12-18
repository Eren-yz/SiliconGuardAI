"""Dataset audit: missingness, degeneracy, leakage risks, and distributions."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config

_SENTINEL = -9.87654321e12


def row_hashes(frame: pd.DataFrame) -> pd.Series:
    """Stable row-hash for identical-value detection (missing values included)."""
    return pd.util.hash_pandas_object(frame.fillna(_SENTINEL), index=False)


def missingness_summary(features: pd.DataFrame) -> dict:
    ratio = features.isna().mean(axis=0)
    rows_with_missing = features.isna().any(axis=1)
    return {
        "total_cells": int(features.size),
        "missing_cells": int(features.isna().sum().sum()),
        "missing_pct": round(float(features.isna().to_numpy().mean() * 100), 3),
        "columns_with_missing": int((ratio > 0).sum()),
        "columns_over_50pct_missing": int((ratio > config.MISSING_COLUMN_THRESHOLD).sum()),
        "columns_fully_missing": int((ratio == 1).sum()),
        "columns_over_50pct_ids": sorted(ratio[ratio > config.MISSING_COLUMN_THRESHOLD].index),
        "rows_with_missing": int(rows_with_missing.sum()),
        "rows_with_missing_pct": round(float(rows_with_missing.mean() * 100), 3),
        "median_column_missing_pct": round(float(ratio.median() * 100), 3),
        "max_column_missing_pct": round(float(ratio.max() * 100), 3),
    }


def degeneracy_summary(features: pd.DataFrame, target: pd.Series) -> dict:
    nunique = features.nunique(dropna=True)
    constant_ids = sorted(nunique[nunique <= 1].index)
    duplicate_rows = int(features.duplicated(keep="first").sum())
    filled = features.fillna(_SENTINEL)
    buckets: dict[str, list] = {}
    for column in features.columns:
        key = pd.util.hash_pandas_object(filled[column], index=False).to_numpy().tobytes()
        buckets.setdefault(key, []).append(column)
    duplicate_column_groups: list[list[str]] = []
    for candidates in buckets.values():
        if len(candidates) < 2:
            continue
        verified: list[list] = []
        for column in candidates:
            for group in verified:
                if filled[column].equals(filled[group[0]]):
                    group.append(column)
                    break
            else:
                verified.append([column])
        duplicate_column_groups.extend(
            [str(column) for column in group] for group in verified if len(group) > 1
        )
    duplicate_column_groups = sorted(duplicate_column_groups, key=lambda group: group[0])
    hashes = row_hashes(features)
    label_spread = target.groupby(hashes).nunique()
    conflicting_groups = label_spread[label_spread > 1]
    conflicting_rows = int(target.groupby(hashes).filter(lambda s: s.nunique() > 1).shape[0])
    return {
        "constant_feature_count": len(constant_ids),
        "constant_feature_ids": constant_ids,
        "single_valued_feature_count": int((nunique <= 2).sum()),
        "duplicate_row_count": duplicate_rows,
        "duplicate_column_group_count": len(duplicate_column_groups),
        "duplicate_column_groups": duplicate_column_groups,
        "conflicting_label_group_count": int(conflicting_groups.shape[0]),
        "conflicting_label_row_count": conflicting_rows,
    }


def timestamp_summary(timestamps: pd.Series) -> dict:
    ordered = timestamps.sort_values()
    steps = ordered.diff().dropna().dt.total_seconds()
    unique = timestamps.nunique()
    return {
        "count": int(len(timestamps)),
        "unique_timestamps": int(unique),
        "duplicate_timestamp_rows": int(len(timestamps) - unique),
        "duplicate_timestamp_group_count": int((timestamps.value_counts() > 1).sum()),
        "max_rows_per_timestamp": int(timestamps.value_counts().max()),
        "min": timestamps.min().isoformat(),
        "max": timestamps.max().isoformat(),
        "span_days": round(float((timestamps.max() - timestamps.min()).total_seconds() / 86400), 3),
        "already_sorted_by_time": bool(timestamps.is_monotonic_increasing),
        "median_gap_seconds": float(np.median(steps)),
        "negative_gap_count": int((steps < 0).sum()),
    }


def class_balance(target: pd.Series) -> dict:
    counts = target.value_counts().sort_index()
    failures = int(counts.get(config.FAIL_LABEL, 0))
    passes = int(counts.get(config.PASS_LABEL, 0))
    return {
        "pass_-1": passes,
        "fail_+1": failures,
        "fail_pct": round(100.0 * failures / len(target), 3),
        "imbalance_ratio_pass_to_fail": round(passes / failures, 3) if failures else None,
    }


def distribution_summary(features: pd.DataFrame) -> dict:
    numeric = features.select_dtypes(include=[np.number])
    stats = pd.DataFrame(
        {
            "min": numeric.min(),
            "max": numeric.max(),
            "mean": numeric.mean(),
            "std": numeric.std(),
            "median": numeric.median(),
            "skew": numeric.skew(),
        }
    )
    spread = numeric.max() - numeric.min()
    variability = numeric.std() / (numeric.mean().abs() + 1e-12)
    top = stats.assign(range=spread, rel_std=variability).sort_values(
        "rel_std", ascending=False
    )
    return {
        "features_analyzed": int(numeric.shape[1]),
        "features_with_negative_values": int((numeric.min() < 0).sum()),
        "features_with_abs_skew_over_2": int((stats["skew"].abs() > 2).sum()),
        "features_with_abs_skew_over_5": int((stats["skew"].abs() > 5).sum()),
        "features_zero_range": int((spread == 0).sum()),
        "highest_variability_features": [
            {
                "id": str(idx),
                "min": float(row["min"]),
                "max": float(row["max"]),
                "mean": float(row["mean"]),
                "std": float(row["std"]),
                "skew": float(row["skew"]) if pd.notna(row["skew"]) else None,
                "relative_std": float(row["rel_std"]),
            }
            for idx, row in top.head(10).iterrows()
        ],
    }


def run_audit(
    features: pd.DataFrame, target: pd.Series, timestamps: pd.Series
) -> dict:
    """Run the full audit and persist ``artifacts/metadata/audit.json``."""
    report = {
        "shape": {
            "rows": int(features.shape[0]),
            "features": int(features.shape[1]),
            "documented_features": config.DOCUMENTED_FEATURES,
            "feature_count_matches_documentation": features.shape[1]
            == config.DOCUMENTED_FEATURES,
        },
        "missingness": missingness_summary(features),
        "degeneracy": degeneracy_summary(features, target),
        "timestamps": timestamp_summary(timestamps),
        "class_balance": class_balance(target),
        "distributions": distribution_summary(features),
    }
    config.META_DIR.mkdir(parents=True, exist_ok=True)
    (config.META_DIR / "audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
