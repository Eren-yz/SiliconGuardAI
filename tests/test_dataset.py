"""Dataset integrity, provenance, and label-encoding tests."""

from __future__ import annotations

import pandas as pd

from silicon_guard import config, dataset


def test_verified_feature_count_is_590_not_documented_591(raw_data, provenance):
    features, _, _ = raw_data
    assert features.shape == (1567, 590)
    assert features.shape[1] != config.DOCUMENTED_FEATURES
    assert provenance["verified"]["features"] == 590
    assert provenance["verified"]["feature_count_matches_documentation"] is False


def test_neutral_feature_identifiers(raw_data):
    features, _, _ = raw_data
    assert list(features.columns) == [f"S{index:03d}" for index in range(590)]


def test_label_encoding_is_pass_minus_one_fail_plus_one(raw_data, provenance):
    _, target, _ = raw_data
    assert set(target.unique()) == {config.PASS_LABEL, config.FAIL_LABEL}
    counts = target.value_counts()
    assert counts[config.PASS_LABEL] == 1463
    assert counts[config.FAIL_LABEL] == 104
    assert provenance["verified"]["label_counts"] == {"pass_-1": 1463, "fail_+1": 104}


def test_raw_checksums_match_provenance(provenance):
    from pathlib import Path

    for record in provenance["raw_files"]:
        path = Path(config.PROJECT_ROOT) / record["path"]
        assert path.exists()
        assert dataset.sha256_file(path) == record["sha256"]


def test_provenance_records_doi_license_and_url(provenance):
    assert provenance["doi"] == "10.24432/C54305"
    assert provenance["license"] == "CC BY 4.0"
    assert provenance["download_url"].startswith("https://archive.ics.uci.edu/")


def test_timestamps_parse_and_are_complete(raw_data):
    _, _, timestamps = raw_data
    assert timestamps.dtype.kind == "M"
    assert not timestamps.isna().any()
    assert timestamps.min() >= pd.Timestamp("2008-07-01")
    assert timestamps.max() <= pd.Timestamp("2008-10-31")
    assert timestamps.nunique() < len(timestamps)


def test_raw_files_untouched_by_pipeline():
    assert config.RAW_DATA_FILE.stat().st_size > 5_000_000
    assert config.RAW_LABEL_FILE.stat().st_size > 30_000
    assert config.RAW_NAMES_FILE.exists()
