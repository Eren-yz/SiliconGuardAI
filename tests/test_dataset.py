"""Dataset integrity, provenance, and label-encoding tests."""

from __future__ import annotations

import zipfile

import pandas as pd
import pytest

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


def test_raw_zip_digest_matches_pinned_constant():
    assert dataset.sha256_file(config.RAW_ZIP_FILE) == config.RAW_ZIP_SHA256
    assert dataset.verify_zip_digest(config.RAW_ZIP_FILE) == config.RAW_ZIP_SHA256


def test_zip_digest_mismatch_is_rejected(tmp_path):
    archive = tmp_path / "secom.zip"
    archive.write_bytes(b"not the trusted archive")
    with pytest.raises(ValueError, match="checksum mismatch"):
        dataset.verify_zip_digest(archive, config.RAW_ZIP_SHA256)


def test_safe_extract_zip_extracts_only_expected_members(tmp_path):
    archive = tmp_path / "mini.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for name in config.RAW_ARCHIVE_MEMBERS:
            handle.writestr(name, f"content-{name}")
        handle.writestr("ignored.txt", "ignored")
    target = tmp_path / "raw"
    extracted = dataset.safe_extract_zip(archive, target, config.RAW_ARCHIVE_MEMBERS)
    assert [path.name for path in extracted] == list(config.RAW_ARCHIVE_MEMBERS)
    for name in config.RAW_ARCHIVE_MEMBERS:
        assert (target / name).read_text(encoding="utf-8") == f"content-{name}"
    assert not (target / "ignored.txt").exists()


def test_safe_extract_zip_rejects_traversal_and_missing_members(tmp_path):
    traversal = tmp_path / "traversal.zip"
    with zipfile.ZipFile(traversal, "w") as handle:
        handle.writestr("../escape.txt", "bad")
        for name in config.RAW_ARCHIVE_MEMBERS:
            handle.writestr(name, "content")
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        dataset.safe_extract_zip(
            traversal, tmp_path / "out", config.RAW_ARCHIVE_MEMBERS
        )
    assert not (tmp_path / "escape.txt").exists()

    incomplete = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(incomplete, "w") as handle:
        handle.writestr("secom.data", "content")
    with pytest.raises(ValueError, match="missing expected members"):
        dataset.safe_extract_zip(
            incomplete, tmp_path / "out2", config.RAW_ARCHIVE_MEMBERS
        )
