"""Dataset integrity, provenance, and label-encoding tests."""

from __future__ import annotations

import hashlib
import io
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
    target = tmp_path / "raw"
    extracted = dataset.safe_extract_zip(archive, target, config.RAW_ARCHIVE_MEMBERS)
    assert [path.name for path in extracted] == list(config.RAW_ARCHIVE_MEMBERS)
    for name in config.RAW_ARCHIVE_MEMBERS:
        assert (target / name).read_text(encoding="utf-8") == f"content-{name}"


def test_safe_extract_zip_rejects_unexpected_members(tmp_path):
    archive = tmp_path / "unexpected.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for name in config.RAW_ARCHIVE_MEMBERS:
            handle.writestr(name, "content")
        handle.writestr("ignored.txt", "extra")
    target = tmp_path / "raw"
    with pytest.raises(ValueError, match="unexpected or unsafe members"):
        dataset.safe_extract_zip(archive, target, config.RAW_ARCHIVE_MEMBERS)
    assert not (target / "ignored.txt").exists()


@pytest.mark.parametrize(
    "member",
    [
        "../escape.txt",
        "..\\escape.txt",
        "/absolute.txt",
        "C:drive-relative.txt",
        "C:/drive-absolute.txt",
        "\\\\server\\share\\evil.txt",
    ],
)
def test_safe_extract_zip_rejects_unsafe_path_styles(tmp_path, member):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for name in config.RAW_ARCHIVE_MEMBERS:
            handle.writestr(name, "content")
        handle.writestr(member, "bad")
    target = tmp_path / "raw"
    with pytest.raises(ValueError, match="unexpected or unsafe members"):
        dataset.safe_extract_zip(archive, target, config.RAW_ARCHIVE_MEMBERS)
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_zip_rejects_missing_members(tmp_path):
    incomplete = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(incomplete, "w") as handle:
        handle.writestr("secom.data", "content")
    with pytest.raises(ValueError, match="missing expected members"):
        dataset.safe_extract_zip(
            incomplete, tmp_path / "out2", config.RAW_ARCHIVE_MEMBERS
        )


def test_download_verifies_temp_before_replacing_existing_archive(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    archive = raw_dir / "secom.zip"
    archive.write_bytes(b"old trusted archive")
    monkeypatch.setattr(config, "RAW_DIR", raw_dir)
    monkeypatch.setattr(config, "RAW_ZIP_FILE", archive)
    monkeypatch.setattr(config, "RAW_ZIP_SHA256", "a" * 64)
    monkeypatch.setattr(
        dataset.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(b"unverified download"),
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        dataset.download_raw(force=True)
    assert archive.read_bytes() == b"old trusted archive"
    assert not (raw_dir / "secom.zip.download").exists()

    replacement = b"verified replacement archive"
    monkeypatch.setattr(
        config, "RAW_ZIP_SHA256", hashlib.sha256(replacement).hexdigest()
    )
    monkeypatch.setattr(
        dataset.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(replacement),
    )
    assert dataset.download_raw(force=True) == archive
    assert archive.read_bytes() == replacement
    assert not (raw_dir / "secom.zip.download").exists()


def test_ensure_raw_files_verifies_existing_raw_files(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    contents = {
        name: f"verified-{name}".encode("utf-8") for name in config.RAW_ARCHIVE_MEMBERS
    }
    for name, payload in contents.items():
        (raw_dir / name).write_bytes(payload)
    monkeypatch.setattr(config, "RAW_DIR", raw_dir)
    monkeypatch.setattr(
        config,
        "RAW_FILE_SHA256",
        {name: hashlib.sha256(payload).hexdigest() for name, payload in contents.items()},
    )
    assert dataset.verify_raw_files() is True
    dataset.ensure_raw_files()
    (raw_dir / "secom.data").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Raw file checksum mismatch"):
        dataset.ensure_raw_files()
    with pytest.raises(ValueError, match="Raw file checksum mismatch"):
        dataset.load_dataset()
