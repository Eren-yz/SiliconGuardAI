"""Dataset acquisition, provenance recording, and loading.

The raw SECOM files are treated as immutable inputs. Feature identifiers are
neutral (``S000`` ... ``S589``) because the dataset publishes no physical
sensor names, units, or process descriptions.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_zip_digest(path: Path, expected_sha256: str | None = None) -> str:
    """Verify the downloaded archive before any extraction."""
    expected = config.RAW_ZIP_SHA256 if expected_sha256 is None else expected_sha256
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(
            f"SECOM archive checksum mismatch: expected {expected[:12]}..., "
            f"computed {digest[:12]}..."
        )
    return digest


def verify_raw_files() -> bool:
    """Verify existing raw files against the pinned dataset digests."""
    for name in config.RAW_ARCHIVE_MEMBERS:
        path = config.RAW_DIR / name
        if not path.is_file():
            raise ValueError(f"Missing raw dataset file: {name}")
        actual = sha256_file(path)
        expected = config.RAW_FILE_SHA256[name]
        if actual != expected:
            raise ValueError(
                f"Raw file checksum mismatch for {name}: expected {expected[:12]}..., "
                f"computed {actual[:12]}..."
            )
    return True


def _unsafe_archive_member(name: str) -> bool:
    normalized = name.replace("\\", "/")
    if not normalized or normalized.startswith("/"):
        return True
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        return True
    return ".." in normalized.split("/")


def safe_extract_zip(
    archive_path: Path,
    target_dir: Path,
    expected_members: tuple[str, ...] = config.RAW_ARCHIVE_MEMBERS,
) -> list[Path]:
    """Extract only the exact expected members after validating archive paths."""
    target_dir = Path(target_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(archive_path) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"Corrupt member in SECOM archive: {corrupt}")
        names = archive.namelist()
        unexpected = [
            name
            for name in names
            if name not in expected_members or _unsafe_archive_member(name)
        ]
        if unexpected:
            raise ValueError(
                f"Archive contains unexpected or unsafe members: {unexpected}"
            )
        for member in archive.infolist():
            normalized = member.filename.replace("\\", "/")
            destination = (target_dir / Path(*normalized.split("/"))).resolve()
            if destination != target_dir and target_dir not in destination.parents:
                raise ValueError(
                    f"Archive member escapes target directory: {member.filename}"
                )
        missing = [name for name in expected_members if name not in names]
        if missing:
            raise ValueError(f"SECOM archive is missing expected members: {missing}")
        for name in expected_members:
            destination = target_dir / name
            with archive.open(name) as source, open(destination, "wb") as output:
                shutil.copyfileobj(source, output)
            extracted.append(destination)
    return extracted


def download_raw(force: bool = False) -> Path:
    """Download and checksum-verify the official UCI archive before replacement."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if config.RAW_ZIP_FILE.exists() and not force:
        verify_zip_digest(config.RAW_ZIP_FILE)
        return config.RAW_ZIP_FILE
    temp_path = config.RAW_ZIP_FILE.with_name(config.RAW_ZIP_FILE.name + ".download")
    try:
        with urllib.request.urlopen(config.DATASET_URL, timeout=120) as response:
            with open(temp_path, "wb") as handle:
                shutil.copyfileobj(response, handle)
        verify_zip_digest(temp_path)
        temp_path.replace(config.RAW_ZIP_FILE)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return config.RAW_ZIP_FILE


def ensure_raw_files() -> None:
    """Verify existing raw files or extract them from a verified archive."""
    if all(
        (config.RAW_DIR / name).is_file() for name in config.RAW_ARCHIVE_MEMBERS
    ):
        verify_raw_files()
        return
    download_raw()
    safe_extract_zip(config.RAW_ZIP_FILE, config.RAW_DIR)
    verify_raw_files()


def load_raw_features() -> pd.DataFrame:
    """Load the 1567 x N feature matrix with neutral column identifiers."""
    frame = pd.read_csv(config.RAW_DATA_FILE, sep=r"\s+", header=None)
    frame.columns = [f"S{index:03d}" for index in range(frame.shape[1])]
    return frame


def load_raw_labels() -> pd.DataFrame:
    """Load labels (-1 = pass, +1 = fail) and timestamps."""
    labels = pd.read_csv(
        config.RAW_LABEL_FILE,
        sep=r"\s+",
        header=None,
        names=["label", "timestamp"],
    )
    labels["timestamp"] = pd.to_datetime(labels["timestamp"], format=config.TIMESTAMP_FORMAT)
    labels["label"] = labels["label"].astype(int)
    return labels


def load_dataset() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return features, labels, and timestamps in raw file order."""
    ensure_raw_files()
    features = load_raw_features()
    labels = load_raw_labels()
    if len(features) != len(labels):
        raise ValueError("Feature and label row counts differ")
    return features, labels["label"], labels["timestamp"]


def _file_record(path: Path) -> dict:
    return {
        "path": str(path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def write_provenance() -> dict:
    """Write provenance, licensing, and checksum metadata for the raw data."""
    ensure_raw_files()
    features, target, timestamps = load_dataset()

    payload = {
        "dataset": config.DATASET_NAME,
        "uci_id": config.DATASET_ID,
        "page_url": config.DATASET_PAGE,
        "download_url": config.DATASET_URL,
        "doi": config.DATASET_DOI,
        "license": config.DATASET_LICENSE,
        "citation": config.DATASET_CITATION,
        "documented": {
            "instances": config.DOCUMENTED_INSTANCES,
            "features": config.DOCUMENTED_FEATURES,
            "label_encoding": {"-1": "pass", "+1": "fail"},
        },
        "verified": {
            "instances": int(features.shape[0]),
            "features": int(features.shape[1]),
            "feature_count_matches_documentation": features.shape[1]
            == config.DOCUMENTED_FEATURES,
            "label_values": sorted(int(value) for value in target.unique()),
            "label_counts": {
                "pass_-1": int((target == config.PASS_LABEL).sum()),
                "fail_+1": int((target == config.FAIL_LABEL).sum()),
            },
            "timestamp_min": timestamps.min().isoformat(),
            "timestamp_max": timestamps.max().isoformat(),
        },
        "raw_files": [
            _file_record(config.RAW_DATA_FILE),
            _file_record(config.RAW_LABEL_FILE),
            _file_record(config.RAW_NAMES_FILE),
        ],
        "archive": _file_record(config.RAW_ZIP_FILE),
        "retrieved_utc": datetime.fromtimestamp(
            config.RAW_ZIP_FILE.stat().st_mtime, tz=timezone.utc
        ).isoformat(),
        "provenance_written_utc": datetime.now(tz=timezone.utc).isoformat(),
        "notes": [
            "Raw files are preserved unmodified under data/raw/.",
            "Feature identifiers S000-S589 are neutral placeholders; no physical "
            "sensor identity, unit, or process meaning is claimed.",
        ],
    }
    path = config.META_DIR / "provenance.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
