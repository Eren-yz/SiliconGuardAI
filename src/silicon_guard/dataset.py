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


def verify_zip_digest(path: Path, expected_sha256: str = config.RAW_ZIP_SHA256) -> str:
    """Verify the downloaded archive before any extraction."""
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError(
            f"SECOM archive checksum mismatch: expected {expected_sha256[:12]}..., "
            f"computed {digest[:12]}..."
        )
    return digest


def safe_extract_zip(
    archive_path: Path,
    target_dir: Path,
    expected_members: tuple[str, ...] = config.RAW_ARCHIVE_MEMBERS,
) -> list[Path]:
    """Extract only expected members after rejecting unsafe archive paths."""
    target_dir = Path(target_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(archive_path) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"Corrupt member in SECOM archive: {corrupt}")
        for member in archive.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe archive member path: {member.filename}")
            destination = (target_dir / member_path).resolve()
            if destination != target_dir and target_dir not in destination.parents:
                raise ValueError(f"Archive member escapes target directory: {member.filename}")
        missing = [name for name in expected_members if name not in archive.namelist()]
        if missing:
            raise ValueError(f"SECOM archive is missing expected members: {missing}")
        for name in expected_members:
            destination = target_dir / name
            with archive.open(name) as source, open(destination, "wb") as output:
                shutil.copyfileobj(source, output)
            extracted.append(destination)
    return extracted


def download_raw(force: bool = False) -> Path:
    """Download and checksum-verify the official UCI archive."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if config.RAW_ZIP_FILE.exists() and not force:
        verify_zip_digest(config.RAW_ZIP_FILE)
        return config.RAW_ZIP_FILE
    with urllib.request.urlopen(config.DATASET_URL, timeout=120) as response:
        config.RAW_ZIP_FILE.write_bytes(response.read())
    verify_zip_digest(config.RAW_ZIP_FILE)
    return config.RAW_ZIP_FILE


def ensure_raw_files() -> None:
    """Extract the raw files safely, downloading and verifying when required."""
    if config.RAW_DATA_FILE.exists() and config.RAW_LABEL_FILE.exists():
        return
    download_raw()
    safe_extract_zip(config.RAW_ZIP_FILE, config.RAW_DIR)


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
