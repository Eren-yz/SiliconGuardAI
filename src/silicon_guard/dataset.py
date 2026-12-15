"""Dataset acquisition, provenance recording, and loading.

The raw SECOM files are treated as immutable inputs. Feature identifiers are
neutral (``S000`` ... ``S589``) because the dataset publishes no physical
sensor names, units, or process descriptions.
"""

from __future__ import annotations

import hashlib
import json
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


def download_raw(force: bool = False) -> Path:
    """Download the official UCI archive if it is not already present."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if config.RAW_ZIP_FILE.exists() and not force:
        return config.RAW_ZIP_FILE
    with urllib.request.urlopen(config.DATASET_URL, timeout=120) as response:
        config.RAW_ZIP_FILE.write_bytes(response.read())
    return config.RAW_ZIP_FILE


def ensure_raw_files() -> None:
    """Extract the raw files, downloading the archive when required."""
    if config.RAW_DATA_FILE.exists() and config.RAW_LABEL_FILE.exists():
        return
    download_raw()
    with zipfile.ZipFile(config.RAW_ZIP_FILE) as archive:
        archive.extractall(config.RAW_DIR)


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
