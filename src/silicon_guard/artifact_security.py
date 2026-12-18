"""Trusted model artifact path resolution and checksum verification."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import joblib

from . import config


class ModelIntegrityError(RuntimeError):
    """Raised when a persisted artifact fails path or SHA-256 verification."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_model_artifact(artifact_path: str | Path, model_dir: Path | None = None) -> Path:
    """Resolve a model artifact inside the trusted ``artifacts/models`` directory.

    Absolute paths, Windows drive-relative paths (``C:evil.joblib``), parent
    traversal, and paths that resolve outside the trusted model directory are
    rejected before any file is read or loaded.
    """
    root = Path(model_dir or config.MODEL_DIR).resolve()
    raw_text = str(artifact_path).replace("\\", "/")
    raw = Path(raw_text)
    if (
        not raw_text
        or raw_text.startswith("/")
        or re.match(r"^[A-Za-z]:", raw_text)
        or raw.is_absolute()
        or raw.drive
        or raw.root
    ):
        raise ModelIntegrityError(
            f"Model artifact path must be relative to the trusted model directory: {artifact_path}"
        )
    parts = raw_text.split("/")
    if parts[:2] == ["artifacts", "models"]:
        parts = parts[2:]
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ModelIntegrityError(
            f"Model artifact path contains unsafe traversal: {artifact_path}"
        )
    candidate = root.joinpath(*parts).resolve()
    if candidate == root or root not in candidate.parents:
        raise ModelIntegrityError(
            f"Model artifact path escapes the trusted model directory: {artifact_path}"
        )
    return candidate


def verify_model_checksum(
    path: Path,
    expected_sha256: str | None,
    artifact_key: str,
    checksums: dict[str, str],
) -> str:
    """Require an artifact record, registry entry, and matching SHA-256 digest."""
    if not expected_sha256:
        raise ModelIntegrityError(f"Model artifact has no mandatory SHA-256 entry: {artifact_key}")
    if artifact_key not in checksums:
        raise ModelIntegrityError(
            f"Missing mandatory checksum registry entry for {artifact_key}"
        )
    path = Path(path)
    if not path.is_file():
        raise ModelIntegrityError(f"Missing trusted artifact: {artifact_key}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ModelIntegrityError(
            f"SHA-256 mismatch for {artifact_key}: expected {expected_sha256[:12]}..., "
            f"computed {actual[:12]}..."
        )
    if checksums[artifact_key] != actual:
        raise ModelIntegrityError(f"Checksum registry mismatch for {artifact_key}")
    return actual


def load_verified_pipeline(
    artifact_path: str | Path,
    expected_sha256: str | None,
    checksums: dict[str, str],
    model_dir: Path | None = None,
):
    """Resolve, checksum-verify, then load a trusted joblib pipeline."""
    path = resolve_model_artifact(artifact_path, model_dir=model_dir)
    verify_model_checksum(path, expected_sha256, str(artifact_path), checksums)
    return joblib.load(path)
