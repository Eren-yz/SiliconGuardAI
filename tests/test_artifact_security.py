"""Trusted model artifact path and checksum regression tests."""

from __future__ import annotations

import hashlib
import json

import pytest

from silicon_guard import artifact_security, config, evaluation


def test_resolve_model_artifact_accepts_trusted_relative_paths(tmp_path):
    model_root = tmp_path / "artifacts" / "models"
    model_root.mkdir(parents=True)
    artifact = model_root / "best_model.joblib"
    artifact.write_bytes(b"payload")
    assert artifact_security.resolve_model_artifact(
        "artifacts/models/best_model.joblib", model_dir=model_root
    ) == artifact.resolve()
    assert artifact_security.resolve_model_artifact(
        "best_model.joblib", model_dir=model_root
    ) == artifact.resolve()


@pytest.mark.parametrize(
    "artifact",
    [
        "C:evil.joblib",
        "C:/evil.joblib",
        "/absolute/evil.joblib",
        "../best_model.joblib",
        "artifacts/models/../best_model.joblib",
        "artifacts/models/../../outside.joblib",
        r"artifacts\models\..\best_model.joblib",
    ],
)
def test_resolve_model_artifact_rejects_unsafe_paths(tmp_path, artifact):
    model_root = tmp_path / "artifacts" / "models"
    model_root.mkdir(parents=True)
    (tmp_path / "outside.joblib").write_bytes(b"outside")
    with pytest.raises(artifact_security.ModelIntegrityError):
        artifact_security.resolve_model_artifact(artifact, model_dir=model_root)


def test_load_verified_pipeline_checks_registry_before_joblib(tmp_path, monkeypatch):
    model_root = tmp_path / "artifacts" / "models"
    model_root.mkdir(parents=True)
    artifact = model_root / "best_model.joblib"
    digest = b"trusted payload"
    artifact.write_bytes(digest)
    expected = hashlib.sha256(digest).hexdigest()
    calls = []
    monkeypatch.setattr(
        artifact_security.joblib, "load", lambda path: calls.append(path) or object()
    )
    with pytest.raises(artifact_security.ModelIntegrityError, match="Missing mandatory checksum"):
        artifact_security.load_verified_pipeline(
            "artifacts/models/best_model.joblib",
            expected,
            {},
            model_dir=model_root,
        )
    assert calls == []

    with pytest.raises(artifact_security.ModelIntegrityError, match="SHA-256 mismatch"):
        artifact_security.load_verified_pipeline(
            "artifacts/models/best_model.joblib",
            "0" * 64,
            {"artifacts/models/best_model.joblib": "0" * 64},
            model_dir=model_root,
        )
    assert calls == []

    loaded = artifact_security.load_verified_pipeline(
        "artifacts/models/best_model.joblib",
        expected,
        {"artifacts/models/best_model.joblib": expected},
        model_dir=model_root,
    )
    assert loaded is not None
    assert calls == [artifact.resolve()]


def _write_evaluation_manifests(tmp_path, freeze, checksums):
    (tmp_path / "stage2a_freeze.json").write_text(
        json.dumps(freeze), encoding="utf-8"
    )
    (tmp_path / "checksums.json").write_text(
        json.dumps(checksums), encoding="utf-8"
    )


def test_evaluation_loader_enforces_checksum_registry_and_paths(tmp_path, monkeypatch):
    freeze = json.loads(
        (config.META_DIR / "stage2a_freeze.json").read_text(encoding="utf-8")
    )
    checksums = json.loads(
        (config.META_DIR / "checksums.json").read_text(encoding="utf-8")
    )
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    monkeypatch.setattr(config, "META_DIR", meta_dir)
    calls = []
    monkeypatch.setattr(
        artifact_security.joblib,
        "load",
        lambda path: calls.append(path) or object(),
    )

    missing_registry = dict(checksums)
    missing_registry.pop("artifacts/models/best_model.joblib")
    _write_evaluation_manifests(meta_dir, freeze, missing_registry)
    with pytest.raises(
        artifact_security.ModelIntegrityError, match="Missing mandatory checksum"
    ):
        evaluation.load_frozen_pipelines(config.MODEL_DIR)
    assert calls == []

    traversal = json.loads(json.dumps(freeze))
    traversal["persisted_pipelines"]["random_forest"]["artifact"] = (
        "artifacts/models/../best_model.joblib"
    )
    _write_evaluation_manifests(meta_dir, traversal, checksums)
    with pytest.raises(artifact_security.ModelIntegrityError, match="unsafe traversal"):
        evaluation.load_frozen_pipelines(config.MODEL_DIR)
    assert calls == []

    mismatch = json.loads(json.dumps(freeze))
    mismatch["persisted_pipelines"]["random_forest"]["sha256"] = "f" * 64
    _write_evaluation_manifests(meta_dir, mismatch, checksums)
    with pytest.raises(artifact_security.ModelIntegrityError, match="SHA-256 mismatch"):
        evaluation.load_frozen_pipelines(config.MODEL_DIR)
    assert calls == []
