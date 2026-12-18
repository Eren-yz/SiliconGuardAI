"""Stage 3 release verification: frozen checksums, ZIP digest, and model loading."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from silicon_guard import config, dashboard, dataset  # noqa: E402


def verify_manifest(relative_path: str) -> int:
    manifest = json.loads((ROOT / relative_path).read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(relative)
        actual = dashboard.sha256_file(path)
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
    return len(manifest)


def main() -> int:
    stage1_entries = verify_manifest("artifacts/metadata/checksums.json")
    stage2a_entries = verify_manifest("artifacts/metadata/stage2a_checksums.json")

    freeze = dashboard.load_freeze()
    freeze_pins = 0
    for name, record in freeze["persisted_pipelines"].items():
        path = ROOT / record["artifact"]
        if dashboard.sha256_file(path) != record["sha256"]:
            raise ValueError(f"Model checksum mismatch: {name}")
        freeze_pins += 1
    split = freeze["frozen_inputs"]["split"]
    if dashboard.sha256_file(ROOT / split["path"]) != split["sha256"]:
        raise ValueError("Split checksum mismatch")
    freeze_pins += 1
    for record in freeze["frozen_inputs"]["raw_files"]:
        if dashboard.sha256_file(ROOT / record["path"]) != record["sha256"]:
            raise ValueError(f"Raw checksum mismatch: {record['path']}")
        freeze_pins += 1
    dataset.verify_zip_digest(config.RAW_ZIP_FILE)

    expected_features = dashboard.feature_ids()
    template_reader = csv.reader(
        io.StringIO((dashboard.TEMPLATE_DIR / dashboard.TEMPLATE_FILENAME).read_text(encoding="utf-8"))
    )
    template_header = next(template_reader)
    if template_header != expected_features or len(expected_features) != 590:
        raise ValueError("Template schema mismatch")

    model_keys: list[str] = []
    for model_key in dashboard.MODEL_ORDER:
        pipeline = dashboard.load_verified_model(model_key)
        if not hasattr(pipeline, "predict_proba"):
            raise ValueError(f"Loaded artifact is not a classifier pipeline: {model_key}")
        model_keys.append(model_key)

    summary = {
        "stage1_manifest_entries": stage1_entries,
        "stage2a_manifest_entries": stage2a_entries,
        "freeze_pins": freeze_pins,
        "raw_zip_sha256_verified": True,
        "feature_columns": len(expected_features),
        "models_verified": len(model_keys),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
