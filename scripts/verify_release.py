"""Stage 3 release verification: frozen checksums, model loading, example scoring."""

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

    example = (dashboard.TEMPLATE_DIR / dashboard.EXAMPLE_FILENAME).read_bytes()
    validated = dashboard.validate_upload_csv(example)
    model_rows: dict[str, list[float]] = {}
    for model_key in dashboard.MODEL_ORDER:
        pipeline = dashboard.load_verified_model(model_key)
        results = dashboard.build_results(validated, pipeline=pipeline, model_key=model_key)
        scores = [round(float(value), 6) for value in results["failure_score_uncalibrated"]]
        if len(results) != 5 or results["risk_rank"].tolist() != [1, 2, 3, 4, 5]:
            raise ValueError(f"Unexpected ranking for {model_key}")
        if not all(0.0 <= score <= 1.0 for score in scores):
            raise ValueError(f"Invalid scores for {model_key}")
        model_rows[model_key] = scores

    summary = {
        "stage1_manifest_entries": stage1_entries,
        "stage2a_manifest_entries": stage2a_entries,
        "freeze_pins": freeze_pins,
        "raw_zip_sha256_verified": True,
        "example_rows_scored": validated.n_rows,
        "feature_columns": len(expected_features),
        "models_verified": len(model_rows),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
