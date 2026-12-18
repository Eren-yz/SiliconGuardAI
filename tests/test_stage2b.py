"""Stage 2B dashboard tests: validation, inference, ranking, export, pages."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from silicon_guard import config, dashboard, evaluation

ROOT = config.PROJECT_ROOT
APP_PATH = ROOT / "app.py"
REPORT_PATH = ROOT / "reports" / "stage2b_report.md"
SCREENSHOT_DIR = config.ARTIFACT_DIR / "screenshots"
TEMPLATE_PATH = dashboard.TEMPLATE_DIR / dashboard.TEMPLATE_FILENAME


@pytest.fixture(scope="session")
def columns() -> list[str]:
    return dashboard.feature_ids()


@pytest.fixture(scope="session")
def upload_bytes(columns) -> bytes:
    rows = []
    for row_number in range(5):
        rows.append(
            [
                f"{(row_number + 1) * 0.1 + (column_number % 11) * 0.01:.4f}"
                for column_number in range(len(columns))
            ]
        )
    for row_number in range(4):
        rows[row_number][-1] = ""
    rows[4][0] = ""
    return manual_csv(columns, rows)


def manual_csv(columns: list[str], cell_rows: list[list[str]]) -> bytes:
    lines = [",".join(columns)]
    lines.extend(",".join(str(cell) for cell in row) for row in cell_rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def single_row(columns: list[str], value: str = "1.5") -> list[str]:
    return [value] * len(columns)


def open_app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP_PATH), default_timeout=30).run()


def element_text(at) -> str:
    parts = []
    for collection in (
        at.markdown,
        at.caption,
        at.error,
        at.warning,
        at.info,
        at.subheader,
        at.metric,
        at.code,
    ):
        for element in collection:
            value = getattr(element, "value", "")
            label = getattr(element, "label", "")
            parts.append(f"{label} {value}")
    for frame in at.dataframe:
        parts.append(str(frame.value))
    return "\n".join(parts)


def test_template_file_only_and_no_bundled_example(columns):
    assert TEMPLATE_PATH.is_file()
    assert not (dashboard.TEMPLATE_DIR / "scanner_example.csv").exists()
    assert not hasattr(dashboard, "EXAMPLE_FILENAME")
    assert not hasattr(dashboard, "example_csv_bytes")
    assert TEMPLATE_PATH.read_bytes() == dashboard.template_csv_bytes()
    header = TEMPLATE_PATH.read_text(encoding="utf-8").strip().split(",")
    assert header == columns and len(header) == 590
    assert len(TEMPLATE_PATH.read_text(encoding="utf-8").strip().splitlines()) == 1


def test_valid_upload_missing_statistics(columns):
    row_one = single_row(columns, "1.0")
    row_two = ["" if index < 5 else "2.0" for index in range(590)]
    row_three = ["3.0" if index == 0 else "NA" for index in range(590)]
    payload = manual_csv(columns, [row_one, row_two, row_three])
    upload = dashboard.validate_upload_csv(payload)
    assert upload.n_rows == 3 and upload.n_columns == 590
    assert list(upload.row_missing_counts) == [0, 5, 589]
    assert upload.missing_cells == 594
    assert upload.total_cells == 3 * 590
    assert upload.missing_pct == pytest.approx(100 * 594 / (3 * 590))
    assert upload.rows_with_missing == 2
    assert upload.columns_with_missing == 590
    assert upload.excessive_missing_rows == [3]
    assert upload.excessive_missing_columns == columns[1:5]
    assert len(upload.warnings) == 2
    assert any("more than 50% missing" in warning for warning in upload.warnings)
    assert upload.frame.loc[0, "S000"] == 1.0
    assert np.isnan(upload.frame.loc[1, "S004"])
    assert np.isnan(upload.frame.loc[2, "S001"])
    assert upload.frame.loc[2, "S000"] == 3.0


def test_accepts_legitimate_missing_tokens(columns):
    row = single_row(columns, "1.5")
    tokens = ["", "NA", "nan", "N/A", "null", "None", "  ", "1e-3"]
    for index, token in enumerate(tokens):
        row[index] = token
    upload = dashboard.validate_upload_csv(manual_csv(columns, [row]))
    assert upload.n_rows == 1
    for index in range(7):
        assert np.isnan(upload.frame.iloc[0, index])
    assert upload.frame.iloc[0, 7] == pytest.approx(0.001)
    assert upload.missing_cells == 7
    assert upload.excessive_missing_rows == []


def test_rejects_boolean_feature_values_before_scoring(columns):
    for token in ("True", "FALSE", "yes", "No", "T", "f"):
        row = single_row(columns, "1.0")
        row[columns.index("S003")] = token
        with pytest.raises(dashboard.UploadValidationError) as info:
            dashboard.validate_upload_csv(manual_csv(columns, [row]))
        text = str(info.value)
        assert "Boolean feature values found in 1 cell(s)" in text
        assert "S003" in text and token in text
    numeric = single_row(columns, "1.0")
    numeric[columns.index("S003")] = "0"
    upload = dashboard.validate_upload_csv(manual_csv(columns, [numeric]))
    assert upload.frame["S003"].dtype == float
    assert upload.frame.loc[0, "S003"] == 0.0


def test_rejects_duplicate_csv_headers_before_pandas_renaming(columns):
    payload = (",".join(columns + ["S000"]) + "\n" + ",".join(["1.0"] * 591) + "\n").encode("utf-8")
    with pytest.raises(dashboard.UploadValidationError) as info:
        dashboard.validate_upload_csv(payload)
    text = str(info.value)
    assert "Duplicate columns in CSV header" in text
    assert "S000" in text


def test_rejects_duplicate_csv_headers_after_leading_blank_lines(columns):
    payload = ("\n\n   \n" + ",".join(columns + ["S000"]) + "\n" + ",".join(["1.0"] * 591) + "\n").encode("utf-8")
    with pytest.raises(dashboard.UploadValidationError) as info:
        dashboard.validate_upload_csv(payload)
    assert "Duplicate columns in CSV header" in str(info.value)
    assert "S000" in str(info.value)


def test_rejects_duplicate_empty_csv_headers_with_informative_error():
    payload = ("S000,,S002,,\n1,2,3,4,5\n").encode("utf-8")
    with pytest.raises(dashboard.UploadValidationError) as info:
        dashboard.validate_upload_csv(payload)
    text = str(info.value)
    assert "empty column name(s)" in text
    assert "position(s): 2, 4, 5" in text


def test_canonical_feature_frame_validates_dtype_order_and_duplicates(columns):
    values = np.ones((3, len(columns)), dtype=object)
    frame = pd.DataFrame(values, columns=columns, dtype=object)
    canonical = dashboard.canonical_feature_frame(frame)
    assert canonical.dtypes.eq(float).all()
    assert list(canonical.columns) == columns
    with pytest.raises(ValueError, match="in order"):
        dashboard.canonical_feature_frame(canonical[list(reversed(columns))])
    with pytest.raises(ValueError, match="Duplicate feature columns"):
        dashboard.canonical_feature_frame(pd.concat([canonical, canonical[["S000"]]], axis=1))
    boolean = canonical.copy()
    boolean["S001"] = True
    with pytest.raises(ValueError, match="Boolean feature columns"):
        dashboard.canonical_feature_frame(boolean)
    object_boolean = frame.copy()
    object_boolean.loc[1, "S003"] = True
    with pytest.raises(ValueError, match="Boolean feature columns"):
        dashboard.canonical_feature_frame(object_boolean)
    nonnumeric = frame.copy()
    nonnumeric.loc[2, "S002"] = "abc"
    with pytest.raises(ValueError, match="numeric values"):
        dashboard.canonical_feature_frame(nonnumeric)


def test_csv_export_sanitizes_spreadsheet_formulas(upload_bytes):
    upload = dashboard.validate_upload_csv(upload_bytes)
    results = dashboard.build_results(upload, model_key="random_forest").copy()
    payloads = [
        "=1+1",
        "+SUM(A1)",
        "-2+3",
        "@cmd",
        "\t=evil",
        "\r=evil",
        "\n=evil",
        "\x00@cmd",
        " =1+1",
    ]
    results = pd.concat([results] * 2, ignore_index=True).iloc[: len(payloads)].copy()
    results["predicted_class_at_0.5"] = results["predicted_class_at_0.5"].astype(object)
    for index, value in enumerate(payloads):
        results.loc[index, "predicted_class_at_0.5"] = value
    text = dashboard.results_to_csv(results).decode("utf-8")
    exported = pd.read_csv(
        io.StringIO(text, newline=""), dtype=str, keep_default_na=False
    )
    for value, exported_value in zip(payloads, exported["predicted_class_at_0.5"]):
        assert exported_value == "'" + value



def test_missing_checksum_registry_entry_blocks_loading(monkeypatch):
    original = dashboard.read_json

    def tampered_read_json(path):
        payload = original(path)
        if Path(path).name == "checksums.json":
            payload.pop("artifacts/models/best_model.joblib", None)
        return payload

    calls = []

    def spy(*args, **kwargs):
        calls.append(args)
        raise AssertionError("joblib loader must not run without a checksum entry")

    monkeypatch.setattr(dashboard, "read_json", tampered_read_json)
    monkeypatch.setattr(dashboard, "_load_joblib_cached", spy)
    with pytest.raises(dashboard.ModelIntegrityError) as info:
        dashboard.load_verified_model("random_forest")
    assert "Missing mandatory checksum registry entry" in str(info.value)
    assert calls == []


def test_missing_freeze_sha256_blocks_loading(monkeypatch):
    freeze = json.loads(json.dumps(dashboard.load_freeze()))
    del freeze["persisted_pipelines"]["random_forest"]["sha256"]
    calls = []

    def spy(*args, **kwargs):
        calls.append(args)
        raise AssertionError("joblib loader must not run without a freeze digest")

    monkeypatch.setattr(dashboard, "load_freeze", lambda: freeze)
    monkeypatch.setattr(dashboard, "_load_joblib_cached", spy)
    with pytest.raises(dashboard.ModelIntegrityError) as info:
        dashboard.load_verified_model("random_forest")
    assert "no mandatory SHA-256 entry" in str(info.value)
    assert calls == []


def test_missing_freeze_artifact_record_blocks_loading(monkeypatch):
    freeze = json.loads(json.dumps(dashboard.load_freeze()))
    del freeze["persisted_pipelines"]["random_forest"]["artifact"]
    calls = []

    def spy(*args, **kwargs):
        calls.append(args)
        raise AssertionError("joblib loader must not run without an artifact record")

    monkeypatch.setattr(dashboard, "load_freeze", lambda: freeze)
    monkeypatch.setattr(dashboard, "_load_joblib_cached", spy)
    with pytest.raises(dashboard.ModelIntegrityError) as info:
        dashboard.load_verified_model("random_forest")
    assert "no mandatory artifact record" in str(info.value)
    assert calls == []


@pytest.mark.parametrize(
    "artifact",
    [
        "C:evil.joblib",
        "C:/evil.joblib",
        "/absolute/evil.joblib",
        "artifacts/models/../best_model.joblib",
        "artifacts/models/../../outside.joblib",
        r"artifacts\models\..\best_model.joblib",
    ],
)
def test_model_artifact_path_traversal_blocks_loading(monkeypatch, artifact):
    freeze = json.loads(json.dumps(dashboard.load_freeze()))
    freeze["persisted_pipelines"]["random_forest"]["artifact"] = artifact
    calls = []

    def spy(*args, **kwargs):
        calls.append(args)
        raise AssertionError("joblib loader must not run for unsafe model paths")

    monkeypatch.setattr(dashboard, "load_freeze", lambda: freeze)
    monkeypatch.setattr(dashboard, "_load_joblib_cached", spy)
    with pytest.raises(dashboard.ModelIntegrityError):
        dashboard.load_verified_model("random_forest")
    assert calls == []


def test_rejects_missing_required_columns(columns):
    kept = [column for column in columns if column != "S123"]
    row = [cell for index, cell in enumerate(single_row(columns, "1.0")) if columns[index] != "S123"]
    payload = manual_csv(kept, [row])
    with pytest.raises(dashboard.UploadValidationError) as info:
        dashboard.validate_upload_csv(payload)
    message = str(info.value)
    assert "Missing required columns" in message
    assert "S123" in message


def test_rejects_unexpected_columns(columns):
    payload = manual_csv(columns + ["label"], [single_row(columns) + ["1"]])
    with pytest.raises(dashboard.UploadValidationError) as info:
        dashboard.validate_upload_csv(payload)
    assert "Unexpected columns" in str(info.value)
    assert "label" in str(info.value)


def test_rejects_empty_and_header_only_files(columns):
    for payload in (b"", b"  \n \t"):
        with pytest.raises(dashboard.UploadValidationError) as info:
            dashboard.validate_upload_csv(payload)
        assert "empty" in str(info.value).lower()
    header_only = (",".join(columns) + "\n").encode("utf-8")
    with pytest.raises(dashboard.UploadValidationError) as info:
        dashboard.validate_upload_csv(header_only)
    assert "no data rows" in str(info.value)
    bad_encoding = b"\xff\xfe\x00bad"
    with pytest.raises(dashboard.UploadValidationError) as info:
        dashboard.validate_upload_csv(bad_encoding)
    assert "UTF-8" in str(info.value)


def test_rejects_nonnumeric_and_infinity_values(columns):
    row_one = single_row(columns, "1.0")
    row_two = single_row(columns, "2.0")
    row_two[columns.index("S005")] = "abc"
    row_two[columns.index("S007")] = "inf"
    payload = manual_csv(columns, [row_one, row_two])
    with pytest.raises(dashboard.UploadValidationError) as info:
        dashboard.validate_upload_csv(payload)
    text = str(info.value)
    assert "Non-numeric values found in 1 cell(s)" in text
    assert "row 2, S005 = 'abc'" in text
    assert "Non-finite values (infinity) found in 1 cell(s)" in text
    assert "row 2, S007 = 'inf'" in text
    row_three = single_row(columns, "-inf")
    with pytest.raises(dashboard.UploadValidationError) as info:
        dashboard.validate_upload_csv(manual_csv(columns, [row_one, row_three]))
    assert "Non-finite values (infinity)" in str(info.value)


def test_rejects_entirely_missing_rows(columns):
    valid_row = single_row(columns, "1.0")
    missing_row = ["NA"] * len(columns)
    with pytest.raises(dashboard.UploadValidationError) as info:
        dashboard.validate_upload_csv(manual_csv(columns, [valid_row, missing_row]))
    text = str(info.value)
    assert "Entirely missing row(s)" in text
    assert "2" in text


def test_excessive_missing_row_warns_but_scores(columns):
    row = [""] * len(columns)
    row[0] = "1.25"
    upload = dashboard.validate_upload_csv(manual_csv(columns, [row]))
    assert upload.excessive_missing_rows == [1]
    assert any("more than 50% missing" in warning for warning in upload.warnings)
    assert np.isfinite(upload.frame.loc[0, "S000"])
    results = dashboard.build_results(upload, model_key="random_forest")
    assert bool(results.loc[0, "excessive_missing_warning"]) is True
    assert int(results.loc[0, "missing_cells"]) == 589
    assert len(results) == 1


def test_sha256_verification_fails_closed(tmp_path):
    artifact = tmp_path / "trusted.bin"
    artifact.write_bytes(b"trusted payload")
    digest = dashboard.sha256_file(artifact)
    assert dashboard.verify_sha256(artifact, digest, "trusted.bin") == digest
    with pytest.raises(dashboard.ModelIntegrityError) as info:
        dashboard.verify_sha256(artifact, "0" * 64, "trusted.bin")
    assert "SHA-256 mismatch" in str(info.value)
    with pytest.raises(dashboard.ModelIntegrityError) as info:
        dashboard.verify_sha256(tmp_path / "missing.bin", digest, "missing.bin")
    assert "Missing trusted artifact" in str(info.value)


def test_tampered_manifest_blocks_loading_without_reading_joblib(monkeypatch):
    freeze = dashboard.load_freeze()
    tampered = json.loads(json.dumps(freeze))
    tampered["persisted_pipelines"]["random_forest"]["sha256"] = "f" * 64
    calls = []

    def spy(*args, **kwargs):
        calls.append(args)
        raise AssertionError("joblib loader must not run for unverified artifacts")

    monkeypatch.setattr(dashboard, "load_freeze", lambda: tampered)
    monkeypatch.setattr(dashboard, "_load_joblib_cached", spy)
    with pytest.raises(dashboard.ModelIntegrityError) as info:
        dashboard.load_verified_model("random_forest")
    assert "SHA-256 mismatch" in str(info.value)
    assert calls == []


def test_model_catalog_matches_frozen_manifest_and_metadata():
    freeze = dashboard.load_freeze()
    assert tuple(freeze["persisted_pipelines"]) == dashboard.MODEL_ORDER
    assert dashboard.DEFAULT_MODEL == "random_forest"
    assert len(dashboard.MODEL_ORDER) == 5
    labels = [dashboard.model_metadata(key)["label"] for key in dashboard.MODEL_ORDER]
    assert "primary" in labels[0].lower()
    inputs = {key: dashboard.model_metadata(key)["n_inputs"] for key in dashboard.MODEL_ORDER}
    assert inputs == {
        "random_forest": 444,
        "logistic_regression_full": 444,
        "logistic_regression_select20": 20,
        "logistic_regression_select40": 40,
        "logistic_regression_pca95": 159,
    }
    for key in dashboard.MODEL_ORDER:
        record = freeze["persisted_pipelines"][key]
        artifact = ROOT / record["artifact"]
        assert artifact.is_file()
        assert dashboard.sha256_file(artifact) == record["sha256"]
        metadata = dashboard.model_metadata(key)
        assert metadata["sha256"] == record["sha256"]
        assert metadata["variant"] == record["variant"]


def test_all_persisted_models_load_verified_and_cached():
    dashboard.clear_model_cache()
    loaded = []
    for key in dashboard.MODEL_ORDER:
        first = dashboard.load_verified_model(key)
        second = dashboard.load_verified_model(key)
        assert first is second
        assert hasattr(first, "predict_proba")
        assert set(int(value) for value in first.classes_) == {-1, 1}
        loaded.append(first)
    info = dashboard._load_joblib_cached.cache_info()
    assert info.currsize >= len(dashboard.MODEL_ORDER)
    assert info.hits >= len(dashboard.MODEL_ORDER)
    assert len({id(model) for model in loaded}) == len(dashboard.MODEL_ORDER)


def test_scores_thresholds_and_ranks_for_all_models(upload_bytes):
    upload = dashboard.validate_upload_csv(upload_bytes)
    for key in dashboard.MODEL_ORDER:
        pipeline = dashboard.load_verified_model(key)
        results = dashboard.build_results(upload, pipeline=pipeline, model_key=key)
        expected_scores = evaluation.failure_scores(pipeline, upload.frame)
        assert np.allclose(results.sort_values("input_row")["failure_score_uncalibrated"], expected_scores)
        assert results["failure_score_uncalibrated"].between(0.0, 1.0).all()
        ordered = results.sort_values("input_row")
        expected_labels = np.where(expected_scores >= 0.5, config.FAIL_LABEL, config.PASS_LABEL)
        assert ordered["predicted_label_at_0.5"].to_numpy().tolist() == expected_labels.tolist()
        assert set(ordered["predicted_class_at_0.5"]) <= {"pass", "fail"}
        assert ordered["predicted_class_at_0.5"].tolist() == [
            dashboard.model_label(value) for value in expected_labels
        ]
        assert sorted(results["risk_rank"].tolist()) == list(range(1, len(results) + 1))
        ranked = results.sort_values("risk_rank")
        assert ranked["failure_score_uncalibrated"].is_monotonic_decreasing
        assert ranked["input_row"].tolist() == ordered.sort_values(
            "failure_score_uncalibrated", ascending=False, kind="stable"
        )["input_row"].tolist()
    default_results = dashboard.build_results(
        upload, model_key=dashboard.DEFAULT_MODEL
    )
    explicit_results = dashboard.build_results(
        upload, model_key="random_forest", pipeline=dashboard.load_verified_model("random_forest")
    )
    pd.testing.assert_frame_equal(default_results, explicit_results)


def test_ranking_is_deterministic_and_ties_keep_upload_order(columns):
    zero_row = single_row(columns, "0")
    upload = dashboard.validate_upload_csv(manual_csv(columns, [zero_row, zero_row, zero_row]))
    first = dashboard.build_results(upload, model_key="random_forest")
    second = dashboard.build_results(upload, model_key="random_forest")
    pd.testing.assert_frame_equal(first, second)
    scores = first["failure_score_uncalibrated"].to_numpy()
    assert np.all(scores == scores[0])
    ordered = first.sort_values("risk_rank")
    assert ordered["input_row"].tolist() == [1, 2, 3]
    assert ordered["risk_rank"].tolist() == [1, 2, 3]


def test_inspection_budget_schedule_and_flags(upload_bytes):
    assert tuple(evaluation.INSPECTION_BUDGETS) == (0.05, 0.10, 0.20, 0.30)
    for n_rows in (5, 10, 313):
        frame = dashboard.inspection_budget_frame(n_rows)
        assert frame["budget_pct"].tolist() == [5, 10, 20, 30]
        for row, budget in zip(frame.itertuples(), evaluation.INSPECTION_BUDGETS):
            expected = evaluation.inspected_count(n_rows, budget)
            assert row.records_inspected == min(expected, n_rows)
            assert row.share_inspected_pct == pytest.approx(
                100.0 * min(expected, n_rows) / n_rows, abs=0.01
            )
    assert dashboard.inspection_budget_frame(5)["records_inspected"].tolist() == [1, 1, 1, 2]
    upload = dashboard.validate_upload_csv(upload_bytes)
    results = dashboard.build_results(upload, model_key="random_forest")
    budgets = dashboard.inspection_budget_frame(upload.n_rows)
    for row in budgets.itertuples():
        flag = results[f"inspected_at_{row.budget_pct}pct"]
        assert int(flag.sum()) == row.records_inspected
        assert (results.loc[flag, "risk_rank"] <= row.records_inspected).all()
        if row.records_inspected < len(results):
            assert (results.loc[~flag, "risk_rank"] > row.records_inspected).all()


def test_export_csv_roundtrip_and_no_discovery_claims(upload_bytes):
    upload = dashboard.validate_upload_csv(upload_bytes)
    results = dashboard.build_results(upload, model_key="random_forest")
    payload = dashboard.results_to_csv(results)
    assert isinstance(payload, bytes)
    assert dashboard.results_to_csv(results) == payload
    text = payload.decode("utf-8")
    exported = pd.read_csv(io.StringIO(text))
    assert list(exported.columns) == list(dashboard.EXPORT_COLUMNS)
    assert len(exported) == 5
    assert exported["risk_rank"].tolist() == [1, 2, 3, 4, 5]
    assert exported["input_row"].tolist() == results["input_row"].tolist()
    assert np.allclose(
        exported["failure_score_uncalibrated"],
        results["failure_score_uncalibrated"].round(6),
        atol=1e-9,
    )
    assert np.allclose(exported["failure_score_uncalibrated"], results["failure_score_uncalibrated"], atol=1e-5)
    assert exported["predicted_label_at_0.5"].tolist() == results["predicted_label_at_0.5"].tolist()
    assert exported["predicted_class_at_0.5"].tolist() == results["predicted_class_at_0.5"].tolist()
    assert exported["missing_cells"].tolist() == results["missing_cells"].tolist()
    assert exported["missing_pct"].tolist() == results["missing_pct"].tolist()
    assert exported["excessive_missing_warning"].tolist() == results["excessive_missing_warning"].tolist()
    lowered = " ".join(column.lower() for column in exported.columns)
    for forbidden in ("coverage", "lift", "precision", "recall", "y_true", "label_true"):
        assert forbidden not in lowered
    assert "failure_score_uncalibrated" in lowered


def test_theme_and_pinned_streamlit_dependencies():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    matches = re.findall(r"^streamlit==(\d+\.\d+\.\d+)$", requirements, flags=re.MULTILINE)
    assert len(matches) == 1
    import streamlit

    assert matches[0] == streamlit.__version__
    theme = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'base = "dark"' in theme
    assert 'backgroundColor = "#071426"' in theme
    assert 'primaryColor = "#22d3ee"' in theme
    assert "--trusted-host" not in (ROOT / "app.py").read_text(encoding="utf-8")


def test_overview_page_renders_saved_provenance_and_metrics():
    at = open_app()
    assert not at.exception
    text = element_text(at)
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Dataset shape (verified)"] == "1,567 × 590"
    assert metrics["Held-out failures"] == "17 / 313"
    provenance = json.loads((config.META_DIR / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["doi"] in text
    assert "CC BY 4.0" in text
    assert "Exploratory manufacturing data mining" in text or "exploratory manufacturing data mining" in text.lower()
    assert "not a production-ready defect detection system" in text
    assert "Why the primary Random Forest result is weak" in text
    assert "uncalibrated" in text.lower()
    assert "chance-level ranking" in text


def test_scanner_page_template_downloads_and_rejects_bad_upload():
    at = open_app()
    at.switch_page("src/silicon_guard/views/scanner.py").run()
    assert not at.exception
    labels = [button.label for button in at.download_button]
    assert labels == ["Download CSV template (590-feature header)"]
    assert len(at.file_uploader) == 1
    assert len(at.selectbox) == 1
    assert at.selectbox[0].value == "random_forest"
    page_text = element_text(at)
    assert "Uncalibrated" in page_text
    assert "No CSV uploaded yet" in page_text
    assert "No bundled example file is provided" in page_text
    bad = b"S000,S001\n1,2\n"
    at.file_uploader[0].upload("bad.csv", bad, "text/csv").run()
    assert not at.exception
    assert at.error and "Missing required columns" in at.error[0].value
    assert [button.label for button in at.download_button] == [
        "Download CSV template (590-feature header)",
    ]
    assert "Download ranked results CSV" not in [b.label for b in at.download_button]


def test_scanner_page_scores_upload_switches_model_and_exports(upload_bytes):
    at = open_app()
    at.switch_page("src/silicon_guard/views/scanner.py").run()
    at.file_uploader[0].upload("batch.csv", upload_bytes, "text/csv").run()
    assert not at.exception
    assert not at.error
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Rows scored"] == "5"
    assert metrics["Columns"] == "590"
    assert metrics["Missing cells"] == "5 (0.17%)"
    assert any("more than 50% missing" in warning.value for warning in at.warning)
    labels = [button.label for button in at.download_button]
    assert "Download ranked results CSV" in labels
    table_columns = [list(frame.value.columns) for frame in at.dataframe]
    assert any("Failure score (uncalibrated)" in cols and "Risk rank" in cols for cols in table_columns)
    assert any("Top-ranked records flagged for inspection" in cols for cols in table_columns)
    results_frame = next(
        frame.value for frame in at.dataframe if "Risk rank" in frame.value.columns
    )
    assert results_frame["Risk rank"].tolist() == [1, 2, 3, 4, 5]
    assert results_frame["Failure score (uncalibrated)"].between(0, 1).all()
    text = element_text(at).lower()
    assert "uncalibrated" in text
    assert "no failure discovery rate" in text or "no actual defect discovery rate" in text
    random_forest_scores = results_frame["Failure score (uncalibrated)"].to_numpy()
    at.selectbox[0].set_value("logistic_regression_select20").run()
    assert not at.exception
    text_after = element_text(at)
    assert "Logistic Regression - ANOVA-20" in text_after
    assert "lr_select20.joblib" in text_after
    assert "Download ranked results CSV" in [button.label for button in at.download_button]
    results_after = next(
        frame.value for frame in at.dataframe if "Risk rank" in frame.value.columns
    )
    assert results_after["Risk rank"].tolist() == [1, 2, 3, 4, 5]
    assert not np.allclose(
        random_forest_scores, results_after["Failure score (uncalibrated)"].to_numpy()
    )


def test_scanner_page_warns_on_excessive_row_missingness(columns):
    complete_row = single_row(columns, "1.0")
    sparse_row = [""] * len(columns)
    sparse_row[0] = "2.0"
    payload = manual_csv(columns, [complete_row, sparse_row])
    at = open_app()
    at.switch_page("src/silicon_guard/views/scanner.py").run()
    at.file_uploader[0].upload("sparse.csv", payload, "text/csv").run()
    assert not at.exception
    assert not at.error
    assert any(
        "row(s) have more than 50% missing" in warning.value for warning in at.warning
    )
    assert "Download ranked results CSV" in [button.label for button in at.download_button]
    results = next(frame.value for frame in at.dataframe if "Risk rank" in frame.value.columns)
    sparse = results[results["Input row"] == 2].iloc[0]
    assert bool(sparse[">50% missing"]) is True
    assert int(sparse["Missing cells"]) == 589


def test_feature_intelligence_page_renders_saved_feature_analysis():
    at = open_app()
    at.switch_page("src/silicon_guard/views/features.py").run()
    assert not at.exception
    analysis = json.loads(
        (dashboard.EVAL_DIR / "feature_analysis.json").read_text(encoding="utf-8")
    )
    text = element_text(at)
    assert "590 → 566 → 444" in text
    assert "ANOVA-20" in text and "ANOVA-40" in text
    assert "PCA-95" in text
    assert ", ".join(analysis["anova20_ids"]) in text
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["PCA components kept"] == str(analysis["pca95"]["components"])
    assert metrics["Variance explained"] == f"{analysis['pca95']['explained_variance_sum'] * 100:.2f}%"
    assert metrics["Input features before PCA"] == str(analysis["pca95"]["input_features"])
    top_id = analysis["random_forest_top_features"][0]["feature_id"]
    assert top_id in text
    assert "no physical" in text.lower() or "not assigned physical" in text.lower()
    assert all(
        re.fullmatch(r"S\d{3}", item["feature_id"])
        for item in analysis["random_forest_top_features"]
    )


def test_model_analysis_page_renders_saved_metrics_and_caveats():
    at = open_app()
    at.switch_page("src/silicon_guard/views/analysis.py").run()
    assert not at.exception
    text = element_text(at)
    heldout = pd.read_csv(dashboard.EVAL_DIR / "heldout_metrics.csv").set_index("model")
    risk = pd.read_csv(dashboard.EVAL_DIR / "risk_budgets.csv")
    bootstrap = pd.read_csv(dashboard.EVAL_DIR / "bootstrap_intervals.csv")
    rf = heldout.loc["random_forest"]
    assert f"{rf['average_precision']:.3f}" in text
    assert f"{rf['roc_auc']:.3f}" in text
    for lift in risk["lift"]:
        assert f"{lift:.2f}x" in text
    rf_boot = bootstrap[(bootstrap["model"] == "random_forest") & (bootstrap["metric"] == "average_precision")].iloc[0]
    assert f"[{rf_boot['bootstrap_lower']:.3f}, {rf_boot['bootstrap_upper']:.3f}]" in text
    assert "Why the primary Random Forest degraded" in text
    assert "only 17 held-out failures" in text.lower()
    assert "LR ANOVA-20 is a comparative finding, not a new primary model" in text
    assert "logistic_regression_select20" in text or "Logistic Regression (ANOVA-20)" in text
    assert "random" in text.lower() and "chronological" in text.lower()


def test_application_report_and_screenshots_exist():
    assert REPORT_PATH.is_file()
    report = REPORT_PATH.read_text(encoding="utf-8")
    for keyword in ("Overview", "Defect Scanner", "Feature Intelligence", "Model Analysis", "TLS"):
        assert keyword.lower() in report.lower()
    expected = (
        "stage2b_overview.png",
        "stage2b_scanner.png",
        "stage2b_features.png",
        "stage2b_analysis.png",
    )
    for name in expected:
        path = SCREENSHOT_DIR / name
        assert path.is_file(), name
        assert path.stat().st_size > 5_000, name
    assert not (SCREENSHOT_DIR / "stage2b_scanner_results.png").exists()
    assert not (SCREENSHOT_DIR / "stage3_small_viewport.png").exists()
