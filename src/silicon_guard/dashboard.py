"""Stage 2B dashboard core: trusted artifacts, validation, scoring, ranking, export.

Everything here is pure Python (no Streamlit imports) so the validation,
inference, ranking, and export logic can be tested directly. Persisted models
are loaded only after SHA-256 verification against the frozen Stage 2A manifest
and Stage 1 schema metadata. Scores are uncalibrated rankings from the frozen
pipelines; the default 0.5 threshold is never tuned here.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, dataset, evaluation

EVAL_DIR = config.ARTIFACT_DIR / "evaluation"
TEMPLATE_DIR = config.ARTIFACT_DIR / "templates"
TEMPLATE_FILENAME = "scanner_template.csv"
EXAMPLE_FILENAME = "scanner_example.csv"
THRESHOLD = evaluation.THRESHOLD
DEFAULT_MODEL = "random_forest"
MAX_CELL_ERRORS = 10

MODEL_ORDER = (
    "random_forest",
    "logistic_regression_full",
    "logistic_regression_select20",
    "logistic_regression_select40",
    "logistic_regression_pca95",
)

MODEL_CATALOG: dict[str, dict] = {
    "random_forest": {
        "label": "Random Forest (primary, preselected)",
        "short_label": "Random Forest",
        "variant": "full",
    },
    "logistic_regression_full": {
        "label": "Logistic Regression - all 444 features",
        "short_label": "Logistic Regression (full)",
        "variant": "full",
    },
    "logistic_regression_select20": {
        "label": "Logistic Regression - ANOVA-20",
        "short_label": "Logistic Regression (ANOVA-20)",
        "variant": "select20",
    },
    "logistic_regression_select40": {
        "label": "Logistic Regression - ANOVA-40",
        "short_label": "Logistic Regression (ANOVA-40)",
        "variant": "select40",
    },
    "logistic_regression_pca95": {
        "label": "Logistic Regression - PCA-95 (159 components)",
        "short_label": "Logistic Regression (PCA-95)",
        "variant": "pca95",
    },
}

MISSING_TOKENS = frozenset({"", "NA", "NAN", "N/A", "NULL", "NONE"})
BOOLEAN_TOKENS = frozenset({"TRUE", "FALSE", "T", "F", "YES", "NO"})
CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
EXPORT_COLUMNS = (
    "input_row",
    "risk_rank",
    "failure_score_uncalibrated",
    "predicted_label_at_0.5",
    "predicted_class_at_0.5",
    "missing_cells",
    "missing_pct",
    "excessive_missing_warning",
    "inspected_at_5pct",
    "inspected_at_10pct",
    "inspected_at_20pct",
    "inspected_at_30pct",
)


class UploadValidationError(ValueError):
    """Raised when an uploaded CSV violates the 590-feature input contract."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = [str(message) for message in errors]
        super().__init__("; ".join(self.errors))


class ModelIntegrityError(RuntimeError):
    """Raised when a persisted artifact fails SHA-256 verification."""


@dataclass
class ValidatedUpload:
    frame: pd.DataFrame
    n_rows: int
    n_columns: int
    total_cells: int
    missing_cells: int
    missing_pct: float
    rows_with_missing: int
    columns_with_missing: int
    row_missing_counts: pd.Series
    excessive_missing_rows: list[int] = field(default_factory=list)
    excessive_missing_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    return dataset.sha256_file(Path(path))


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_freeze() -> dict:
    return read_json(config.META_DIR / "stage2a_freeze.json")


def load_schema() -> dict:
    return read_json(config.META_DIR / "feature_schema.json")


def feature_ids() -> list[str]:
    return list(load_schema()["raw_feature_ids"])


def _preview(items: list[str], limit: int = 8) -> str:
    shown = ", ".join(str(item) for item in items[:limit])
    if len(items) > limit:
        shown += f", ... (+{len(items) - limit} more)"
    return shown


def verify_sha256(path: Path, expected_sha256: str, label: str) -> str:
    """Verify a file against an expected digest, failing closed."""
    path = Path(path)
    if not path.is_file():
        raise ModelIntegrityError(f"Missing trusted artifact: {label} ({path})")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ModelIntegrityError(
            f"SHA-256 mismatch for {label}: expected {expected_sha256[:12]}..., "
            f"computed {actual[:12]}..."
        )
    return actual


def verify_model_artifact(model_key: str) -> tuple[Path, str]:
    """Cross-check the frozen manifest, schema metadata, and checksums.json."""
    if model_key not in MODEL_CATALOG:
        raise KeyError(f"Unknown model key: {model_key}")
    freeze = load_freeze()
    schema = load_schema()
    record = freeze["persisted_pipelines"].get(model_key)
    if record is None:
        raise ModelIntegrityError(f"Model {model_key} is not in the frozen manifest")
    if not record.get("sha256"):
        raise ModelIntegrityError(f"Model {model_key} has no mandatory SHA-256 entry")
    path = config.PROJECT_ROOT / record["artifact"]
    actual = verify_sha256(path, record["sha256"], record["artifact"])

    variant = MODEL_CATALOG[model_key]["variant"]
    schema_record = (
        schema["best_model"] if model_key == "random_forest" else schema["variants"][variant]
    )
    if schema_record.get("sha256") != actual:
        raise ModelIntegrityError(
            f"Schema metadata SHA-256 mismatch for {record['artifact']}"
        )
    if schema_record.get("pipeline_artifact") != record["artifact"]:
        raise ModelIntegrityError(
            f"Schema artifact path mismatch for {record['artifact']}"
        )
    checksums = read_json(config.META_DIR / "checksums.json")
    if record["artifact"] not in checksums:
        raise ModelIntegrityError(
            f"Missing mandatory checksum registry entry for {record['artifact']}"
        )
    if checksums[record["artifact"]] != actual:
        raise ModelIntegrityError(
            f"Checksum registry mismatch for {record['artifact']}"
        )
    return path, actual


@lru_cache(maxsize=8)
def _load_joblib_cached(path: str, verified_sha256: str):
    import joblib

    return joblib.load(path)


def clear_model_cache() -> None:
    _load_joblib_cached.cache_clear()


def load_verified_model(model_key: str):
    """Verify checksums on every call, then return the cached trusted pipeline."""
    path, digest = verify_model_artifact(model_key)
    return _load_joblib_cached(str(path), digest)


def model_metadata(model_key: str) -> dict:
    if model_key not in MODEL_CATALOG:
        raise KeyError(f"Unknown model key: {model_key}")
    freeze = load_freeze()
    schema = load_schema()
    catalog = MODEL_CATALOG[model_key]
    frozen = freeze["persisted_pipelines"][model_key]
    variant = catalog["variant"]
    schema_record = (
        schema["best_model"] if model_key == "random_forest" else schema["variants"][variant]
    )
    return {
        "key": model_key,
        "label": catalog["label"],
        "short_label": catalog["short_label"],
        "variant": variant,
        "artifact": frozen["artifact"],
        "sha256": frozen["sha256"],
        "n_inputs": int(schema_record["n_model_inputs"]),
        "params": schema_record.get("params", {}),
    }


def _read_csv_text(text: str, errors: list[str]) -> pd.DataFrame | None:
    if not text.strip():
        errors.append("Uploaded file is empty.")
        return None
    try:
        return pd.read_csv(
            io.StringIO(text),
            dtype=str,
            keep_default_na=False,
            na_filter=False,
        )
    except pd.errors.EmptyDataError:
        errors.append("Uploaded file is empty.")
    except pd.errors.ParserError as exc:
        errors.append(f"Unable to parse CSV: {exc}")
    return None


def _raw_header_columns(text: str) -> list[str] | None:
    """Read the raw CSV header before pandas can rename duplicate columns."""
    try:
        header = next(csv.reader(io.StringIO(text)))
    except (StopIteration, csv.Error):
        return None
    return [str(column).strip() for column in header]


def validate_upload_csv(
    payload: bytes | str,
    expected_features: list[str] | None = None,
    row_column_threshold: float = config.MISSING_COLUMN_THRESHOLD,
) -> ValidatedUpload:
    """Validate a CSV against the exact original 590-feature schema."""
    errors: list[str] = []
    if isinstance(payload, bytes):
        if not payload:
            raise UploadValidationError(["Uploaded file is empty."])
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UploadValidationError(["File must be UTF-8 encoded CSV text."]) from exc
    elif isinstance(payload, str):
        text = payload.lstrip("\ufeff")
    else:
        raise TypeError("payload must be bytes or str")

    if not text.strip():
        raise UploadValidationError(["Uploaded file is empty."])

    raw_header = _raw_header_columns(text)
    if raw_header is not None:
        duplicate_header = sorted(
            {column for column in raw_header if raw_header.count(column) > 1}
        )
        if duplicate_header:
            raise UploadValidationError(
                [
                    f"Duplicate columns in CSV header ({len(duplicate_header)}): "
                    f"{_preview(duplicate_header)}"
                ]
            )

    frame = _read_csv_text(text, errors)
    if frame is None:
        raise UploadValidationError(errors)

    expected = list(expected_features) if expected_features else feature_ids()
    if len(expected) != len(set(expected)):
        raise ValueError("expected_features must not contain duplicate column names")
    columns = [str(column).strip() for column in frame.columns]
    if len(columns) != len(set(columns)):
        duplicates = sorted({column for column in columns if columns.count(column) > 1})
        errors.append(f"Duplicate columns ({len(duplicates)}): {_preview(duplicates)}")
    expected_set = set(expected)
    present_set = set(columns)
    missing = [column for column in expected if column not in present_set]
    unexpected = [column for column in columns if column not in expected_set]
    if missing:
        errors.append(f"Missing required columns ({len(missing)}): {_preview(missing)}")
    if unexpected:
        errors.append(f"Unexpected columns ({len(unexpected)}): {_preview(unexpected)}")
    if errors:
        raise UploadValidationError(errors)
    if len(frame) == 0:
        raise UploadValidationError(["CSV contains no data rows."])

    frame.columns = columns
    frame = frame[expected].copy()
    frame = frame.reset_index(drop=True)
    n_rows = len(frame)
    n_columns = len(expected)
    flat = pd.Series(
        frame.to_numpy(dtype=object).ravel(order="C"), dtype=object
    ).astype(str).str.strip()
    flat_upper = flat.str.upper()
    missing_flat = flat_upper.isin(MISSING_TOKENS)
    numeric_flat = pd.to_numeric(flat.where(~missing_flat), errors="coerce")
    numeric_values = numeric_flat.to_numpy(dtype=float)
    missing_values = missing_flat.to_numpy(dtype=bool)
    boolean_values = (~missing_values) & flat_upper.isin(BOOLEAN_TOKENS).to_numpy(dtype=bool)
    invalid_values = (~missing_values) & (~boolean_values) & np.isnan(numeric_values)
    nonfinite_values = (
        (~missing_values)
        & (~boolean_values)
        & (~invalid_values)
        & (~np.isfinite(numeric_values))
    )
    boolean_rows: list[str] = []
    boolean_count = int(boolean_values.sum())
    for position in np.flatnonzero(boolean_values)[:MAX_CELL_ERRORS]:
        boolean_rows.append(
            f"row {int(position) // n_columns + 1}, {expected[int(position) % n_columns]} "
            f"= {flat.iloc[position]!r}"
        )
    nonnumeric: list[str] = []
    nonnumeric_count = int(invalid_values.sum())
    for position in np.flatnonzero(invalid_values)[:MAX_CELL_ERRORS]:
        nonnumeric.append(
            f"row {int(position) // n_columns + 1}, {expected[int(position) % n_columns]} "
            f"= {flat.iloc[position]!r}"
        )
    nonfinite: list[str] = []
    nonfinite_count = int(nonfinite_values.sum())
    for position in np.flatnonzero(nonfinite_values)[:MAX_CELL_ERRORS]:
        nonfinite.append(
            f"row {int(position) // n_columns + 1}, {expected[int(position) % n_columns]} "
            f"= {flat.iloc[position]!r}"
        )
    if boolean_count:
        errors.append(
            f"Boolean feature values found in {boolean_count} cell(s) (use 0/1 numbers instead): "
            + "; ".join(boolean_rows)
        )
    if nonnumeric_count:
        errors.append(
            f"Non-numeric values found in {nonnumeric_count} cell(s): "
            + "; ".join(nonnumeric)
        )
    if nonfinite_count:
        errors.append(
            f"Non-finite values (infinity) found in {nonfinite_count} cell(s): "
            + "; ".join(nonfinite)
        )
    if errors:
        raise UploadValidationError(errors)

    clean = pd.DataFrame(
        numeric_values.reshape(n_rows, n_columns),
        columns=expected,
    ).astype(float)
    row_missing_counts = clean.isna().sum(axis=1).astype(int)
    all_missing_positions = np.flatnonzero(
        (row_missing_counts == len(expected)).to_numpy()
    )
    if len(all_missing_positions):
        rows = [int(position) + 1 for position in all_missing_positions]
        errors.append(
            "Entirely missing row(s) rejected (data row numbers): "
            + ", ".join(str(row) for row in rows[:MAX_CELL_ERRORS])
            + (f", ... (+{len(rows) - MAX_CELL_ERRORS} more)" if len(rows) > MAX_CELL_ERRORS else "")
        )
        raise UploadValidationError(errors)

    total_cells = int(clean.size)
    missing_cells = int(row_missing_counts.sum())
    missing_pct = 100.0 * missing_cells / total_cells
    row_missing_pct = row_missing_counts.to_numpy(dtype=float) / len(expected)
    excessive_rows = [
        int(position) + 1
        for position in np.flatnonzero(row_missing_pct > row_column_threshold)
    ]
    column_missing_ratio = clean.isna().mean(axis=0)
    excessive_columns = [
        str(column)
        for column in column_missing_ratio.index
        if float(column_missing_ratio[column]) > row_column_threshold
    ]
    warnings = []
    if excessive_rows:
        preview = ", ".join(str(row) for row in excessive_rows[:10])
        if len(excessive_rows) > 10:
            preview += ", ..."
        warnings.append(
            f"{len(excessive_rows)} row(s) have more than "
            f"{row_column_threshold:.0%} missing values (data rows: {preview}). "
            "Their scores rely mostly on training-median imputation and should be "
            "interpreted with caution."
        )
    if excessive_columns:
        warnings.append(
            f"{len(excessive_columns)} column(s) are more than "
            f"{row_column_threshold:.0%} missing in this upload "
            f"({_preview(excessive_columns)}). The frozen pipeline does not drop "
            "columns based on upload data; those cells are median-imputed."
        )
    return ValidatedUpload(
        frame=clean,
        n_rows=n_rows,
        n_columns=len(expected),
        total_cells=total_cells,
        missing_cells=missing_cells,
        missing_pct=missing_pct,
        rows_with_missing=int((row_missing_counts > 0).sum()),
        columns_with_missing=int((column_missing_ratio > 0).sum()),
        row_missing_counts=row_missing_counts,
        excessive_missing_rows=excessive_rows,
        excessive_missing_columns=excessive_columns,
        warnings=warnings,
    )


def inspection_budget_frame(n_rows: int) -> pd.DataFrame:
    """Inspection budget sizes for an unlabeled upload (no discovery rates)."""
    rows = []
    for budget in evaluation.INSPECTION_BUDGETS:
        inspected = evaluation.inspected_count(n_rows, budget)
        rows.append(
            {
                "budget": float(budget),
                "budget_pct": int(round(budget * 100)),
                "records_inspected": int(min(inspected, n_rows)),
                "share_inspected_pct": round(100.0 * min(inspected, n_rows) / n_rows, 2),
            }
        )
    return pd.DataFrame(rows)


def canonical_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate feature columns and return a canonical float DataFrame."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Feature input must be a pandas DataFrame")
    if frame.columns.duplicated().any():
        duplicates = sorted(set(frame.columns[frame.columns.duplicated()]))
        raise ValueError(f"Duplicate feature columns are not allowed: {_preview(duplicates)}")
    expected = feature_ids()
    if list(frame.columns) != expected:
        raise ValueError("Feature columns must match the 590-column schema S000-S589 in order")
    boolean_columns = [
        str(column)
        for column in frame.select_dtypes(include=["bool", "boolean"]).columns
    ]
    if boolean_columns:
        raise ValueError(
            "Boolean feature columns are not allowed: " + _preview(boolean_columns)
        )
    try:
        canonical = frame.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Feature columns must contain numeric values") from exc
    if not np.isfinite(canonical.to_numpy(dtype=float)[~canonical.isna().to_numpy()]).all():
        raise ValueError("Feature values must be finite numbers or missing")
    return canonical


def build_results(
    validated: ValidatedUpload,
    pipeline=None,
    model_key: str = DEFAULT_MODEL,
) -> pd.DataFrame:
    """Score a validated upload, rank deterministically, and flag budgets."""
    if pipeline is None:
        pipeline = load_verified_model(model_key)
    features = canonical_feature_frame(validated.frame)
    scores = evaluation.failure_scores(pipeline, features)
    if len(scores) != validated.n_rows:
        raise ValueError("Unexpected number of scores returned by the pipeline")
    if not np.isfinite(scores).all() or ((scores < 0.0) | (scores > 1.0)).any():
        raise ValueError("Pipeline returned invalid failure scores")
    predicted_label = np.where(
        scores >= THRESHOLD, config.FAIL_LABEL, config.PASS_LABEL
    ).astype(int)
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    row_counts = validated.row_missing_counts.to_numpy(dtype=int)
    results = pd.DataFrame(
        {
            "input_row": np.arange(1, len(scores) + 1),
            "failure_score_uncalibrated": scores,
            "predicted_label_at_0.5": predicted_label,
            "predicted_class_at_0.5": np.where(
                predicted_label == config.FAIL_LABEL, "fail", "pass"
            ),
            "risk_rank": ranks,
            "missing_cells": row_counts,
            "missing_pct": np.round(100.0 * row_counts / validated.n_columns, 3),
            "excessive_missing_warning": np.isin(
                np.arange(1, len(scores) + 1), validated.excessive_missing_rows
            ),
        }
    )
    for row in inspection_budget_frame(len(scores)).itertuples():
        results[f"inspected_at_{row.budget_pct}pct"] = (
            results["risk_rank"] <= row.records_inspected
        )
    return results.sort_values("risk_rank").reset_index(drop=True)


def _sanitize_csv_cell(value):
    """Prevent spreadsheet formula injection in exported text cells."""
    if isinstance(value, str):
        candidate = value.lstrip(" \t\r")
        if candidate.startswith(CSV_FORMULA_PREFIXES):
            return "'" + value
    return value


def results_to_csv(results: pd.DataFrame) -> bytes:
    """Deterministic CSV export ordered by risk rank (no labels or discovery rates)."""
    export = results.loc[:, list(EXPORT_COLUMNS)].copy()
    export["failure_score_uncalibrated"] = export["failure_score_uncalibrated"].round(6)
    for column in export.select_dtypes(include=["object", "string"]).columns:
        export[column] = export[column].map(_sanitize_csv_cell)
    return export.to_csv(index=False, lineterminator="\n").encode("utf-8")


def model_label(value: int) -> str:
    return "fail" if int(value) == config.FAIL_LABEL else "pass"


def template_csv_bytes(feature_columns: list[str] | None = None) -> bytes:
    """Header-only CSV template using the exact 590-feature schema."""
    columns = list(feature_columns) if feature_columns else feature_ids()
    return (",".join(columns) + "\n").encode("utf-8")


@lru_cache(maxsize=2)
def _example_csv_text(n_rows: int) -> str:
    features = dataset.load_raw_features().head(n_rows)
    buffer = io.StringIO()
    features.to_csv(buffer, index=False, na_rep="")
    return buffer.getvalue()


def example_csv_bytes(n_rows: int = 5) -> bytes:
    """Illustrative demo input: first training-period rows, not an evaluation."""
    return _example_csv_text(n_rows).encode("utf-8")


def write_templates(directory: Path = TEMPLATE_DIR) -> dict[str, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    template_path = directory / TEMPLATE_FILENAME
    example_path = directory / EXAMPLE_FILENAME
    template_path.write_bytes(template_csv_bytes())
    example_path.write_bytes(example_csv_bytes())
    return {"template": template_path, "example": example_path}
