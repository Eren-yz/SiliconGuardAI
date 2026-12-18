"""Page 2 - Defect Scanner."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from silicon_guard import config, dashboard, dashboard_ui as ui


def _template_file_bytes(filename: str, fallback) -> bytes:
    path = dashboard.TEMPLATE_DIR / filename
    if path.exists():
        return path.read_bytes()
    return fallback()


def main() -> None:
    ui.page_header(
        "Batch scoring",
        "Defect Scanner",
        "Score an unlabeled batch CSV against the exact original 590-feature schema using "
        "one frozen Stage 1 pipeline. No retraining and no threshold tuning occur here.",
    )
    ui.callout(
        "Uncalibrated scores — not verified probabilities",
        f"Failure scores are uncalibrated rankings from frozen pipelines. Predicted labels use the "
        f"frozen default threshold {dashboard.THRESHOLD:.1f} (score ≥ {dashboard.THRESHOLD:.1f} → "
        "failure label +1, otherwise pass label −1). Uploads are unlabeled, so no actual defect "
        "discovery rate, failure coverage, or lift is computed for them. Do not treat scores as "
        "verified probabilities or this prototype as a production defect detection system.",
    )

    st.subheader("1 · CSV template, example input, and schema rules")
    template_bytes = _template_file_bytes(
        dashboard.TEMPLATE_FILENAME, dashboard.template_csv_bytes
    )
    example_bytes = _template_file_bytes(
        dashboard.EXAMPLE_FILENAME, dashboard.example_csv_bytes
    )
    download_cols = st.columns(2)
    download_cols[0].download_button(
        "Download CSV template (590-feature header)",
        data=template_bytes,
        file_name=dashboard.TEMPLATE_FILENAME,
        mime="text/csv",
        key="download_template",
    )
    download_cols[1].download_button(
        "Download illustrative example (5 training rows)",
        data=example_bytes,
        file_name=dashboard.EXAMPLE_FILENAME,
        mime="text/csv",
        key="download_example",
    )
    st.caption(
        "The template contains only the header row and is not itself scorable; add at least one "
        "complete data row. The example is an **illustrative demo only, not a performance "
        "evaluation**: it contains the first five unlabeled SECOM feature rows from the "
        "chronological training period with their natural missing values (not held-out or "
        "independent test data), and it exists only to demonstrate upload and scoring mechanics. "
        "Both use exactly the 590 columns S000–S589 in order, with no label or timestamp column."
    )
    with st.expander("Accepted and rejected input rules"):
        st.markdown(
            "- Required schema: exactly columns `S000` through `S589` (590 columns); any column "
            "order is accepted and reordered to the original schema.\n"
            "- Missing values: leave a cell blank or use `NA`, `NaN`, `N/A`, `null`, or `None`. "
            "These are passed through to the fitted preprocessing pipeline, which imputes with "
            "training-fold medians inside the saved artifact.\n"
            "- Rejected: missing or unexpected columns, duplicate CSV headers, empty files or "
            "header-only files, boolean values (`TRUE`/`FALSE`, `yes`/`no`, `T`/`F`), "
            "non-numeric text, `inf`/`-inf`/`NaN`-like infinities, and rows that are entirely "
            "missing. Accepted numeric cells are converted to canonical floats before scoring.\n"
            "- Excessive missingness: any row or column more than 50% missing is flagged with a "
            "warning; flagged rows are still scored but rely heavily on imputation."
        )

    st.subheader("2 · Upload batch CSV and choose a frozen model")
    uploaded = st.file_uploader(
        "Upload feature CSV (590 columns: S000–S589)",
        type=["csv"],
        key="scanner_upload",
        help="CSV only, UTF-8 text, exact SECOM feature schema without labels or timestamps.",
    )
    model_key = st.selectbox(
        "Frozen model pipeline",
        options=list(dashboard.MODEL_ORDER),
        index=0,
        format_func=lambda key: dashboard.MODEL_CATALOG[key]["label"],
        key="scanner_model",
        help="Random Forest is the primary model preselected in Stage 1. All five persisted "
        "pipelines are frozen and used without retraining.",
    )
    meta = dashboard.model_metadata(model_key)
    st.caption(
        f"Selected: {meta['label']} · variant {meta['variant']} · {meta['n_inputs']} model inputs · "
        f"artifact `{meta['artifact']}` · frozen SHA-256 `{meta['sha256'][:12]}…` verified on load"
    )

    if uploaded is None:
        st.info(
            "Upload a CSV batch to score it. You can start from the example input above, or "
            "download the template, fill rows, and upload your own file."
        )
        ui.footer()
        return

    try:
        validated = dashboard.validate_upload_csv(uploaded.getvalue())
    except dashboard.UploadValidationError as exc:
        st.error("Upload rejected. Fix the following issues and upload again:\n\n" + "\n\n".join(exc.errors))
        st.caption("Rejected files are never scored.")
        ui.footer()
        return

    try:
        pipeline = dashboard.load_verified_model(model_key)
    except dashboard.ModelIntegrityError as exc:
        st.error(
            "Model integrity verification failed; scoring was stopped. "
            f"Reason: {exc}"
        )
        ui.footer()
        return
    results = dashboard.build_results(validated, pipeline=pipeline, model_key=model_key)
    budgets = dashboard.inspection_budget_frame(validated.n_rows)
    predicted_failures = int(
        (results["predicted_label_at_0.5"] == config.FAIL_LABEL).sum()
    )

    st.subheader("3 · Batch diagnostics")
    metrics = st.columns(4)
    metrics[0].metric("Rows scored", f"{validated.n_rows:,}")
    metrics[1].metric("Columns", f"{validated.n_columns}")
    metrics[2].metric(
        "Missing cells",
        f"{validated.missing_cells:,} ({validated.missing_pct:.2f}%)",
    )
    metrics[3].metric(
        "Predicted failures at threshold",
        f"{predicted_failures} / {validated.n_rows:,}",
    )
    st.caption(
        f"Missing-value report: {validated.missing_cells:,} of {validated.total_cells:,} cells "
        f"({validated.missing_pct:.2f}%) are missing; {validated.rows_with_missing:,} of "
        f"{validated.n_rows:,} rows and {validated.columns_with_missing} of "
        f"{validated.n_columns} columns contain at least one missing value. "
        "Legitimate missing values are supported by the fitted preprocessing pipeline."
    )
    for warning in validated.warnings:
        st.warning(warning)

    with st.expander("Missing-value details by column"):
        counts = validated.frame.isna().sum()
        missing_table = pd.DataFrame(
            {
                "Feature": counts.index,
                "Missing cells": counts.to_numpy(),
                "Missing (%)": (100.0 * counts.to_numpy() / validated.n_rows).round(2),
            }
        )
        missing_table = missing_table[missing_table["Missing cells"] > 0]
        if missing_table.empty:
            st.caption("No missing values in this upload.")
        else:
            missing_table = missing_table.sort_values(
                ["Missing cells", "Feature"], ascending=[False, True]
            )
            st.dataframe(missing_table, hide_index=True)

    st.subheader("4 · Ranked results and inspection budgets")
    st.caption(
        "Risk rank 1 is the highest uncalibrated failure score. Ties are broken deterministically "
        "by upload row order. `risk_rank` is independent of the 0.5 decision threshold; "
        "`predicted_class_at_0.5` shows the frozen default-threshold label."
    )
    display = results[
        [
            "input_row",
            "risk_rank",
            "failure_score_uncalibrated",
            "predicted_class_at_0.5",
            "missing_cells",
            "missing_pct",
            "excessive_missing_warning",
            "inspected_at_5pct",
            "inspected_at_10pct",
            "inspected_at_20pct",
            "inspected_at_30pct",
        ]
    ].rename(
        columns={
            "input_row": "Input row",
            "risk_rank": "Risk rank",
            "failure_score_uncalibrated": "Failure score (uncalibrated)",
            "predicted_class_at_0.5": "Predicted class @ 0.5",
            "missing_cells": "Missing cells",
            "missing_pct": "Missing (%)",
            "excessive_missing_warning": ">50% missing",
            "inspected_at_5pct": "Inspect @ 5%",
            "inspected_at_10pct": "Inspect @ 10%",
            "inspected_at_20pct": "Inspect @ 20%",
            "inspected_at_30pct": "Inspect @ 30%",
        }
    )
    st.dataframe(display, hide_index=True)

    budget_display = budgets[["budget_pct", "records_inspected", "share_inspected_pct"]].rename(
        columns={
            "budget_pct": "Budget (%)",
            "records_inspected": "Top-ranked records flagged for inspection",
            "share_inspected_pct": "Share of upload (%)",
        }
    )
    st.markdown("**Inspection budgets (deterministic ranking)**")
    st.dataframe(budget_display, hide_index=True)
    st.caption(
        "Budgets flag the top-ranked records by uncalibrated failure score; at least one record "
        "is flagged at every budget. Because the upload is unlabeled, no failure discovery rate, "
        "coverage, or lift is reported."
    )

    st.download_button(
        "Download ranked results CSV",
        data=dashboard.results_to_csv(results),
        file_name=f"silicon_guard_scanner_{model_key}.csv",
        mime="text/csv",
        key="scanner_download",
    )
    st.caption(
        "Export columns: input_row (1-based data row in the uploaded CSV, excluding the header), "
        "risk_rank, failure_score_uncalibrated, predicted_label_at_0.5 (-1 pass / +1 fail), "
        "predicted_class_at_0.5, missing_cells, missing_pct, excessive_missing_warning, and "
        "inspection-budget flags. Rows are sorted by risk_rank."
    )
    ui.footer()


main()
