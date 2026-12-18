"""Page 1 - Overview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from silicon_guard import config, dashboard, dashboard_ui as ui


def main() -> None:
    ui.page_header(
        "Stage 2 overview",
        "SiliconGuard AI",
        "Exploratory manufacturing data mining on the UCI SECOM semiconductor dataset. "
        "Evidence comes from frozen Stage 1 models and one chronological Stage 2A held-out evaluation.",
    )
    provenance = ui.read_metadata(config.META_DIR / "provenance.json")
    audit = ui.read_metadata(config.META_DIR / "audit.json")
    split = ui.read_metadata(config.META_DIR / "split_metadata.json")
    summary = ui.read_metadata(config.META_DIR / "stage2a_summary.json")
    heldout = ui.read_table(dashboard.EVAL_DIR / "heldout_metrics.csv").set_index("model")
    cv_test = ui.read_table(dashboard.EVAL_DIR / "cv_vs_heldout.csv")
    shape = audit["shape"]
    balance = audit["class_balance"]
    missing = audit["missingness"]

    ui.callout(
        "Scope and honest framing",
        "This project is exploratory manufacturing data mining, not a production-ready "
        "defect detection system. The primary Random Forest ranks held-out records only "
        "weakly: its chronological held-out average precision is far below the Stage 1 "
        "cross-validation estimate, and its bootstrap interval includes chance-level "
        "ranking. Failure scores are uncalibrated rankings, not verified probabilities.",
        tone="warn",
    )
    top = st.columns(4)
    top[0].metric("Dataset shape (verified)", f"{shape['rows']:,} × {shape['features']}")
    top[1].metric("Failure rate", f"{balance['fail_pct']:.2f}%")
    top[2].metric("Missing cells", f"{missing['missing_pct']:.2f}%")
    top[3].metric(
        "Held-out failures",
        f"{split['test_class_balance']['fail_+1']} / {split['test_rows']}",
    )

    st.subheader("Dataset provenance")
    verified = provenance["verified"]
    provenance_rows = [
        ("Dataset", f"UCI {provenance['dataset']} (repository id {provenance['uci_id']})"),
        ("Source page", provenance["page_url"]),
        ("DOI", f"https://doi.org/{provenance['doi']}"),
        ("License", provenance["license"]),
        ("Citation", provenance["citation"]),
        (
            "Documented shape",
            f"{provenance['documented']['instances']:,} rows × "
            f"{provenance['documented']['features']} features (the documentation claims 591 features; "
            f"the verified file has {verified['features']} feature columns)",
        ),
        (
            "Verified label encoding",
            f"-1 = pass ({verified['label_counts']['pass_-1']:,}), "
            f"+1 = fail ({verified['label_counts']['fail_+1']:,})",
        ),
        (
            "Raw files",
            "Preserved unmodified under data/raw/; SHA-256 checksums recorded in provenance.json",
        ),
    ]
    st.dataframe(
        pd.DataFrame(provenance_rows, columns=["Field", "Value"]),
        hide_index=True,
    )
    with st.expander("Raw-file SHA-256 checksums"):
        raw = pd.DataFrame(provenance["raw_files"])
        raw["size_bytes"] = raw["size_bytes"].map(lambda value: f"{int(value):,}")
        st.dataframe(
            raw.rename(
                columns={
                    "path": "Raw file",
                    "size_bytes": "Size (bytes)",
                    "sha256": "SHA-256",
                }
            ),
            hide_index=True,
        )
        archive = provenance.get("archive")
        if archive:
            st.caption(
                f"ZIP archive: {archive['path']} (kept locally, gitignored), "
                f"SHA-256 {archive['sha256']}"
            )

    st.subheader("Class distribution and chronological split")
    left, right = st.columns([1.1, 1])
    with left:
        distribution = pd.DataFrame(
            [
                {
                    "Class": "Pass (-1)",
                    "Rows": f"{balance['pass_-1']:,}",
                    "Share": f"{100.0 - balance['fail_pct']:.2f}%",
                },
                {
                    "Class": "Fail (+1)",
                    "Rows": f"{balance['fail_+1']:,}",
                    "Share": f"{balance['fail_pct']:.2f}%",
                },
            ]
        )
        st.dataframe(distribution, hide_index=True)
        split_rows = [
            {
                "Partition": "Train",
                "Rows": f"{split['train_rows']:,}",
                "Pass (-1)": f"{split['train_class_balance']['pass_-1']:,}",
                "Fail (+1)": f"{split['train_class_balance']['fail_+1']:,}",
                "Fail %": f"{split['train_class_balance']['fail_pct']:.2f}%",
                "Timestamp range": " → ".join(
                    stamp.replace("T", " ") for stamp in split["train_time_range"]
                ),
            },
            {
                "Partition": "Test (held out)",
                "Rows": f"{split['test_rows']:,}",
                "Pass (-1)": f"{split['test_class_balance']['pass_-1']:,}",
                "Fail (+1)": f"{split['test_class_balance']['fail_+1']:,}",
                "Fail %": f"{split['test_class_balance']['fail_pct']:.2f}%",
                "Timestamp range": " → ".join(
                    stamp.replace("T", " ") for stamp in split["test_time_range"]
                ),
            },
        ]
        st.dataframe(pd.DataFrame(split_rows), hide_index=True)
        st.caption(
            f"Split rule: {split['rule']}. Timestamp overlap rows: {split['timestamp_overlap_rows']}; "
            f"duplicate groups spanning partitions: {split['duplicate_leakage']['duplicate_groups_spanning_partitions']}. "
            f"Imbalance ratio pass:fail = {balance['imbalance_ratio_pass_to_fail']:.2f}:1 across the full dataset."
        )
    with right:
        ui.show_figure(
            config.FIGURE_DIR / "class_balance.png",
            "Saved Stage 1 class-balance figure (full dataset).",
        )

    st.subheader("Missing-value statistics")
    stats = st.columns(4)
    stats[0].metric(
        "Missing cells",
        f"{missing['missing_cells']:,} / {missing['total_cells']:,} ({missing['missing_pct']:.2f}%)",
    )
    stats[1].metric(
        "Columns with missing values",
        f"{missing['columns_with_missing']} / {shape['features']}",
    )
    stats[2].metric(
        "Columns > 50% missing",
        f"{missing['columns_over_50pct_missing']}",
    )
    stats[3].metric(
        "Max column missingness",
        f"{missing['max_column_missing_pct']:.2f}%",
    )
    st.caption(
        f"Median column missingness is {missing['median_column_missing_pct']:.3f}%; "
        f"{missing['rows_with_missing_pct']:.1f}% of rows contain at least one missing cell. "
        "Columns above 50% missing are dropped using the training partition only; remaining "
        "missing cells are imputed inside the fitted pipeline with training medians."
    )
    with st.expander("Missingness figure (saved Stage 1 output)"):
        ui.show_figure(
            config.FIGURE_DIR / "missingness.png",
            "Saved Stage 1 missingness overview.",
        )

    st.subheader("Saved held-out evaluation (frozen pipelines, default threshold)")
    threshold = heldout["threshold"].iloc[0]
    st.caption(
        f"{int(heldout['n'].iloc[0])} chronological held-out records, "
        f"{split['test_class_balance']['fail_+1']} failures; decision threshold fixed at "
        f"{threshold:.1f} before evaluation and never tuned. Persisted pipelines only: "
        "Random Forest and four Logistic Regression variants. Stage 1 models not persisted "
        f"(Decision Tree, KNN, Stage 1 Dummy) are listed in the freeze manifest and were not re-trained."
    )
    display = heldout.reset_index()[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "failure_precision",
            "failure_recall",
            "failure_f1",
            "roc_auc",
            "average_precision",
            "mcc",
        ]
    ].copy()
    for column in display.columns[1:]:
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    st.dataframe(display, hide_index=True)

    rf = heldout.loc["random_forest"]
    rf_ap_cv = cv_test[
        (cv_test["model"] == "random_forest") & (cv_test["metric"] == "average_precision")
    ].iloc[0]
    rf_boot = summary["uncertainty"]["bootstrap"]["random_forest"]["intervals"]
    ui.callout(
        "Why the primary Random Forest result is weak",
        f"Training cross-validation average precision was {rf_ap_cv['cv_mean']:.3f}, "
        f"but chronological held-out AP fell to {rf['average_precision']:.3f} with ROC-AUC "
        f"{rf['roc_auc']:.3f}. The bootstrap 95% interval for held-out AP is "
        f"[{rf_boot['average_precision']['lower']:.3f}, {rf_boot['average_precision']['upper']:.3f}] "
        f"and the ROC-AUC interval is [{rf_boot['roc_auc']['lower']:.3f}, {rf_boot['roc_auc']['upper']:.3f}]; "
        "these are post-hoc descriptive IID row-resampled intervals and are not time-aware, "
        "so chance-level ranking cannot be excluded. At the frozen "
        f"{threshold:.1f} threshold the Random Forest predicts {int(rf['predicted_failures'])} "
        f"failures (zero failure recall; failure recall {rf['failure_recall']:.3f}). Only "
        f"{split['test_class_balance']['fail_+1']} held-out failures exist, so every metric "
        "carries wide uncertainty.",
        tone="warn",
    )
    st.caption(
        "Random stratified cross-validation is not temporal validation, and selection CV "
        "scores are not unbiased estimates. Logistic Regression ANOVA-20 is reported as a "
        "comparative finding from Stage 2A, not as a newly selected primary model. Detailed "
        "reports: reports/stage2a_report.md and reports/stage2b_report.md."
    )
    ui.footer()


main()
