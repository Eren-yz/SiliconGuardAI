"""Page 3 - Feature Intelligence."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from silicon_guard import config, dashboard, dashboard_ui as ui


def main() -> None:
    ui.page_header(
        "Feature analysis",
        "Feature Intelligence",
        "Saved Stage 1/2A evidence on missing values, feature filtering, ANOVA selection, "
        "PCA-95 dimensionality reduction, and Random Forest feature importance.",
    )
    audit = ui.read_metadata(config.META_DIR / "audit.json")
    analysis = ui.read_metadata(dashboard.EVAL_DIR / "feature_analysis.json")
    schema = ui.read_metadata(config.META_DIR / "feature_schema.json")
    missing = audit["missingness"]
    missing_handling = analysis["missing_value_handling"]

    ui.callout(
        "Anonymous feature identifiers only",
        "Every feature is identified by a neutral placeholder (S000–S589) because the published "
        "dataset provides no physical sensor names, units, or process descriptions. No physical "
        "meaning or causal process interpretation is invented for any selected or important feature.",
    )

    st.subheader("1 · Missing-value analysis")
    metrics = st.columns(4)
    metrics[0].metric(
        "Missing cells",
        f"{missing['missing_cells']:,} / {missing['total_cells']:,} ({missing['missing_pct']:.2f}%)",
    )
    metrics[1].metric(
        "Columns with missing values",
        f"{missing['columns_with_missing']} / {audit['shape']['features']}",
    )
    metrics[2].metric("Columns > 50% missing (full data)", f"{missing['columns_over_50pct_missing']}")
    metrics[3].metric("Max column missingness", f"{missing['max_column_missing_pct']:.2f}%")
    st.caption(
        f"Median column missingness {missing['median_column_missing_pct']:.3f}%; "
        f"{missing['rows_with_missing']:,} of {audit['shape']['rows']:,} rows "
        f"({missing['rows_with_missing_pct']:.1f}%) contain at least one missing cell. "
        "No column is fully missing."
    )
    imputation = pd.DataFrame(
        [
            {"Measure": "Training rows", "Value": f"{missing_handling['train_rows']:,}"},
            {"Measure": "Held-out rows", "Value": f"{missing_handling['test_rows']:,}"},
            {
                "Measure": "Training cells after column filter",
                "Value": f"{missing_handling['train_cells_after_column_filter']:,}",
            },
            {
                "Measure": "Held-out cells after column filter",
                "Value": f"{missing_handling['test_cells_after_column_filter']:,}",
            },
            {
                "Measure": "Training cells median-imputed",
                "Value": f"{missing_handling['train_imputed_cells']:,} "
                f"({missing_handling['train_imputed_pct']:.2f}%)",
            },
            {
                "Measure": "Held-out cells median-imputed",
                "Value": f"{missing_handling['test_imputed_cells']:,} "
                f"({missing_handling['test_imputed_pct']:.2f}%)",
            },
            {
                "Measure": "Held-out rows with at least one imputed cell",
                "Value": f"{missing_handling['test_rows_with_missing']:,} / "
                f"{missing_handling['test_rows']:,}",
            },
            {"Measure": "Imputation source", "Value": missing_handling["imputation_source"]},
        ]
    )
    st.dataframe(imputation, hide_index=True)
    st.caption(
        "The missing-column filter uses the training partition only: columns exceeding 50% "
        "missingness in training are dropped before imputation. Remaining gaps are filled with "
        "training-fold medians stored inside each persisted pipeline, so held-out data never "
        "inform imputation."
    )
    with st.expander("Saved missingness figure"):
        ui.show_figure(
            config.FIGURE_DIR / "missingness.png",
            "Saved Stage 1 missingness figure.",
        )

    st.subheader("2 · Feature filtering: 590 → 566 → 444")
    trace = schema["best_model"]["trace"]
    step_labels = {
        "drop_high_missing": "Drop columns > 50% missing (fitted on training partition)",
        "impute": "Median imputation (training-fold medians)",
        "variance": "Remove zero-variance features (constant after filtering/imputation)",
        "scale": "StandardScaler (Logistic Regression variants only)",
    }
    rows = []
    previous = int(schema["raw_feature_count"])
    rows.append(
        {
            "Step": "Raw SECOM schema",
            "Features remaining": f"{previous}",
            "Removed at step": "—",
        }
    )
    for entry in trace:
        current = int(entry["n_features"])
        rows.append(
            {
                "Step": step_labels.get(entry["step"], entry["step"]),
                "Features remaining": f"{current}",
                "Removed at step": f"{previous - current}" if previous >= current else "—",
            }
        )
        previous = current
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        f"Saved training-partition filter results: {analysis['dropped_high_missing_train']} columns "
        f"exceeded 50% missingness and were dropped (full-dataset audit finds "
        f"{missing['columns_over_50pct_missing']} such columns; the filter is fitted on training only); "
        f"{analysis['constant_removed_train']} zero-variance columns were removed, leaving "
        f"{analysis['retained_after_filters']} model-input features. Random Forest uses these "
        f"{analysis['model_input_features']} inputs without scaling."
    )
    with st.expander("Columns dropped for > 50% missingness (training partition)"):
        st.write(
            f"{len(analysis['dropped_high_missing_ids'])} identifiers: "
            + ", ".join(f"`{feature}`" for feature in analysis["dropped_high_missing_ids"])
        )

    st.subheader("3 · ANOVA feature selection (ANOVA-20 and ANOVA-40)")
    st.caption(
        "ANOVA F-test selection (`SelectKBest(f_classif)`) is fitted inside each leakage-safe "
        "pipeline on training data only and selects the highest-scoring anonymous identifiers. "
        "The lists below are the frozen identifiers stored in the saved Stage 1 metadata."
    )
    anova_cols = st.columns(2)
    with anova_cols[0]:
        st.markdown(f"**ANOVA-20 ({len(analysis['anova20_ids'])} identifiers)**")
        st.code(", ".join(analysis["anova20_ids"]), language=None)
    with anova_cols[1]:
        st.markdown(f"**ANOVA-40 ({len(analysis['anova40_ids'])} identifiers)**")
        st.code(", ".join(analysis["anova40_ids"][:20]), language=None)
        st.caption(
            f"First 20 of {len(analysis['anova40_ids'])} identifiers shown; "
            "full ANOVA-40 list in the expander below."
        )
    st.caption(
        f"Overlap: {analysis['anova20_within_anova40']} of the {len(analysis['anova20_ids'])} "
        f"ANOVA-20 identifiers are also in ANOVA-40; {analysis['anova20_shared_with_retained']} "
        f"are within the {analysis['retained_after_filters']} retained post-filter features. "
        f"ANOVA-20 and the Random Forest top-20 share only "
        f"{analysis['rf_top20_overlap_with_anova20']} identifiers, so univariate F-scores and "
        "impurity importance rank features differently."
    )
    with st.expander("Full ANOVA-40 identifier list"):
        st.write(", ".join(f"`{feature}`" for feature in analysis["anova40_ids"]))

    st.subheader("4 · PCA-95 dimensionality reduction")
    pca = analysis["pca95"]
    pca_metrics = st.columns(3)
    pca_metrics[0].metric("PCA components kept", f"{pca['components']}")
    pca_metrics[1].metric("Variance explained", f"{pca['explained_variance_sum'] * 100:.2f}%")
    pca_metrics[2].metric("Input features before PCA", f"{pca['input_features']}")
    st.caption(
        f"PCA-95 projects the {pca['input_features']} post-filter scaled features onto "
        f"{pca['components']} principal components (PC1–PC{pca['components']}), retaining "
        f"{pca['explained_variance_sum'] * 100:.3f}% of training variance. Components are anonymous "
        "linear combinations and are not assigned physical meaning."
    )

    st.subheader("5 · Random Forest feature importance")
    top = analysis["random_forest_top_features"]
    top_frame = pd.DataFrame(
        {
            "Rank": range(1, len(top) + 1),
            "Feature identifier": [item["feature_id"] for item in top],
            "Importance (mean decrease in impurity)": [
                f"{item['importance']:.6f}" for item in top
            ],
        }
    )
    figure_cols = st.columns([1.05, 1])
    with figure_cols[0]:
        ui.show_figure(
            config.FIGURE_DIR / "stage2a_rf_importance.png",
            "Saved Stage 2A top-20 Random Forest feature importances (anonymous identifiers).",
        )
    with figure_cols[1]:
        st.dataframe(top_frame, hide_index=True, height=440)
    st.caption(
        f"Top-20 identifiers: {', '.join(item['feature_id'] for item in top)}. "
        f"These 20 features carry {analysis['random_forest_top20_importance_share'] * 100:.1f}% "
        "of the total impurity-based importance, so importance is spread thinly across many "
        "features. Importance is in-sample and impurity-based; it describes how this fitted Random "
        "Forest splits, not a causal or physical mechanism. Identifiers remain anonymous."
    )
    ui.footer()


main()
