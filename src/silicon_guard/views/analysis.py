"""Page 4 - Model Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from silicon_guard import config, dashboard, dashboard_ui as ui, evaluation


def _short_model(name: str) -> str:
    if name in dashboard.MODEL_CATALOG:
        return dashboard.MODEL_CATALOG[name]["short_label"]
    if name == "majority_baseline":
        return "Majority baseline"
    return name


def main() -> None:
    ui.page_header(
        "Evaluation evidence",
        "Model Analysis",
        "Saved Stage 1 cross-validation results and chronological held-out evaluation for "
        "the frozen pipelines. Every metric is read from saved artifacts; no model was "
        "retrained or retuned.",
    )
    freeze = ui.read_metadata(config.META_DIR / "stage2a_freeze.json")
    summary = ui.read_metadata(config.META_DIR / "stage2a_summary.json")
    schema = ui.read_metadata(config.META_DIR / "feature_schema.json")
    cv_models = ui.read_table(config.CV_DIR / "model_comparison.csv")
    cv_variants = ui.read_table(config.CV_DIR / "variant_comparison.csv")
    cv_test = ui.read_table(dashboard.EVAL_DIR / "cv_vs_heldout.csv")
    heldout = ui.read_table(dashboard.EVAL_DIR / "heldout_metrics.csv").set_index("model")
    risk = ui.read_table(dashboard.EVAL_DIR / "risk_budgets.csv")
    bootstrap = ui.read_table(dashboard.EVAL_DIR / "bootstrap_intervals.csv")
    variant_heldout = ui.read_table(dashboard.EVAL_DIR / "heldout_variant_comparison.csv")
    held_out_failures = int(summary["held_out"]["failures"])
    held_out_records = int(summary["held_out"]["records"])
    prevalence = float(summary["held_out"]["prevalence"])
    threshold = float(summary["held_out"]["threshold"])

    st.subheader("1 · Stage 1 cross-validation (random stratified 5-fold inside training partition)")
    cv_display = pd.DataFrame(
        {
            "Model": cv_models["model"],
            "Variant": cv_models["variant"],
            "Mean AP": cv_models["mean_average_precision"].map(lambda value: f"{value:.4f}"),
            "AP std": cv_models["std_average_precision"].map(lambda value: f"{value:.4f}"),
            "Mean ROC-AUC": cv_models["mean_roc_auc"].map(lambda value: f"{value:.4f}"),
            "Balanced acc.": cv_models["mean_balanced_accuracy"].map(
                lambda value: f"{value:.4f}"
            ),
            "Failure recall": cv_models["mean_failure_recall"].map(
                lambda value: f"{value:.4f}"
            ),
            "MCC": cv_models["mean_mcc"].map(lambda value: f"{value:.4f}"),
        }
    )
    st.dataframe(cv_display, hide_index=True)
    variant_cv_display = pd.DataFrame(
        {
            "Model": cv_variants["model"],
            "Variant": cv_variants["variant"],
            "Mean AP": cv_variants["mean_average_precision"].map(lambda value: f"{value:.4f}"),
            "Mean ROC-AUC": cv_variants["mean_roc_auc"].map(lambda value: f"{value:.4f}"),
            "Balanced acc.": cv_variants["mean_balanced_accuracy"].map(
                lambda value: f"{value:.4f}"
            ),
            "Failure recall": cv_variants["mean_failure_recall"].map(
                lambda value: f"{value:.4f}"
            ),
            "MCC": cv_variants["mean_mcc"].map(lambda value: f"{value:.4f}"),
        }
    )
    st.markdown("**Logistic Regression preprocessing variants (Stage 1 CV)**")
    st.dataframe(variant_cv_display, hide_index=True)
    best_cv = (
        cv_models[cv_models["model"] != "dummy"]
        .sort_values("mean_average_precision", ascending=False)
        .iloc[0]
    )
    st.caption(
        f"Model selection used mean Average Precision on identical stratified 5-fold folds inside "
        f"the training partition only; the Dummy baseline is shown for reference and excluded "
        f"from selection. Best Stage 1 CV row: {best_cv['model']} ({best_cv['variant']}), mean AP "
        f"{best_cv['mean_average_precision']:.4f}. These random CV folds are not temporal "
        "validation, and because the same folds were used for model/hyperparameter selection, "
        "the selected model's CV score is a model-selection score, not an unbiased estimate."
    )
    cv_figures = st.columns(2)
    with cv_figures[0]:
        ui.show_figure(
            config.FIGURE_DIR / "model_comparison.png",
            "Saved Stage 1 model comparison (mean CV Average Precision).",
        )
    with cv_figures[1]:
        ui.show_figure(
            config.FIGURE_DIR / "variant_comparison.png",
            "Saved Stage 1 Logistic Regression preprocessing-variant comparison.",
        )

    st.subheader("2 · Chronological held-out evaluation")
    best_model = schema["best_model"]
    not_persisted = ", ".join(freeze["stage1_models_not_persisted"])
    st.caption(
        f"{held_out_records} later chronological records with {held_out_failures} failures "
        f"(prevalence {prevalence:.4f}); decision threshold fixed at {threshold:.1f} before "
        "evaluation. Primary preselected model: "
        f"{best_model['model']} ({best_model['variant']}, parameters {best_model['params']}, "
        f"{best_model['n_model_inputs']} inputs), chosen by Stage 1 training CV AP only. "
        f"Stage 1 models not persisted and therefore not scored held-out: {not_persisted}."
    )
    model_order = list(heldout.index)
    heldout_display = pd.DataFrame(
        {
            "Model": [_short_model(name) for name in model_order],
            "Inputs": [
                str(dashboard.model_metadata(name)["n_inputs"])
                if name in dashboard.MODEL_CATALOG
                else "0"
                for name in model_order
            ],
            "Accuracy": [f"{heldout.loc[name, 'accuracy']:.3f}" for name in model_order],
            "Balanced acc.": [
                f"{heldout.loc[name, 'balanced_accuracy']:.3f}" for name in model_order
            ],
            "Fail precision": [
                f"{heldout.loc[name, 'failure_precision']:.3f}" for name in model_order
            ],
            "Fail recall": [
                f"{heldout.loc[name, 'failure_recall']:.3f}" for name in model_order
            ],
            "Fail F1": [f"{heldout.loc[name, 'failure_f1']:.3f}" for name in model_order],
            "ROC-AUC": [f"{heldout.loc[name, 'roc_auc']:.3f}" for name in model_order],
            "AP": [f"{heldout.loc[name, 'average_precision']:.3f}" for name in model_order],
            "MCC": [f"{heldout.loc[name, 'mcc']:.3f}" for name in model_order],
        }
    )
    st.dataframe(heldout_display, hide_index=True)
    confusion = pd.DataFrame(
        {
            "Model": [_short_model(name) for name in model_order],
            "TN": [int(heldout.loc[name, "tn"]) for name in model_order],
            "FP": [int(heldout.loc[name, "fp"]) for name in model_order],
            "FN": [int(heldout.loc[name, "fn"]) for name in model_order],
            "TP": [int(heldout.loc[name, "tp"]) for name in model_order],
            "Predicted failures": [
                int(heldout.loc[name, "predicted_failures"]) for name in model_order
            ],
        }
    )
    st.markdown("**Confusion matrices at the frozen threshold**")
    st.dataframe(confusion, hide_index=True)
    st.caption(
        "Failure scores are uncalibrated rankings, not verified probabilities. The primary "
        "Random Forest predicts no failures at the default threshold, so its failure precision, "
        "recall, F1, and MCC are zero and its balanced accuracy is 0.5."
    )
    ui.show_figure(
        config.FIGURE_DIR / "stage2a_confusion.png",
        "Saved Stage 2A held-out confusion matrices (threshold fixed at 0.5).",
    )
    ui.show_figure(
        config.FIGURE_DIR / "stage2a_pr_roc.png",
        "Saved Stage 2A held-out precision-recall and ROC curves from uncalibrated failure scores.",
    )

    st.subheader("3 · Cross-validation versus chronological held-out")
    comparison_rows = []
    for model in [
        "random_forest",
        "logistic_regression_full",
        "logistic_regression_select20",
        "logistic_regression_select40",
        "logistic_regression_pca95",
    ]:
        ap = cv_test[
            (cv_test["model"] == model) & (cv_test["metric"] == "average_precision")
        ].iloc[0]
        auc = cv_test[
            (cv_test["model"] == model) & (cv_test["metric"] == "roc_auc")
        ].iloc[0]
        comparison_rows.append(
            {
                "Model": _short_model(model),
                "Variant": ap["variant"],
                "CV AP": f"{ap['cv_mean']:.3f} ± {ap['cv_std']:.3f}",
                "Held-out AP": f"{ap['test_value']:.3f}",
                "AP delta": f"{ap['delta_test_minus_cv']:+.3f}",
                "CV ROC-AUC": f"{auc['cv_mean']:.3f} ± {auc['cv_std']:.3f}",
                "Held-out ROC-AUC": f"{auc['test_value']:.3f}",
                "ROC-AUC delta": f"{auc['delta_test_minus_cv']:+.3f}",
            }
        )
    st.dataframe(pd.DataFrame(comparison_rows), hide_index=True)
    rf_ap = cv_test[
        (cv_test["model"] == "random_forest") & (cv_test["metric"] == "average_precision")
    ].iloc[0]
    rf_auc = cv_test[
        (cv_test["model"] == "random_forest") & (cv_test["metric"] == "roc_auc")
    ].iloc[0]
    rf_row = heldout.loc["random_forest"]
    ui.callout(
        "Why the primary Random Forest degraded",
        f"Inside random stratified cross-validation the Random Forest reached mean AP "
        f"{rf_ap['cv_mean']:.3f} and ROC-AUC {rf_auc['cv_mean']:.3f}. On the later chronological "
        f"held-out period its AP fell to {rf_ap['test_value']:.3f} "
        f"(delta {rf_ap['delta_test_minus_cv']:+.3f}) and ROC-AUC to {rf_auc['test_value']:.3f} "
        f"(delta {rf_auc['delta_test_minus_cv']:+.3f}). At threshold {threshold:.1f} it predicts "
        f"{int(rf_row['predicted_failures'])} failures. Random CV resamples records from the same "
        "training period, while the chronological test evaluates a later period, so temporal "
        "drift, process changes, and sampling noise all enter the held-out estimate; the two "
        "numbers answer different questions. The held-out result is the honest estimate for "
        "future records and does not support a strong ranking claim.",
        tone="warn",
    )
    ui.show_figure(
        config.FIGURE_DIR / "stage2a_cv_vs_test.png",
        "Saved Stage 2A comparison of Stage 1 CV and held-out Average Precision.",
    )

    st.subheader("4 · Uncertainty and bootstrap confidence intervals")
    rf_bootstrap = bootstrap[bootstrap["model"] == "random_forest"]
    rf_ci = pd.DataFrame(
        {
            "Metric": rf_bootstrap["metric"],
            "Point estimate": rf_bootstrap["point_estimate"].map(lambda value: f"{value:.3f}"),
            "Bootstrap 95% CI": [
                f"[{lower:.3f}, {upper:.3f}]"
                for lower, upper in zip(
                    rf_bootstrap["bootstrap_lower"], rf_bootstrap["bootstrap_upper"]
                )
            ],
            "Rounds": rf_bootstrap["rounds"].astype(int),
            "Seed": rf_bootstrap["seed"].astype(int),
        }
    )
    st.markdown("**Primary Random Forest bootstrap intervals**")
    st.dataframe(rf_ci, hide_index=True)
    wilson = summary["uncertainty"]["failure_recall_wilson_95"]
    rounds = int(bootstrap["rounds"].iloc[0])
    seed = int(bootstrap["seed"].iloc[0])
    boot_ap = summary["uncertainty"]["bootstrap"]["random_forest"]["intervals"][
        "average_precision"
    ]
    boot_auc = summary["uncertainty"]["bootstrap"]["random_forest"]["intervals"]["roc_auc"]
    ui.callout(
        "Uncertainty from only 17 held-out failures",
        f"The held-out partition contains only {held_out_failures} failures out of "
        f"{held_out_records} records. A single held-out record shifts failure recall by "
        f"{100.0 / held_out_failures:.1f} percentage points, and the Random Forest failure recall "
        f"Wilson 95% interval is [{wilson[0]:.3f}, {wilson[1]:.3f}]. Percentile bootstrap "
        f"intervals ({rounds} IID row resamples of the {held_out_records} held-out records, "
        f"seed {seed}) are post-hoc descriptive summaries and not time-aware because they "
        f"ignore timestamp grouping. For the primary Random Forest they are "
        f"[{boot_ap['lower']:.3f}, {boot_ap['upper']:.3f}] for AP (prevalence {prevalence:.3f}) "
        f"and [{boot_auc['lower']:.3f}, {boot_auc['upper']:.3f}] for ROC-AUC, so chance-level "
        "ranking cannot be excluded. Intervals this wide do not support strong deployment "
        "claims.",
        tone="warn",
    )
    with st.expander("Bootstrap intervals for all evaluated models"):
        all_ci = pd.DataFrame(
            {
                "Model": [_short_model(name) for name in bootstrap["model"]],
                "Metric": bootstrap["metric"],
                "Point estimate": bootstrap["point_estimate"].map(
                    lambda value: f"{value:.3f}"
                ),
                "Lower": bootstrap["bootstrap_lower"].map(lambda value: f"{value:.3f}"),
                "Upper": bootstrap["bootstrap_upper"].map(lambda value: f"{value:.3f}"),
            }
        )
        st.dataframe(all_ci, hide_index=True)

    st.subheader("5 · Random Forest risk ranking at fixed inspection budgets")
    risk_display = pd.DataFrame(
        {
            "Budget (%)": risk["budget_pct"].astype(int).map(lambda value: f"{value}%"),
            "Records inspected": risk["records_inspected"].astype(int),
            "Failures found": risk["failures_inspected"].astype(int),
            "Failure coverage": risk["failure_coverage"].map(lambda value: f"{value:.3f}"),
            "Failure rate inspected": risk["precision_inspected"].map(
                lambda value: f"{value:.3f}"
            ),
            "Expected if random": risk["expected_failures_if_random"].map(
                lambda value: f"{value:.2f}"
            ),
            "Lift": risk["lift"].map(lambda value: f"{value:.2f}x"),
        }
    )
    st.dataframe(risk_display, hide_index=True)
    lift_pairs = ", ".join(
        f"{int(row.budget_pct)}%: {row.lift:.2f}x" for row in risk.itertuples()
    )
    predictions = ui.read_table(dashboard.EVAL_DIR / "heldout_predictions.csv")
    tie = evaluation.risk_budget_tie_sensitivity(
        predictions["y_true"].to_numpy(),
        predictions["failure_score_uncalibrated"].to_numpy(),
    ).set_index("budget_pct")
    tie20 = tie.loc[20]
    tie30 = tie.loc[30]
    st.caption(
        f"Ranking is independent of the 0.5 threshold and comes from saved Stage 2A held-out "
        f"predictions. Lift is modest and non-monotonic ({lift_pairs}); these budgets are "
        "diagnostics rather than an operational inspection policy. Ties are broken by input "
        f"row order: the 5% and 10% cutoffs have no boundary tie, while at 20% the cutoff "
        f"lies in a {int(tie20['tied_at_cutoff'])}-record tie group so captured failures can "
        f"range from {int(tie20['min_failures_found'])} to {int(tie20['max_failures_found'])} "
        f"of {held_out_failures} (deterministic {int(tie20['deterministic_failures_found'])}); "
        f"at 30% the boundary tie does not change the captured count of "
        f"{int(tie30['deterministic_failures_found'])}."
    )
    ui.show_figure(
        config.FIGURE_DIR / "stage2a_risk_budget.png",
        "Saved Stage 2A risk-ranking capture curve and lift at fixed budgets.",
    )

    st.subheader("6 · Logistic Regression feature-reduction comparison (held-out)")
    variant_order = list(variant_heldout.index)
    variant_display = pd.DataFrame(
        {
            "Variant": variant_heldout["variant"],
            "Inputs": variant_heldout["n_inputs"].astype(int),
            "AP": [f"{variant_heldout.loc[index, 'average_precision']:.3f}" for index in variant_order],
            "ROC-AUC": [f"{variant_heldout.loc[index, 'roc_auc']:.3f}" for index in variant_order],
            "Accuracy": [f"{variant_heldout.loc[index, 'accuracy']:.3f}" for index in variant_order],
            "Balanced acc.": [
                f"{variant_heldout.loc[index, 'balanced_accuracy']:.3f}" for index in variant_order
            ],
            "Fail precision": [
                f"{variant_heldout.loc[index, 'failure_precision']:.3f}"
                for index in variant_order
            ],
            "Fail recall": [
                f"{variant_heldout.loc[index, 'failure_recall']:.3f}" for index in variant_order
            ],
            "MCC": [f"{variant_heldout.loc[index, 'mcc']:.3f}" for index in variant_order],
        }
    )
    st.dataframe(variant_display, hide_index=True)
    select20 = variant_heldout[variant_heldout["variant"] == "select20"].iloc[0]
    full = variant_heldout[variant_heldout["variant"] == "full"].iloc[0]
    ui.callout(
        "LR ANOVA-20 is a comparative finding, not a new primary model",
        f"Using 20 of 444 inputs, the frozen Logistic Regression ANOVA-20 pipeline reached "
        f"held-out AP {select20['average_precision']:.3f} and ROC-AUC {select20['roc_auc']:.3f}, "
        f"versus AP {full['average_precision']:.3f} and ROC-AUC {full['roc_auc']:.3f} for the "
        "full-feature pipeline. This comparison is saved Stage 2A evidence shown for "
        "interpretation only: the primary model remains the Random Forest selected by Stage 1 "
        "training CV AP, and no model was retrained, re-selected, or threshold-tuned on held-out "
        f"data. At threshold {threshold:.1f} ANOVA-20 flags "
        f"{int(select20['predicted_failures'])} held-out record(s); with only "
        f"{held_out_failures} failures this is not a robust operating point.",
        tone="warn",
    )
    ui.footer()


main()
