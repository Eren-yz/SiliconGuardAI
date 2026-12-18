"""Stage 2A: frozen held-out evaluation, risk budgets, and feature analysis."""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
import sklearn

from silicon_guard import config, dataset, evaluation, splitting, stage2_figures

EVAL_DIR = config.ARTIFACT_DIR / "evaluation"
REPORT_PATH = config.PROJECT_ROOT / "reports" / "stage2a_report.md"


def md_table(frame: pd.DataFrame, columns: list[str], header: list[str], floatfmt: str = ".3f") -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for values in frame[columns].itertuples(index=False, name=None):
        cells = []
        for column, value in zip(columns, values):
            if pd.api.types.is_integer_dtype(frame[column]):
                cells.append(str(int(value)))
            elif pd.api.types.is_float_dtype(frame[column]):
                cells.append(f"{float(value):{floatfmt}}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> dict:
    timings: dict[str, float] = {}
    started = time.perf_counter()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    features, target, _ = dataset.load_dataset()
    split = splitting.load_split()
    train_ids = split.loc[split["partition"] == config.PARTITION_TRAIN, "row_id"].to_numpy()
    test_ids = split.loc[split["partition"] == config.PARTITION_TEST, "row_id"].to_numpy()
    X_train = features.iloc[train_ids].reset_index(drop=True)
    y_train = target.iloc[train_ids].reset_index(drop=True)
    X_test = features.iloc[test_ids].reset_index(drop=True)
    y_test = target.iloc[test_ids].reset_index(drop=True).to_numpy()
    schema = json.loads((config.META_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    pipeline_records = evaluation.load_frozen_pipelines(config.MODEL_DIR)

    versions = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
    }
    manifest = evaluation.freeze_manifest(
        pipeline_records,
        config.PROCESSED_DIR / "split.csv",
        [config.RAW_DATA_FILE, config.RAW_LABEL_FILE, config.RAW_NAMES_FILE],
        versions,
    )
    manifest["frozen_utc"] = datetime.now(tz=timezone.utc).isoformat()
    (config.META_DIR / "stage2a_freeze.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"frozen before evaluation: threshold={manifest['decision_threshold']}, "
          f"pipelines={len(pipeline_records)}, test_rows={len(y_test)}, "
          f"test_failures={int((y_test == config.FAIL_LABEL).sum())}")

    step = time.perf_counter()
    scores_by_model: dict[str, np.ndarray] = {}
    metrics: dict[str, dict] = {}
    for name, record in pipeline_records.items():
        scores = evaluation.failure_scores(record["pipeline"], X_test)
        scores_by_model[name] = scores
        metrics[name] = evaluation.evaluate_predictions(y_test, scores)
        predicted = record["pipeline"].predict(X_test)
        thresholded = np.where(scores >= evaluation.THRESHOLD, config.FAIL_LABEL, config.PASS_LABEL)
        metrics[name]["predict_threshold_mismatches"] = int((predicted != thresholded).sum())

    baseline_score = float(evaluation.majority_baseline_scores(y_train)[0])
    scores_by_model["majority_baseline"] = np.full(len(y_test), baseline_score)
    metrics["majority_baseline"] = evaluation.evaluate_predictions(
        y_test, scores_by_model["majority_baseline"]
    )
    metrics["majority_baseline"]["predict_threshold_mismatches"] = 0
    timings["heldout_evaluation_s"] = round(time.perf_counter() - step, 2)

    metrics_frame = evaluation.metrics_to_frame(metrics)
    metrics_frame.to_csv(EVAL_DIR / "heldout_metrics.csv", index=False)

    cv_models = pd.read_csv(config.CV_DIR / "model_comparison.csv")
    cv_variants = pd.read_csv(config.CV_DIR / "variant_comparison.csv")
    cv_test_frame = evaluation.cv_vs_test_frame(metrics, cv_models, cv_variants)
    cv_test_frame.to_csv(EVAL_DIR / "cv_vs_heldout.csv", index=False)
    cv_lookup = {(row.model, row.metric): row for row in cv_test_frame.itertuples()}

    step = time.perf_counter()
    risk_frame = evaluation.risk_budget_table(y_test, scores_by_model["random_forest"])
    risk_frame.to_csv(EVAL_DIR / "risk_budgets.csv", index=False)
    capture_frame = evaluation.capture_curve(y_test, scores_by_model["random_forest"])
    capture_frame.to_csv(EVAL_DIR / "capture_curve.csv", index=False)
    tie_frame = evaluation.risk_budget_tie_sensitivity(
        y_test, scores_by_model["random_forest"]
    )
    timings["risk_ranking_s"] = round(time.perf_counter() - step, 2)

    input_counts = {
        "random_forest": schema["best_model"]["n_model_inputs"],
        "logistic_regression_full": schema["variants"]["full"]["n_model_inputs"],
        "logistic_regression_select20": schema["variants"]["select20"]["n_model_inputs"],
        "logistic_regression_select40": schema["variants"]["select40"]["n_model_inputs"],
        "logistic_regression_pca95": schema["variants"]["pca95"]["n_model_inputs"],
        "majority_baseline": 0,
    }
    variant_rows = []
    for model, variant in (
        ("logistic_regression_full", "full"),
        ("logistic_regression_select20", "select20"),
        ("logistic_regression_select40", "select40"),
        ("logistic_regression_pca95", "pca95"),
    ):
        record = {"model": model, "variant": variant, "n_inputs": input_counts[model]}
        record.update({key: metrics[model][key] for key in evaluation.METRIC_KEYS})
        for key in ("tn", "fp", "fn", "tp", "predicted_failures"):
            record[key] = metrics[model][key]
        variant_rows.append(record)
    variant_frame = pd.DataFrame(variant_rows).sort_values(
        "average_precision", ascending=False
    )
    variant_frame.to_csv(EVAL_DIR / "heldout_variant_comparison.csv", index=False)

    step = time.perf_counter()
    intervals = {
        name: evaluation.bootstrap_confidence(y_test, scores)
        for name, scores in scores_by_model.items()
    }
    bootstrap_frame = evaluation.bootstrap_frame(metrics, intervals)
    bootstrap_frame.to_csv(EVAL_DIR / "bootstrap_intervals.csv", index=False)
    timings["bootstrap_s"] = round(time.perf_counter() - step, 2)

    step = time.perf_counter()
    feature_frame = evaluation.feature_analysis(
        pipeline_records["random_forest"]["pipeline"], X_train, X_test, schema
    )
    (EVAL_DIR / "feature_analysis.json").write_text(
        json.dumps(feature_frame, indent=2), encoding="utf-8"
    )
    timings["feature_analysis_s"] = round(time.perf_counter() - step, 2)

    rank_order = np.argsort(-scores_by_model["random_forest"], kind="stable")
    ranks = np.empty(len(rank_order), dtype=int)
    ranks[rank_order] = np.arange(1, len(rank_order) + 1)
    predictions = pd.DataFrame(
        {
            "row_id": test_ids,
            "timestamp": split.loc[split["partition"] == config.PARTITION_TEST, "timestamp"]
            .dt.strftime(config.TIMESTAMP_FORMAT)
            .to_numpy(),
            "y_true": y_test,
            "failure_score_uncalibrated": np.round(scores_by_model["random_forest"], 6),
            "predicted_label_at_0.5": np.where(
                scores_by_model["random_forest"] >= evaluation.THRESHOLD,
                config.FAIL_LABEL,
                config.PASS_LABEL,
            ),
            "risk_rank": ranks,
        }
    )
    for row in risk_frame.itertuples():
        predictions[f"inspected_at_{row.budget_pct}pct"] = ranks <= row.records_inspected
    predictions.sort_values("risk_rank").to_csv(EVAL_DIR / "heldout_predictions.csv", index=False)

    step = time.perf_counter()
    stage2_figures.plot_pr_roc(
        y_test,
        {name: scores for name, scores in scores_by_model.items()},
        config.FIGURE_DIR / "stage2a_pr_roc.png",
    )
    stage2_figures.plot_confusions(metrics, config.FIGURE_DIR / "stage2a_confusion.png")
    stage2_figures.plot_risk_budget(risk_frame, capture_frame,
                                    config.FIGURE_DIR / "stage2a_risk_budget.png")
    stage2_figures.plot_cv_vs_test(cv_test_frame, config.FIGURE_DIR / "stage2a_cv_vs_test.png")
    stage2_figures.plot_rf_importance(
        feature_frame["random_forest_top_features"],
        config.FIGURE_DIR / "stage2a_rf_importance.png",
    )
    timings["figures_s"] = round(time.perf_counter() - step, 2)

    tree_record = metrics["random_forest"]
    wilson = evaluation.wilson_interval(tree_record["tp"], tree_record["tp"] + tree_record["fn"])
    bootstrap_rf = intervals["random_forest"]["intervals"]
    top_features = feature_frame["random_forest_top_features"]
    rf_ap_cv = cv_lookup[("random_forest", "average_precision")]
    rf_auc_cv = cv_lookup[("random_forest", "roc_auc")]
    select40_auc_cv = cv_lookup[("logistic_regression_select40", "roc_auc")]
    select40_ap_cv = cv_lookup[("logistic_regression_select40", "average_precision")]
    lr_deltas = "; ".join(
        f"{variant} AP {cv_lookup[(model, 'average_precision')].delta_test_minus_cv:+.3f} "
        f"/ ROC-AUC {cv_lookup[(model, 'roc_auc')].delta_test_minus_cv:+.3f}"
        for model, variant in (
            ("logistic_regression_full", "full"),
            ("logistic_regression_select20", "select20"),
            ("logistic_regression_pca95", "pca95"),
        )
    )
    prevalence = float((y_test == config.FAIL_LABEL).mean())
    budget_rows = {int(row.budget_pct): row for row in risk_frame.itertuples()}
    tie_rows = {int(row.budget_pct): row for row in tie_frame.itertuples()}
    tie20 = tie_rows[20]
    tie30 = tie_rows[30]
    min20_lift = tie20.min_failures_found / budget_rows[20].expected_failures_if_random
    audit_meta = json.loads((config.META_DIR / "audit.json").read_text(encoding="utf-8"))
    duplicate_group_sizes = sorted(
        len(group)
        for group in audit_meta["degeneracy"]["duplicate_column_groups"]
    )
    duplicate_sizes_text = ", ".join(str(size) for size in duplicate_group_sizes[:-1])
    duplicate_sizes_text += f", and {duplicate_group_sizes[-1]}"
    flagging = [
        name for name, record in metrics.items()
        if name != "majority_baseline" and record["predicted_failures"] > 0
    ]
    silent = [
        name for name in metrics
        if name != "majority_baseline" and name not in flagging
    ]
    flagging_text = (
        "Models predicting at least one held-out failure at threshold 0.5: "
        + ", ".join(
            f"{name} ({metrics[name]['predicted_failures']} "
            f"{'record' if metrics[name]['predicted_failures'] == 1 else 'records'}, "
            f"balanced accuracy {metrics[name]['balanced_accuracy']:.3f})"
            for name in flagging
        )
        + "."
        if flagging else "No frozen model predicts a failure at threshold 0.5."
    )
    silent_text = (
        "Models predicting no failures: " + ", ".join(silent) + "."
        if silent else "Every frozen model predicts at least one failure."
    )

    step = time.perf_counter()
    report = f"""# SiliconGuard AI - Stage 2A: Held-out Evaluation and Feature Analysis

Scope: evaluation of the frozen Stage 1 pipelines on the chronological held-out
partition (313 records, 17 failures). No model was retrained or retuned,
thresholds are not tuned on held-out data, and the dataset and split are
unchanged.

## 1. Frozen configuration

- Decisions fixed before evaluation: threshold **0.5** (default), metrics,
  inspection budgets 5/10/20/30%, bootstrap 2000 rounds (seed 42).
- Persisted pipelines evaluated: Random Forest (444 inputs) and the four frozen
  Logistic Regression variants (full 444, ANOVA-20, ANOVA-40, PCA-95/159).
- Majority-class baseline: `DummyClassifier(strategy='most_frequent')` fitted on
  training labels only; failure score is constant 0.0.
- Stage 1 models that were **not persisted**: Decision Tree, KNN, and the Stage 1
  Dummy(prior). They cannot be scored on the held-out partition without
  retraining, which Stage 2A forbids; only their Stage 1 CV metrics survive.
- Freeze manifest with artifact hashes: `artifacts/metadata/stage2a_freeze.json`.

## 2. Held-out metrics at threshold 0.5

{md_table(metrics_frame, ["model", "n", "accuracy", "balanced_accuracy", "failure_precision", "failure_recall", "failure_f1", "roc_auc", "average_precision", "mcc"], ["Model", "n", "Accuracy", "Balanced acc.", "Fail precision", "Fail recall", "Fail F1", "ROC-AUC", "AP", "MCC"])}

Confusion matrices (rows: true class, columns: predicted class):

{md_table(metrics_frame, ["model", "tn", "fp", "fn", "tp", "predicted_failures"], ["Model", "TN", "FP", "FN", "TP", "Predicted fails"])}

The held-out result is clearly weaker than the Stage 1 estimate. Random Forest
AP is {tree_record['average_precision']:.3f} against a {prevalence:.3f} failure
prevalence and its ROC-AUC is {tree_record['roc_auc']:.3f}; the bootstrap
intervals in section 7 include chance-level performance, so this partition does
not support a reliable ranking claim. {flagging_text} {silent_text} In
particular, the primary Random Forest has **zero failure recall** at the fixed
0.5 threshold ({tree_record['tp']} of 17 held-out failures flagged). Failure scores
are **uncalibrated** ranking scores, not verified probabilities.

## 3. Stage 1 cross-validation versus held-out

{md_table(cv_test_frame[cv_test_frame['metric'].isin(['average_precision', 'roc_auc', 'balanced_accuracy', 'failure_recall', 'mcc'])], ["model", "metric", "cv_mean", "cv_std", "test_value", "delta_test_minus_cv"], ["Model", "Metric", "CV mean", "CV std", "Held-out", "Delta"])}

Delta = held-out minus CV mean. On the later period the Random Forest lost
{abs(rf_ap_cv.delta_test_minus_cv):.3f} AP ({rf_ap_cv.cv_mean:.3f} to
{rf_ap_cv.test_value:.3f}) and {abs(rf_auc_cv.delta_test_minus_cv):.3f} ROC-AUC
({rf_auc_cv.cv_mean:.3f} to {rf_auc_cv.test_value:.3f}), with zero failure recall
at the fixed 0.5 threshold. Held-out AP was above the CV mean for all four
Logistic Regression variants, but ROC-AUC was not:
`logistic_regression_select40` ROC-AUC fell from {select40_auc_cv.cv_mean:.3f}
to {select40_auc_cv.test_value:.3f}
(delta {select40_auc_cv.delta_test_minus_cv:+.3f}) even though its AP rose from
{select40_ap_cv.cv_mean:.3f} to {select40_ap_cv.test_value:.3f}
(delta {select40_ap_cv.delta_test_minus_cv:+.3f}). The other three rose on both
metrics: {lr_deltas}. These are single-partition comparisons, not evidence that
any variant generalises better. With 17 held-out failures the gaps sit inside
sampling uncertainty, but the random-CV model ordering (Random Forest first) is
not reproduced chronologically.

## 4. Random Forest risk ranking at fixed inspection budgets

{md_table(risk_frame, ["budget_pct", "records_inspected", "failures_inspected", "failure_coverage", "precision_inspected", "expected_failures_if_random", "lift"], ["Budget %", "Inspected", "Failures found", "Failure coverage", "Failure rate inspected", "Expected if random", "Lift"])}

Ranking is independent of the 0.5 threshold: records are ordered by descending
failure score. Lift is modest and non-monotonic: {budget_rows[5].lift:.2f}x at 5%,
{budget_rows[10].lift:.2f}x at 10%, {budget_rows[20].lift:.2f}x at 20% and
{budget_rows[30].lift:.2f}x at 30%. At the 5% budget only
{budget_rows[5].failures_inspected} of 17 failures falls inside the
{budget_rows[5].records_inspected} highest-ranked records
({budget_rows[5].expected_failures_if_random:.2f} expected under random
inspection); the 20% budget captures {budget_rows[20].failure_coverage:.0%} of the
failures. Given the weak ranking signal, these budgets are diagnostics rather than
an operational inspection policy.

Tie sensitivity at the budget cutoffs: the 5% and 10% cutoffs have no
boundary tie. At 20% the cutoff score {tie20.cutoff_score:.6f} falls inside a
{tie20.tied_at_cutoff}-record tie group, so tie-breaking can change captured
failures from {tie20.min_failures_found} (coverage {tie20.min_failure_coverage:.3f},
lift {min20_lift:.2f}x) to the deterministic
{tie20.deterministic_failures_found} (coverage {tie20.max_failure_coverage:.3f},
lift {budget_rows[20].lift:.2f}x). At 30% the cutoff score
{tie30.cutoff_score:.6f} also falls inside a tie group
({tie30.tied_at_cutoff} tied records), but the captured failure count remains
{tie30.deterministic_failures_found} regardless of tie order. Ties are broken by
input row order in the saved table.

## 5. Feature reduction comparison (held-out, frozen pipelines)

{md_table(variant_frame, ["variant", "n_inputs", "accuracy", "balanced_accuracy", "failure_precision", "failure_recall", "failure_f1", "roc_auc", "average_precision", "mcc"], ["Variant", "Inputs", "Accuracy", "Balanced acc.", "Fail precision", "Fail recall", "Fail F1", "ROC-AUC", "AP", "MCC"])}

ANOVA-20 gives the best held-out ranking (AP
{metrics['logistic_regression_select20']['average_precision']:.3f}, ROC-AUC
{metrics['logistic_regression_select20']['roc_auc']:.3f}) with 20 of 444 inputs,
followed by the full set
({metrics['logistic_regression_full']['average_precision']:.3f}), ANOVA-40
({metrics['logistic_regression_select40']['average_precision']:.3f}) and PCA-95
({metrics['logistic_regression_pca95']['average_precision']:.3f}). At threshold 0.5
the ANOVA variants flag a single record (precision 1.0, recall
{metrics['logistic_regression_select20']['failure_recall']:.3f}), while the full
and PCA pipelines flag four records each (TP=2, FP=2; precision
{metrics['logistic_regression_full']['failure_precision']:.3f}, recall
{metrics['logistic_regression_full']['failure_recall']:.3f}). Small
record-count differences are not decision-grade evidence, and no variant produces
a usable
operating point at the default threshold.

## 6. Feature and missing-value analysis

- Random Forest input features: {feature_frame['model_input_features']};
  {feature_frame['dropped_high_missing_train']} columns were dropped by the
  training-fold missingness filter and {feature_frame['constant_removed_train']}
  constant columns were removed.
- Top-20 features by mean decrease in impurity capture
  {feature_frame['random_forest_top20_importance_share'] * 100:.1f}% of the total
  importance. Highest-ranked identifiers:
  {", ".join(item['feature_id'] for item in top_features[:10])}.
- ANOVA-20 and ANOVA-40 share {feature_frame['anova20_within_anova40']} identifiers;
  the Random Forest top-20 overlaps ANOVA-20 in
  {feature_frame['rf_top20_overlap_with_anova20']} features, so impurity-based and
  ANOVA-based rankings agree only weakly.
- PCA-95 uses {feature_frame['pca95']['components']} components explaining
  {feature_frame['pca95']['explained_variance_sum'] * 100:.2f}% of the variance of
  the {feature_frame['pca95']['input_features']} post-filter features.
- Missing values: after the training-fold column filter the test partition has
  {feature_frame['missing_value_handling']['test_imputed_cells']} missing cells
  ({feature_frame['missing_value_handling']['test_imputed_pct']:.2f}% of
  {feature_frame['missing_value_handling']['test_cells_after_column_filter']}),
  compared with {feature_frame['missing_value_handling']['train_imputed_pct']:.2f}%
  in training. All are filled with training-fold medians stored in the persisted
  pipeline; rows with at least one imputed cell:
  {feature_frame['missing_value_handling']['test_rows_with_missing']} of
  {feature_frame['missing_value_handling']['test_rows']}.
- All identifiers are anonymous (`S000`-`S589`). No physical sensor meaning,
  unit, or process interpretation is claimed.
- Coefficient interpretation and collinearity: this repository contains no
  features named `p1`-`p4` and no saved raw-vs-standardized coefficient table.
  The Logistic Regression pipelines receive standardized features
  (`StandardScaler` inside each pipeline), so coefficients would be on a
  standardized scale, not raw-unit effects. The audit's
  {len(duplicate_group_sizes)} exact duplicate-column groups (sizes
  {duplicate_sizes_text}) remain in the full feature set, creating exact
  collinearity; individual coefficients are unstable and are not interpreted as
  causal or per-unit effects.

## 7. Uncertainty and interpretation

- Only **17 failures** exist in the held-out partition. Failure recall is
  {tree_record['failure_recall']:.3f} with a Wilson 95% interval of
  [{wilson[0]:.3f}, {wilson[1]:.3f}]; a single record moves recall by
  {1 / 17:.3f}.
- Bootstrap 95% intervals (2000 IID row resamples of the 313 held-out records,
  seed 42) are post-hoc descriptive summaries, not pre-registered bounds; they
  resample individual rows and ignore timestamp grouping and chronological
  dependence, so they are not time-aware. For the Random Forest:
  AP [{bootstrap_rf['average_precision']['lower']:.3f},
  {bootstrap_rf['average_precision']['upper']:.3f}],
  ROC-AUC [{bootstrap_rf['roc_auc']['lower']:.3f},
  {bootstrap_rf['roc_auc']['upper']:.3f}],
  balanced accuracy [{bootstrap_rf['balanced_accuracy']['lower']:.3f},
  {bootstrap_rf['balanced_accuracy']['upper']:.3f}].
  The AP interval starts below the {prevalence:.3f} held-out prevalence and the
  ROC-AUC interval includes 0.5, so chance-level ranking cannot be excluded.
  Intervals this wide do not support strong claims about deployment accuracy.
- Brier score and expected calibration error (ECE) are not part of the saved
  Stage 2A tables. Because failure scores are uncalibrated, any Brier/ECE
  calculation would be post-hoc descriptive only and would not establish
  calibration or justify an operational threshold.
- Random stratified CV inside the training partition answers "how well does the
  model generalise to randomly held-out records from the same period". The same
  random folds were used for model and hyperparameter selection, so CV means are
  model-selection scores, not unbiased generalisation estimates. The
  chronological test evaluates a later period, so drift, process changes, and
  seasonality are inside the estimate. The two numbers are not interchangeable;
  the held-out value is the honest one for future records.
- A training-only forward-chaining diagnostic (`modeling.forward_chaining_cv`)
  can score later training-period timestamp blocks using only earlier training
  blocks and the same frozen configurations. It is documented as a diagnostic
  only: it uses no held-out rows or labels, was not used for selection, and does
  not establish better generalisation.
- Because scores are uncalibrated, any operational threshold must be chosen and
  validated on data that is not used for this report.

## 8. Reproducible installation (TLS)

Certificate verification is never disabled and `--trusted-host` must not be used.

- Runtime dependencies: `-r requirements.txt`
- Development/test dependencies: `-r requirements-dev.txt` (adds pytest)
- Preferred: `uv pip install --python .venv/Scripts/python.exe --system-certs -r requirements.txt`
  (uv resolves certificates through the operating-system store).
- pip: `python -m pip install --use-feature=truststore -r requirements.txt`
  (uses the OS store through `truststore`).
- On a network with a private TLS-terminating proxy, install the organization's
  CA certificate in the operating-system trust store; the commands above then
  work unchanged. No environment-specific install success or package count is
  recorded in this generated report.

## 9. Artifacts

- `artifacts/evaluation/`: held-out metrics, CV comparison, risk budgets, capture
  curve, bootstrap intervals, variant comparison, predictions, feature analysis.
- `artifacts/metadata/stage2a_freeze.json`, `stage2a_summary.json`.
- `artifacts/figures/stage2a_*.png`: PR/ROC, confusion matrices, risk budget,
  CV vs held-out, Random Forest importance.
- Stage 1 artifacts were not modified by Stage 2A; the Stage 2A checksum
  manifest pins the evaluation tables, figures, freeze/summary metadata, and
  this report.

## 10. Limitations

- 313 held-out records and 17 failures limit statistical power; a single
  failure moves recall by {1 / 17:.3f}.
- No calibration, no threshold optimisation, and no new algorithms in this stage.
  Bootstrap intervals are IID row-level post-hoc summaries and not time-aware;
  Brier/ECE and calibration curves are not reported.
- Hyperparameter search was an exhaustive small grid, not stratified-uniform
  random search or Latin Hypercube sampling (LHS); no sampling sensitivity
  analysis was performed.
- Random Forest importance is impurity-based (MDI), not permutation importance;
  permutation and consumer-permutation sensitivity were not assessed, and
  duplicated or correlated feature groups can share or mask importance.
- Anonymous features prevent any process-level or causal interpretation; no
  `p1`-`p4` identifiers exist and standardized Logistic Regression coefficients
  are not raw-unit or causal effects.
- This stage is an offline estimate; no production or deployment claim is made.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    timings["report_s"] = round(time.perf_counter() - step, 2)

    post_hashes = {
        "pipelines": {
            name: evaluation.sha256_file(config.MODEL_DIR / Path(record["artifact"]).name)
            for name, record in pipeline_records.items()
        },
        "split": evaluation.sha256_file(config.PROCESSED_DIR / "split.csv"),
    }
    frozen = manifest["persisted_pipelines"]
    integrity = {
        "pipelines_unchanged": all(
            post_hashes["pipelines"][name] == frozen[name]["sha256"]
            for name in frozen
        ),
        "split_unchanged": post_hashes["split"] == manifest["frozen_inputs"]["split"]["sha256"],
        "retraining_performed": False,
        "threshold_tuning_performed": False,
    }
    if not (integrity["pipelines_unchanged"] and integrity["split_unchanged"]):
        raise RuntimeError(f"Frozen inputs changed during Stage 2A: {integrity}")

    timings["total_s"] = round(time.perf_counter() - started, 2)
    summary = {
        "stage": "2A",
        "frozen_utc": manifest["frozen_utc"],
        "held_out": {
            "records": int(len(y_test)),
            "failures": int((y_test == config.FAIL_LABEL).sum()),
            "prevalence": round(float((y_test == config.FAIL_LABEL).mean()), 4),
            "threshold": evaluation.THRESHOLD,
        },
        "models_evaluated": list(metrics),
        "stage1_models_not_persisted": list(evaluation.STAGE1_NOT_PERSISTED),
        "heldout_metrics": metrics_frame.to_dict(orient="records"),
        "risk_budgets": risk_frame.to_dict(orient="records"),
        "variant_comparison": variant_frame.to_dict(orient="records"),
        "feature_analysis": feature_frame,
        "uncertainty": {
            "failure_recall_wilson_95": [round(value, 4) for value in wilson],
            "bootstrap": intervals,
        },
        "integrity": integrity,
        "timings_seconds": timings,
    }
    (config.META_DIR / "stage2a_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    checksums = {
        str(path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"): evaluation.sha256_file(path)
        for path in sorted(list(EVAL_DIR.glob("*")) + list(config.FIGURE_DIR.glob("stage2a_*"))
                           + [REPORT_PATH, config.META_DIR / "stage2a_freeze.json",
                              config.META_DIR / "stage2a_summary.json"])
    }
    (config.META_DIR / "stage2a_checksums.json").write_text(
        json.dumps(checksums, indent=2), encoding="utf-8"
    )

    print(json.dumps({
        "held_out": summary["held_out"],
        "models": {name: round(record["average_precision"], 4) for name, record in metrics.items()},
        "random_forest_ap": round(tree_record["average_precision"], 4),
        "risk_lift": risk_frame[["budget_pct", "lift"]].to_dict(orient="records"),
        "timings": timings,
        "integrity": integrity,
    }, indent=2))
    return summary


if __name__ == "__main__":
    main()
