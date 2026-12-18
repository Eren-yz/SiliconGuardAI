"""Stage 2A held-out evaluation, risk budget, and analysis tests."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from silicon_guard import config, evaluation

EVAL = config.ARTIFACT_DIR / "evaluation"
REPORT = config.PROJECT_ROOT / "reports" / "stage2a_report.md"


@pytest.fixture(scope="session")
def freeze():
    return json.loads((config.META_DIR / "stage2a_freeze.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def metrics_table():
    return pd.read_csv(EVAL / "heldout_metrics.csv").set_index("model")


@pytest.fixture(scope="session")
def predictions():
    return pd.read_csv(EVAL / "heldout_predictions.csv")


@pytest.fixture(scope="session")
def risk_table():
    return pd.read_csv(EVAL / "risk_budgets.csv")


@pytest.fixture(scope="session")
def summary():
    return json.loads((config.META_DIR / "stage2a_summary.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def feature_analysis():
    return json.loads((EVAL / "feature_analysis.json").read_text(encoding="utf-8"))


def test_freeze_precedes_evaluation_and_pins_models(freeze):
    assert freeze["frozen_before_heldout_evaluation"] is True
    assert freeze["decision_threshold"] == 0.5
    assert "not tuned" in freeze["threshold_policy"]
    assert freeze["retraining"].startswith("none")
    assert freeze["inspection_budgets"] == [0.05, 0.10, 0.20, 0.30]
    assert freeze["bootstrap"] == {"rounds": 2000, "seed": 42}
    for name, record in freeze["persisted_pipelines"].items():
        path = config.PROJECT_ROOT / record["artifact"]
        assert path.exists(), name
        assert evaluation.sha256_file(path) == record["sha256"], name
    split_path = config.PROJECT_ROOT / freeze["frozen_inputs"]["split"]["path"]
    assert evaluation.sha256_file(split_path) == freeze["frozen_inputs"]["split"]["sha256"]


def test_freeze_contains_no_heldout_labels(freeze):
    payload = json.dumps(freeze)
    assert "y_true" not in payload and "test_labels" not in payload
    assert any("labels" in note for note in freeze["notes"])


def test_unpersisted_stage1_models_are_declared(freeze):
    declared = " ".join(freeze["stage1_models_not_persisted"])
    assert "decision_tree" in declared and "knn" in declared and "dummy" in declared
    assert len(freeze["persisted_pipelines"]) == 5


def test_all_persisted_pipelines_and_baseline_are_reported(metrics_table):
    expected = {
        "random_forest",
        "logistic_regression_full",
        "logistic_regression_select20",
        "logistic_regression_select40",
        "logistic_regression_pca95",
        "majority_baseline",
    }
    assert set(metrics_table.index) == expected
    for metric in evaluation.METRIC_KEYS:
        assert metric in metrics_table.columns


def test_confusion_matrices_are_consistent(metrics_table):
    for model, row in metrics_table.iterrows():
        assert row["n"] == 313
        assert row["tp"] + row["fn"] == 17
        assert row["tn"] + row["fp"] == 296
        assert row["predicted_failures"] == row["tp"] + row["fp"]
        assert row["threshold"] == 0.5
        assert np.isclose(row["accuracy"], (row["tp"] + row["tn"]) / 313, atol=1e-6)
        assert row["average_precision"] > 0
    rf = metrics_table.loc["random_forest"]
    assert rf["predicted_failures"] == 0
    assert rf["failure_recall"] == 0.0
    assert rf["failure_precision"] == 0.0


def test_core_evaluation_predictions_and_intervals():
    y_true = np.array([-1, -1, 1, 1, -1, 1])
    scores = np.array([0.1, 0.2, 0.9, 0.4, 0.6, 0.8])
    metrics = evaluation.evaluate_predictions(y_true, scores, threshold=0.5)
    assert metrics["threshold"] == 0.5
    assert metrics["n"] == 6
    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (2, 1, 1, 2)
    assert metrics["failure_precision"] == pytest.approx(2 / 3)
    assert metrics["failure_recall"] == pytest.approx(2 / 3)
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["average_precision"] <= 1.0
    low, high = evaluation.wilson_interval(0, 17)
    assert low == 0.0 and 0.1 < high < 0.25
    assert evaluation.inspected_count(313, 0.05) == 16
    assert evaluation.inspected_count(5, 0.05) == 1


def test_tie_sensitivity_matches_saved_risk_budgets(predictions, risk_table):
    sensitivity = evaluation.risk_budget_tie_sensitivity(
        predictions["y_true"].to_numpy(),
        predictions["failure_score_uncalibrated"].to_numpy(),
    )
    assert sensitivity["budget_pct"].tolist() == [5, 10, 20, 30]
    assert sensitivity["deterministic_failures_found"].tolist() == (
        risk_table["failures_inspected"].tolist()
    )
    by_budget = sensitivity.set_index("budget_pct")
    assert bool(by_budget.loc[5, "boundary_tie"]) is False
    assert bool(by_budget.loc[10, "boundary_tie"]) is False
    assert bool(by_budget.loc[20, "boundary_tie"]) is True
    assert by_budget.loc[20, "min_failures_found"] == 5
    assert by_budget.loc[20, "max_failures_found"] == 6
    assert by_budget.loc[30, "min_failures_found"] == 7
    assert by_budget.loc[30, "max_failures_found"] == 7
    assert (sensitivity["min_failures_found"] <= sensitivity["deterministic_failures_found"]).all()
    assert (sensitivity["deterministic_failures_found"] <= sensitivity["max_failures_found"]).all()


def test_predictions_use_frozen_split_and_default_threshold(predictions):
    split = pd.read_csv(config.PROCESSED_DIR / "split.csv")
    test_ids = set(split.loc[split["partition"] == "test", "row_id"])
    assert len(predictions) == 313
    assert set(predictions["row_id"]) == test_ids
    assert predictions["row_id"].is_unique
    assert set(predictions["y_true"]) == {config.PASS_LABEL, config.FAIL_LABEL}
    scores = predictions["failure_score_uncalibrated"]
    assert scores.between(0.0, 1.0).all()
    expected = np.where(scores >= 0.5, config.FAIL_LABEL, config.PASS_LABEL)
    assert (predictions["predicted_label_at_0.5"].to_numpy() == expected).all()
    assert sorted(predictions["risk_rank"]) == list(range(1, 314))


def test_risk_budget_arithmetic(risk_table, predictions):
    assert list(risk_table["budget_pct"]) == [5, 10, 20, 30]
    assert list(risk_table["records_inspected"]) == [16, 31, 63, 94]
    failures = 17
    for row in risk_table.itertuples():
        assert 0 <= row.failures_inspected <= failures
        assert np.isclose(row.failure_coverage, row.failures_inspected / failures, atol=1e-3)
        assert np.isclose(
            row.expected_failures_if_random, row.records_inspected * failures / 313, atol=1e-2
        )
        assert np.isclose(
            row.lift, row.failure_coverage / (row.records_inspected / 313), atol=2e-3
        )
        flagged = predictions.loc[predictions[f"inspected_at_{row.budget_pct}pct"]]
        assert len(flagged) == row.records_inspected
        assert int((flagged["y_true"] == config.FAIL_LABEL).sum()) == row.failures_inspected


def test_cv_comparison_matches_stage1_tables():
    frame = pd.read_csv(EVAL / "cv_vs_heldout.csv")
    assert len(frame) == 5 * len(evaluation.METRIC_KEYS)
    assert set(frame["model"]) == {
        "random_forest",
        "logistic_regression_full",
        "logistic_regression_select20",
        "logistic_regression_select40",
        "logistic_regression_pca95",
    }
    for row in frame.itertuples():
        assert np.isclose(row.delta_test_minus_cv, row.test_value - row.cv_mean, atol=1e-3)
    stage1_models = pd.read_csv(config.CV_DIR / "model_comparison.csv")
    rf_cv = stage1_models.loc[stage1_models["model"] == "random_forest", "mean_average_precision"].iloc[0]
    rf_heldout = frame[(frame["model"] == "random_forest") & (frame["metric"] == "average_precision")]["cv_mean"].iloc[0]
    assert np.isclose(rf_cv, rf_heldout, atol=1e-4)


def test_variant_comparison_uses_frozen_inputs(metrics_table):
    frame = pd.read_csv(EVAL / "heldout_variant_comparison.csv")
    assert list(frame["variant"]) == ["select20", "full", "select40", "pca95"]
    assert dict(zip(frame["variant"], frame["n_inputs"])) == {
        "select20": 20,
        "full": 444,
        "select40": 40,
        "pca95": 159,
    }
    for row in frame.itertuples():
        assert np.isclose(
            row.average_precision,
            metrics_table.loc[row.model, "average_precision"],
            atol=1e-6,
        )


def test_bootstrap_intervals_are_ordered(metrics_table):
    frame = pd.read_csv(EVAL / "bootstrap_intervals.csv")
    assert set(frame["rounds"]) == {2000}
    assert set(frame["seed"]) == {42}
    rf = frame[frame["model"] == "random_forest"].set_index("metric")
    for metric in ("average_precision", "roc_auc", "balanced_accuracy"):
        row = rf.loc[metric]
        assert row["bootstrap_lower"] <= row["point_estimate"] <= row["bootstrap_upper"]
        assert np.isclose(row["point_estimate"], metrics_table.loc["random_forest", metric], atol=1e-4)
    assert rf.loc["roc_auc", "bootstrap_lower"] < 0.6 < rf.loc["roc_auc", "bootstrap_upper"]


def test_feature_analysis_stays_anonymous(feature_analysis):
    pattern = re.compile(r"^S\d{3}$")
    top = feature_analysis["random_forest_top_features"]
    assert len(top) == 20
    assert all(pattern.match(item["feature_id"]) for item in top)
    assert all(pattern.match(feature_id) for feature_id in feature_analysis["anova20_ids"])
    assert 0.0 < feature_analysis["random_forest_top20_importance_share"] < 1.0
    assert feature_analysis["model_input_features"] == 444
    assert feature_analysis["dropped_high_missing_train"] == 24
    assert feature_analysis["pca95"]["components"] == 159
    assert feature_analysis["pca95"]["explained_variance_sum"] >= 0.95
    assert len(feature_analysis["anova20_ids"]) == 20
    assert len(feature_analysis["anova40_ids"]) == 40


def test_missing_value_handling_is_reported(feature_analysis):
    handling = feature_analysis["missing_value_handling"]
    assert handling["test_rows"] == 313
    assert handling["test_cells_after_column_filter"] == 313 * 566
    assert handling["test_imputed_cells"] > 0
    assert handling["test_imputed_cells"] < handling["test_cells_after_column_filter"]
    assert 0 < handling["test_imputed_pct"] < 100
    assert "training-fold medians" in handling["imputation_source"]


def test_summary_records_integrity_and_no_tuning(summary):
    assert summary["stage"] == "2A"
    assert summary["held_out"] == {
        "records": 313,
        "failures": 17,
        "prevalence": 0.0543,
        "threshold": 0.5,
    }
    assert summary["integrity"] == {
        "pipelines_unchanged": True,
        "split_unchanged": True,
        "retraining_performed": False,
        "threshold_tuning_performed": False,
    }
    assert summary["models_evaluated"] == [
        "random_forest",
        "logistic_regression_full",
        "logistic_regression_select20",
        "logistic_regression_select40",
        "logistic_regression_pca95",
        "majority_baseline",
    ]


def test_stage2a_checksums_and_figures_exist():
    checksums = json.loads((config.META_DIR / "stage2a_checksums.json").read_text(encoding="utf-8"))
    assert checksums
    for relative, digest in checksums.items():
        path = config.PROJECT_ROOT / relative
        assert path.exists(), relative
        assert evaluation.sha256_file(path) == digest, relative
    for name in ("pr_roc", "confusion", "risk_budget", "cv_vs_test", "rf_importance"):
        figure = config.FIGURE_DIR / f"stage2a_{name}.png"
        assert figure.exists() and figure.stat().st_size > 5_000


def test_report_documents_limits_and_corrects_cv_claims():
    text = REPORT.read_text(encoding="utf-8")
    for heading in ("Held-out metrics", "risk ranking", "Uncertainty", "TLS", "Limitations"):
        assert heading.lower() in text.lower()
    assert "uncalibrated" in text
    assert "17 failures" in text
    assert "--use-feature=truststore" in text
    assert "--system-certs" in text
    assert "certificate verification" in text.lower()
    assert "not tuned" in text.lower()
    # Corrected CV interpretation: select40 ROC-AUC fell despite AP improvement.
    assert "all four frozen" not in text.lower()
    assert "select40" in text.lower() and "0.640" in text
    assert "zero failure recall" in text.lower()
    assert "not time-aware" in text.lower()
    assert "post-hoc descriptive" in text.lower()
    assert "tie" in text.lower()
    assert "flag four records each (TP=2, FP=2" in text
    assert "flag two" not in text.lower()
    generator = (config.PROJECT_ROOT / "scripts" / "run_stage2a.py").read_text(
        encoding="utf-8"
    )
    assert "flag four records each (TP=2, FP=2" in generator
    assert "flag two" not in generator.lower()
    assert "p1" in text.lower() and "p4" in text.lower()
    assert "standardized" in text.lower()
    assert "latin hypercube" in text.lower() or "lhs" in text.lower()
    assert "permutation" in text.lower()
    assert "brier" in text.lower() and "ece" in text.lower()
    assert "Verified in this environment" not in text
