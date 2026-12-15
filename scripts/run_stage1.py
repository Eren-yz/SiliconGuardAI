"""Run the full Stage 1 pipeline: audit, split, CV comparison, and artifacts."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib

from silicon_guard import audit, config, dataset, figures, modeling, preprocessing, splitting


def sha256(path: Path) -> str:
    return dataset.sha256_file(path)


def fit_pipeline(model_name: str, params: dict, variant: str, X, y) -> object:
    spec = next(spec for spec in modeling.model_zoo() if spec.name == model_name)
    pipeline = preprocessing.build_pipeline(spec.estimator, variant=variant, scale=spec.scale)
    pipeline.set_params(**{f"model__{key}": value for key, value in params.items()})
    pipeline.fit(X, y)
    return pipeline


def main() -> dict:
    timings: dict[str, float] = {}
    started = time.perf_counter()
    config.ensure_directories()

    step = time.perf_counter()
    provenance = dataset.write_provenance()
    features, target, timestamps = dataset.load_dataset()
    timings["load_and_provenance_s"] = round(time.perf_counter() - step, 2)

    step = time.perf_counter()
    audit_report = audit.run_audit(features, target, timestamps)
    timings["audit_s"] = round(time.perf_counter() - step, 2)

    step = time.perf_counter()
    train_idx, test_idx, split_info = splitting.persist_split(features, target, timestamps)
    timings["split_s"] = round(time.perf_counter() - step, 2)

    X_train = features.iloc[train_idx].reset_index(drop=True)
    y_train = target.iloc[train_idx].reset_index(drop=True)
    folds = modeling.build_folds(y_train)

    step = time.perf_counter()
    zoo_results, zoo_folds, best_config = modeling.evaluate_zoo(X_train, y_train, folds)
    timings["model_zoo_cv_s"] = round(time.perf_counter() - step, 2)
    zoo_results.to_csv(config.CV_DIR / "model_comparison.csv", index=False)
    zoo_folds.to_csv(config.CV_DIR / "model_fold_scores.csv", index=False)

    lr_params = json.loads(
        zoo_results.loc[zoo_results["model"] == "logistic_regression", "params"].iloc[0]
    )

    step = time.perf_counter()
    variant_results, variant_folds = modeling.evaluate_variants(
        X_train, y_train, folds, lr_params
    )
    timings["variant_cv_s"] = round(time.perf_counter() - step, 2)
    variant_results.to_csv(config.CV_DIR / "variant_comparison.csv", index=False)
    variant_folds.to_csv(config.CV_DIR / "variant_fold_scores.csv", index=False)

    step = time.perf_counter()
    best_params = json.loads(best_config["params"])
    best_spec = next(s for s in modeling.model_zoo() if s.name == best_config["model"])
    best_pipeline = fit_pipeline(
        best_config["model"], best_params, best_config["variant"], X_train, y_train
    )
    best_model_path = config.MODEL_DIR / "best_model.joblib"
    joblib.dump(best_pipeline, best_model_path, compress=3)
    best_names, best_trace = preprocessing.preprocessing_trace(best_pipeline, X_train)

    variant_metadata = {}
    for variant in preprocessing.VARIANTS:
        pipeline = fit_pipeline("logistic_regression", lr_params, variant, X_train, y_train)
        path = config.MODEL_DIR / f"lr_{variant}.joblib"
        joblib.dump(pipeline, path, compress=3)
        names, trace = preprocessing.preprocessing_trace(pipeline, X_train)
        variant_metadata[variant] = {
            "model": "logistic_regression",
            "params": lr_params,
            "scale": True,
            "pipeline_artifact": str(path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
            "trace": trace,
            "n_model_inputs": len(names),
            "selected_feature_ids": names,
            "description": preprocessing.variant_description(pipeline),
            "sha256": sha256(path),
        }
    timings["final_fit_and_serialization_s"] = round(time.perf_counter() - step, 2)

    schema = {
        "raw_feature_count": int(features.shape[1]),
        "raw_feature_ids": list(features.columns),
        "excluded_from_model_inputs": ["timestamp", "label"],
        "best_model": {
            "model": best_config["model"],
            "variant": best_config["variant"],
            "params": best_params,
            "pipeline_artifact": "artifacts/models/best_model.joblib",
            "trace": best_trace,
            "n_model_inputs": len(best_names),
            "selected_feature_ids": best_names,
            "sha256": sha256(best_model_path),
        },
        "variants": variant_metadata,
    }
    (config.META_DIR / "feature_schema.json").write_text(
        json.dumps(schema, indent=2), encoding="utf-8"
    )
    (config.META_DIR / "best_model.json").write_text(
        json.dumps(
            {
                **best_config,
                **schema["best_model"],
                "cv_metrics": zoo_results.iloc[0].to_dict(),
                "cv_note": (
                    "Random stratified 5-fold CV inside the chronological training "
                    "partition; not a temporal validation estimate. Test partition "
                    "was not used in Stage 1."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    step = time.perf_counter()
    figures.plot_missingness(features, config.FIGURE_DIR / "missingness.png")
    figures.plot_class_balance(target, config.FIGURE_DIR / "class_balance.png")
    figures.plot_model_comparison(zoo_folds, config.FIGURE_DIR / "model_comparison.png")
    figures.plot_variant_comparison(variant_folds, config.FIGURE_DIR / "variant_comparison.png")
    figures.plot_feature_distributions(features, config.FIGURE_DIR / "feature_distributions.png")
    timings["figures_s"] = round(time.perf_counter() - step, 2)

    timings["total_s"] = round(time.perf_counter() - started, 2)
    summary = {
        "dataset": {
            "rows": int(features.shape[0]),
            "features": int(features.shape[1]),
            "feature_count_matches_documentation": provenance["verified"][
                "feature_count_matches_documentation"
            ],
            "label_counts": provenance["verified"]["label_counts"],
        },
        "audit": audit_report,
        "split": split_info,
        "cv_folds": {
            "folds": config.CV_FOLDS,
            "scheme": "StratifiedKFold(shuffle=True, random_state=42) inside training partition",
            "interpretation": "random CV within the training partition; not temporal validation",
        },
        "model_comparison": zoo_results.to_dict(orient="records"),
        "variant_comparison": variant_results.to_dict(orient="records"),
        "selected_model": best_config,
        "timings_seconds": timings,
        "test_partition_evaluated": False,
    }
    (config.META_DIR / "stage1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Checksums are written last so every artifact, including this summary, is covered.
    checksums = {
        str(path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"): sha256(path)
        for path in sorted(config.ARTIFACT_DIR.rglob("*"))
        if path.is_file() and path.name != "checksums.json"
    }
    (config.META_DIR / "checksums.json").write_text(
        json.dumps(checksums, indent=2), encoding="utf-8"
    )

    print(json.dumps(
        {
            "shape": summary["dataset"],
            "split": {
                "train_rows": split_info["train_rows"],
                "test_rows": split_info["test_rows"],
                "train_fail": split_info["train_class_balance"]["fail_+1"],
                "test_fail": split_info["test_class_balance"]["fail_+1"],
                "duplicate_leakage": split_info["duplicate_leakage"]["test_rows_duplicating_train_rows"],
            },
            "best": [best_config["model"], best_config["params"],
                     float(zoo_results.iloc[0]["mean_average_precision"])],
            "timings": timings,
        },
        indent=2,
    ))
    return summary


if __name__ == "__main__":
    main()
