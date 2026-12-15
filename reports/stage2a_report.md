# SiliconGuard AI - Stage 2A: Held-out Evaluation and Feature Analysis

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

| Model | n | Accuracy | Balanced acc. | Fail precision | Fail recall | Fail F1 | ROC-AUC | AP | MCC |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 313 | 0.946 | 0.500 | 0.000 | 0.000 | 0.000 | 0.609 | 0.091 | 0.000 |
| logistic_regression_full | 313 | 0.946 | 0.555 | 0.500 | 0.118 | 0.190 | 0.766 | 0.212 | 0.224 |
| logistic_regression_select20 | 313 | 0.949 | 0.529 | 1.000 | 0.059 | 0.111 | 0.779 | 0.332 | 0.236 |
| logistic_regression_select40 | 313 | 0.949 | 0.529 | 1.000 | 0.059 | 0.111 | 0.640 | 0.204 | 0.236 |
| logistic_regression_pca95 | 313 | 0.946 | 0.555 | 0.500 | 0.118 | 0.190 | 0.730 | 0.194 | 0.224 |
| majority_baseline | 313 | 0.946 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.054 | 0.000 |

Confusion matrices (rows: true class, columns: predicted class):

| Model | TN | FP | FN | TP | Predicted fails |
|---|---|---|---|---|---|
| random_forest | 296 | 0 | 17 | 0 | 0 |
| logistic_regression_full | 294 | 2 | 15 | 2 | 4 |
| logistic_regression_select20 | 296 | 0 | 16 | 1 | 1 |
| logistic_regression_select40 | 296 | 0 | 16 | 1 | 1 |
| logistic_regression_pca95 | 294 | 2 | 15 | 2 | 4 |
| majority_baseline | 296 | 0 | 17 | 0 | 0 |

The held-out result is clearly weaker than the Stage 1 estimate. Random Forest
AP is 0.091 against a 0.054 failure
prevalence and its ROC-AUC is 0.609; the bootstrap
intervals in section 7 include chance-level performance, so this partition does
not support a reliable ranking claim. Models predicting at least one held-out failure at threshold 0.5: logistic_regression_full (4 records, balanced accuracy 0.555), logistic_regression_select20 (1 record, balanced accuracy 0.529), logistic_regression_select40 (1 record, balanced accuracy 0.529), logistic_regression_pca95 (4 records, balanced accuracy 0.555). Models predicting no failures: random_forest. Failure scores
are **uncalibrated** ranking scores, not verified probabilities.

## 3. Stage 1 cross-validation versus held-out

| Model | Metric | CV mean | CV std | Held-out | Delta |
|---|---|---|---|---|---|
| random_forest | balanced_accuracy | 0.500 | 0.000 | 0.500 | 0.000 |
| random_forest | failure_recall | 0.000 | 0.000 | 0.000 | 0.000 |
| random_forest | roc_auc | 0.763 | 0.032 | 0.609 | -0.154 |
| random_forest | average_precision | 0.224 | 0.070 | 0.091 | -0.133 |
| random_forest | mcc | 0.000 | 0.000 | 0.000 | 0.000 |
| logistic_regression_full | balanced_accuracy | 0.540 | 0.014 | 0.555 | 0.015 |
| logistic_regression_full | failure_recall | 0.115 | 0.037 | 0.118 | 0.003 |
| logistic_regression_full | roc_auc | 0.621 | 0.017 | 0.766 | 0.145 |
| logistic_regression_full | average_precision | 0.134 | 0.021 | 0.212 | 0.078 |
| logistic_regression_full | mcc | 0.101 | 0.022 | 0.224 | 0.122 |
| logistic_regression_select20 | balanced_accuracy | 0.496 | 0.003 | 0.529 | 0.034 |
| logistic_regression_select20 | failure_recall | 0.000 | 0.000 | 0.059 | 0.059 |
| logistic_regression_select20 | roc_auc | 0.682 | 0.041 | 0.779 | 0.096 |
| logistic_regression_select20 | average_precision | 0.155 | 0.041 | 0.332 | 0.176 |
| logistic_regression_select20 | mcc | -0.021 | 0.012 | 0.236 | 0.257 |
| logistic_regression_select40 | balanced_accuracy | 0.495 | 0.003 | 0.529 | 0.035 |
| logistic_regression_select40 | failure_recall | 0.000 | 0.000 | 0.059 | 0.059 |
| logistic_regression_select40 | roc_auc | 0.669 | 0.049 | 0.640 | -0.029 |
| logistic_regression_select40 | average_precision | 0.142 | 0.034 | 0.204 | 0.062 |
| logistic_regression_select40 | mcc | -0.024 | 0.012 | 0.236 | 0.260 |
| logistic_regression_pca95 | balanced_accuracy | 0.515 | 0.005 | 0.555 | 0.040 |
| logistic_regression_pca95 | failure_recall | 0.058 | 0.002 | 0.118 | 0.060 |
| logistic_regression_pca95 | roc_auc | 0.594 | 0.057 | 0.730 | 0.136 |
| logistic_regression_pca95 | average_precision | 0.115 | 0.027 | 0.194 | 0.079 |
| logistic_regression_pca95 | mcc | 0.049 | 0.020 | 0.224 | 0.175 |

Delta = held-out minus CV mean. On the later period the Random Forest lost
0.133 AP (0.224 to
0.091) and 0.154 ROC-AUC
(0.763 to 0.609), while all four frozen
Logistic Regression pipelines scored slightly above their CV means. With 17
held-out failures these gaps sit inside sampling noise, but the direction is
informative: the random-CV model ordering (Random Forest first) is not
reproduced chronologically.

## 4. Random Forest risk ranking at fixed inspection budgets

| Budget % | Inspected | Failures found | Failure coverage | Failure rate inspected | Expected if random | Lift |
|---|---|---|---|---|---|---|
| 5 | 16 | 1 | 0.059 | 0.062 | 0.869 | 1.151 |
| 10 | 31 | 2 | 0.118 | 0.065 | 1.684 | 1.188 |
| 20 | 63 | 6 | 0.353 | 0.095 | 3.422 | 1.754 |
| 30 | 94 | 7 | 0.412 | 0.074 | 5.105 | 1.371 |

Ranking is independent of the 0.5 threshold: records are ordered by descending
failure score. Lift is modest and non-monotonic: 1.15x at 5%,
1.19x at 10%, 1.75x at 20% and
1.37x at 30%. At the 5% budget only
1 of 17 failures falls inside the
16 highest-ranked records
(0.87 expected under random
inspection); the 20% budget captures 35% of the
failures. Given the weak ranking signal, these budgets are diagnostics rather than
an operational inspection policy.

## 5. Feature reduction comparison (held-out, frozen pipelines)

| Variant | Inputs | Accuracy | Balanced acc. | Fail precision | Fail recall | Fail F1 | ROC-AUC | AP | MCC |
|---|---|---|---|---|---|---|---|---|---|
| select20 | 20 | 0.949 | 0.529 | 1.000 | 0.059 | 0.111 | 0.779 | 0.332 | 0.236 |
| full | 444 | 0.946 | 0.555 | 0.500 | 0.118 | 0.190 | 0.766 | 0.212 | 0.224 |
| select40 | 40 | 0.949 | 0.529 | 1.000 | 0.059 | 0.111 | 0.640 | 0.204 | 0.236 |
| pca95 | 159 | 0.946 | 0.555 | 0.500 | 0.118 | 0.190 | 0.730 | 0.194 | 0.224 |

ANOVA-20 gives the best held-out ranking (AP
0.332, ROC-AUC
0.779) with 20 of 444 inputs,
followed by the full set
(0.212), ANOVA-40
(0.204) and PCA-95
(0.194). At threshold 0.5
the ANOVA variants flag a single record (precision 1.0, recall
0.059), while the full
and PCA pipelines flag two (recall
0.118). One-record
differences are not decision-grade evidence, and no variant produces a usable
operating point at the default threshold.

## 6. Feature and missing-value analysis

- Random Forest input features: 444;
  24 columns were dropped by the
  training-fold missingness filter and 122
  constant columns were removed.
- Top-20 features by mean decrease in impurity capture
  14.4% of the total
  importance. Highest-ranked identifiers:
  S064, S059, S153, S065, S426, S040, S562, S539, S441, S477.
- ANOVA-20 and ANOVA-40 share 20 identifiers;
  the Random Forest top-20 overlaps ANOVA-20 in
  2 features, so impurity-based and
  ANOVA-based rankings agree only weakly.
- PCA-95 uses 159 components explaining
  95.01% of the variance of
  the 444 post-filter features.
- Missing values: after the training-fold column filter the test partition has
  3828 missing cells
  (2.16% of
  177158),
  compared with 1.55%
  in training. All are filled with training-fold medians stored in the persisted
  pipeline; rows with at least one imputed cell:
  308 of
  313.
- All identifiers are anonymous (`S000`-`S589`). No physical sensor meaning,
  unit, or process interpretation is claimed.

## 7. Uncertainty and interpretation

- Only **17 failures** exist in the held-out partition. Failure recall is
  0.000 with a Wilson 95% interval of
  [0.000, 0.184]; a single record moves recall by
  0.059.
- Bootstrap 95% intervals (2000 resamples, seed 42) for the Random Forest:
  AP [0.045,
  0.223],
  ROC-AUC [0.477,
  0.747],
  balanced accuracy [0.500,
  0.500].
  The AP interval starts below the 0.054 held-out prevalence and the
  ROC-AUC interval includes 0.5, so chance-level ranking cannot be excluded.
  Intervals this wide do not support strong claims about deployment accuracy.
- Random stratified CV inside the training partition answers "how well does the
  model generalise to randomly held-out records from the same period". The
  chronological test evaluates a later period, so drift, process changes, and
  seasonality are inside the estimate. The two numbers are not interchangeable;
  the held-out value is the honest one for future records.
- Because scores are uncalibrated, any operational threshold must be chosen and
  validated on data that is not used for this report.

## 8. Reproducible installation (TLS)

The previous `--trusted-host` advice has been removed; certificate verification
is never disabled.

- Preferred: `uv pip install --python .venv\Scripts\python.exe --system-certs -r requirements.txt`
  (uv resolves certificates through the operating-system store).
- pip: `python -m pip install --use-feature=truststore -r requirements.txt`
  (uses the OS store through `truststore`).
- Verified in this environment: `pip download --use-feature=truststore six==1.16.0`
  succeeded over HTTPS, and `uv pip install --system-certs --dry-run -r requirements.txt`
  reported `Checked 8 packages / Would make no changes`.
- Remaining blocker: this network still terminates TLS with a private CA. Secure
  installation works only because that CA is installed in the OS store; a host
  without it must obtain the corporate CA certificate rather than disabling
  verification.

## 9. Artifacts

- `artifacts/evaluation/`: held-out metrics, CV comparison, risk budgets, capture
  curve, bootstrap intervals, variant comparison, predictions, feature analysis.
- `artifacts/metadata/stage2a_freeze.json`, `stage2a_summary.json`.
- `artifacts/figures/stage2a_*.png`: PR/ROC, confusion matrices, risk budget,
  CV vs held-out, Random Forest importance.
- Stage 1 files (dataset, split, models, 37 tests) are unchanged.

## 10. Limitations

- 313 held-out records and 17 failures limit statistical power.
- No calibration, no threshold optimisation, and no new algorithms in this stage.
- Anonymous features prevent any process-level or causal interpretation.
- This stage is an offline estimate; no production claim is made.
