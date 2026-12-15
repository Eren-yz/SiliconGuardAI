# SiliconGuard AI

Lightweight, CPU-only yield-excursion (pass/fail) prediction on the UCI **SECOM**
semiconductor dataset, built as a data-mining course project and portfolio piece.

**Stage 1 status: complete.** It covers provenance, audit, a frozen chronological
split, leakage-safe preprocessing, and model selection by cross-validation.

**Stage 2A status: complete.** The frozen pipelines were evaluated once on the
313-record chronological held-out partition (17 failures) with the default 0.5
threshold. No model was retrained, no threshold was tuned, and the split is
unchanged. Full report: [`reports/stage2a_report.md`](reports/stage2a_report.md).

**Stage 2B status: complete.** A lightweight Streamlit dashboard (dark navy theme,
cyan accents) reads the frozen artifacts and exposes four pages: Overview, Defect
Scanner, Feature Intelligence, and Model Analysis. The scanner validates 590-feature
CSV uploads (`S000`–`S589`), scores them with any of the five SHA-256-verified
pipelines (Random Forest preselected), and exports ranked inspection results with
inspection budgets. No model was retrained and no threshold was tuned. Full report:
[`reports/stage2b_report.md`](reports/stage2b_report.md).

## Dataset and provenance

| Item | Value |
| --- | --- |
| Dataset | SECOM (UCI Machine Learning Repository, id 179) |
| Page / download | <https://archive.ics.uci.edu/dataset/179/secom> |
| DOI | [10.24432/C54305](https://doi.org/10.24432/C54305) |
| License | CC BY 4.0 |
| Citation | McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI ML Repository. |
| Documented shape | 1567 instances x 591 features |
| **Verified shape** | **1567 rows x 590 features** |
| Labels | `-1` = pass (1463), `+1` = fail (104) |

The published documentation states 591 features; the downloaded matrix contains
**590**. The verified count is recorded in `artifacts/metadata/provenance.json`
and asserted in the test suite.

Raw files (`secom.data`, `secom_labels.data`, `secom.names`) are preserved
unmodified under `data/raw/` and their SHA-256 digests are recorded. Features use
neutral identifiers `S000` ... `S589`: the dataset publishes no sensor names,
units, or process descriptions, so none are invented or inferred.

## Repository layout

```
data/raw/                  immutable source files + provenance metadata
data/processed/split.csv   frozen train/test assignment
scripts/run_stage1.py      end-to-end Stage 1 pipeline
scripts/run_stage2a.py     frozen held-out evaluation and feature analysis
scripts/prepare_stage2b.py regenerates the scanner template and example input
app.py                     Streamlit dashboard entry point (Stage 2B)
reports/                   Stage 2A and Stage 2B English reports
src/silicon_guard/         config, dataset, audit, splitting, preprocessing,
                           modeling, evaluation, figures, dashboard logic, views
artifacts/
  cv/                      model and variant comparison tables (+ per-fold scores)
  evaluation/              held-out metrics, risk budgets, bootstrap, predictions
  figures/                 missingness, class balance, comparisons, Stage 2A plots
  metadata/                provenance, audit, split, freeze, checksums
  models/                  selected pipeline and the four LR preprocessing variants
  screenshots/             Stage 2B real-browser dashboard screenshots
  templates/               590-feature CSV template and 5-row unlabeled example
tests/                     dataset, split, preprocessing, modeling, Stage 2A/2B tests
```

## Environment

Python 3.12, pinned in `requirements.txt` (pandas 3.1.2, numpy 2.5.5,
scikit-learn 1.10.0, matplotlib 3.11.2, seaborn 0.13.2, streamlit 1.68.0,
pytest 9.2.0).

```powershell
py -3.12 -m venv .venv
# Preferred: uv resolves certificates through the operating-system store.
uv pip install --python .venv\Scripts\python.exe --system-certs -r requirements.txt
# pip alternative (Truststore, OS certificate store, verification stays enabled):
.\.venv\Scripts\python.exe -m pip install --use-feature=truststore -r requirements.txt
```

Never disable TLS verification and never use `--trusted-host`. On a network with a
private TLS-terminating proxy, install the corporate CA in the operating-system
store; both commands above then work unchanged. Verified here:
`pip download --use-feature=truststore six==1.16.0` succeeded over HTTPS and
`uv pip install --system-certs --dry-run -r requirements.txt` reported
`Checked 8 packages / Would make no changes`.

## Audit findings

- Missing values: 41,951 of 924,530 cells (4.54%); 538 features contain at least
  one missing value; 28 features exceed 50% missing (maximum 91.19%); 100% of rows
  have at least one missing value.
- Degenerate features: 116 constant features, 122 with at most two distinct
  values, 7 groups of mutually duplicated columns (group sizes 2-15).
- Rows: no exact duplicate rows and no identical feature vectors with conflicting
  labels.
- Time: 1567 rows from 2008-07-19 11:55 to 2008-10-17 06:07 (89.8 days), 1534
  unique timestamps, 33 rows share a timestamp with another row (32 groups, max 3
  rows per timestamp), median gap 37 minutes. File order is already chronological.
- Class imbalance: 6.64% failures, pass:fail ratio 14.1:1.
- Distributions: 269 features have |skew| > 2, 186 have |skew| > 5, 36 contain
  negative values, ranges differ by orders of magnitude (motivating scaling).

Full details, including the highest-variability feature identifiers, are in
`artifacts/metadata/audit.json`.

## Chronological split

Rows are sorted by timestamp; identical timestamps always remain in the same
partition. The training share is filled group by group until 80% of rows is
reached, then the boundary is moved to the next timestamp group.

| Partition | Rows | Pass (-1) | Fail (+1) | Fail % | Timestamp groups | Time range |
| --- | --- | --- | --- | --- | --- | --- |
| Train | 1254 | 1167 | 87 | 6.94% | 1231 | 2008-07-19 11:55 - 2008-10-02 20:54 |
| Test | 313 | 296 | 17 | 5.43% | 303 | 2008-10-02 21:32 - 2008-10-17 06:07 |

Actual test fraction: 0.1997. No timestamp appears in both partitions, the latest
training timestamp precedes the earliest test timestamp, and **0** test rows
duplicate a training feature vector. The split is frozen in
`data/processed/split.csv`; timestamps and labels are excluded from model inputs.

## Preprocessing (leakage-safe)

Each pipeline is fitted only on the data passed to `fit`, i.e. one training fold:

1. drop features with more than 50% missing values in the fitting data;
2. median imputation (`SimpleImputer`);
3. constant-feature removal (`VarianceThreshold(0)`);
4. `StandardScaler` for distance/linear models (trees skip it);
5. either `SelectKBest(f_classif, k=20|40)`, or `PCA(n_components=0.95)`, or no
   reduction.

On the training partition: 590 -> 566 features (24 columns exceed 50% missing in
the training fold) -> 444 after removing 122 constant columns. PCA retains
**159 components** for 95.01% explained variance.

## Cross-validation protocol

Identical `StratifiedKFold(5, shuffle=True, random_state=42)` folds are generated
once on the training partition and reused by every hyperparameter search and every
evaluation. **This random CV is not a temporal validation estimate**; it measures
in-partition generalisation only. Small grids cover class weighting where the
estimator supports it (Logistic Regression, Decision Tree, Random Forest; KNN has
no class weighting). Selection uses **Average Precision** as the primary metric.

### Model comparison (full-feature preprocessing, 5-fold CV)

| Model | Best params | Accuracy | Balanced acc. | Fail prec. | Fail rec. | Fail F1 | ROC-AUC | AP | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | `max_depth=None, class_weight=None` | 0.931 | 0.500 | 0.000 | 0.000 | 0.000 | 0.763 | **0.224** | 0.000 |
| KNN | `n_neighbors=15, weights=distance` | 0.931 | 0.500 | 0.000 | 0.000 | 0.000 | 0.684 | 0.197 | 0.000 |
| Decision Tree | `max_depth=3, class_weight=None` | 0.917 | 0.503 | 0.083 | 0.022 | 0.032 | 0.653 | 0.138 | 0.013 |
| Logistic Regression | `alpha=10.0, class_weight=None` | 0.906 | 0.540 | 0.196 | 0.115 | 0.142 | 0.621 | 0.134 | 0.101 |
| Dummy (prior) | - | 0.931 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.069 | 0.000 |

AP for the dummy baseline equals the training failure rate (0.069), which is the
reference line for ranking quality. Selected model: **Random Forest** (mean AP
0.224, ROC-AUC 0.763). Its default 0.5 decision threshold predicts no failures,
so balanced accuracy stays at chance; the ranking signal is real but weak, and the
operating threshold is a Stage 2 decision that must be made on the test partition.

### Dimensionality reduction comparison (one fixed Logistic Regression config)

| Variant | Model inputs | Accuracy | Balanced acc. | Fail prec. | Fail rec. | Fail F1 | ROC-AUC | AP | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANOVA top 20 | 20 | 0.923 | 0.496 | 0.000 | 0.000 | 0.000 | 0.682 | **0.156** | -0.021 |
| ANOVA top 40 | 40 | 0.921 | 0.495 | 0.000 | 0.000 | 0.000 | 0.669 | 0.142 | -0.024 |
| Full features | 444 | 0.906 | 0.540 | 0.196 | 0.115 | 0.142 | 0.621 | 0.134 | 0.101 |
| PCA 95% variance | 159 | 0.909 | 0.515 | 0.147 | 0.058 | 0.081 | 0.594 | 0.115 | 0.049 |

Same folds, same estimator settings; only the reduction step changes. Feature
selection improves ranking (AP) while reducing the model input from 444 to 20;
the full-feature model keeps the best thresholded precision and MCC.

## Artifacts

| Path | Content |
| --- | --- |
| `artifacts/models/best_model.joblib` | selected fitted pipeline (Random Forest, 444 inputs) |
| `artifacts/models/lr_{full,select20,select40,pca95}.joblib` | fitted LR pipelines per variant |
| `artifacts/metadata/feature_schema.json` | feature identifiers per stage and selected feature ids |
| `artifacts/metadata/{provenance,audit,split_metadata,best_model,stage1_summary}.json` | audit trail |
| `artifacts/metadata/checksums.json` | SHA-256 of every artifact |
| `artifacts/cv/*.csv` | model/variant comparison and per-fold scores |
| `artifacts/figures/*.png` | missingness, class balance, comparison, distributions |
| `artifacts/evaluation/` | held-out metrics, CV comparison, risk budgets, bootstrap intervals, predictions, feature analysis |
| `artifacts/templates/scanner_template.csv` | header-only 590-feature scanner template (`S000`–`S589`) |
| `artifacts/templates/scanner_example.csv` | 5-row unlabeled example input with natural missing values |
| `artifacts/screenshots/*.png` | Stage 2B real-browser screenshots |
| `reports/stage2a_report.md` | Stage 2A English report |
| `reports/stage2b_report.md` | Stage 2B dashboard report |

## Reproduce and verify

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts\run_stage1.py   # ~2 minutes, CPU only
.\.venv\Scripts\python.exe scripts\run_stage2a.py  # ~1.6 minutes (bootstrap)
.\.venv\Scripts\python.exe -m pytest               # 77 tests
```

## Stage 2B: dashboard

Run the dashboard from the project root:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Pages (sidebar): **Overview** (`/overview`), **Defect Scanner**
(`/defect-scanner`), **Feature Intelligence** (`/feature-intelligence`), and
**Model Analysis** (`/model-analysis`). The scanner accepts CSVs with exactly the
590 columns `S000`–`S589` (downloaded template:
`artifacts/templates/scanner_template.csv`; example:
`artifacts/templates/scanner_example.csv`). It scores with any of the five frozen
pipelines, preselects Random Forest, verifies model SHA-256 checksums against the
Stage 2A freeze metadata on load, and exports ranked uncalibrated scores and
inspection-budget flags. Metrics shown in the dashboard are read from the saved
Stage 1/2A artifacts.

Two consecutive runs produced identical metric values; only the `fit_seconds`
timing column changes.

## Stage 2A: held-out results (313 records, 17 failures)

Threshold fixed at 0.5 before evaluation; failure scores are uncalibrated rankings,
not verified probabilities.

| Model | Inputs | Accuracy | Balanced acc. | Fail prec. | Fail rec. | ROC-AUC | AP | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 444 | 0.946 | 0.500 | 0.000 | 0.000 | 0.609 | 0.091 | 0.000 |
| Logistic Regression full | 444 | 0.946 | 0.555 | 0.500 | 0.118 | 0.766 | 0.212 | 0.224 |
| Logistic Regression ANOVA-20 | 20 | 0.949 | 0.529 | 1.000 | 0.059 | 0.779 | 0.332 | 0.236 |
| Logistic Regression ANOVA-40 | 40 | 0.949 | 0.529 | 1.000 | 0.059 | 0.640 | 0.204 | 0.236 |
| Logistic Regression PCA-95 | 159 | 0.946 | 0.555 | 0.500 | 0.118 | 0.730 | 0.194 | 0.224 |
| Majority baseline | 0 | 0.946 | 0.500 | 0.000 | 0.000 | 0.500 | 0.054 | 0.000 |

Random Forest inspection budgets: 16 records capture 1 of 17 failures (lift 1.15x),
31 capture 2 (1.19x), 63 capture 6 (1.75x) and 94 capture 7 (1.37x). Its held-out AP
(0.091) is far below the CV estimate (0.224) and the bootstrap interval
[0.045, 0.223] includes the 0.054 prevalence, so chance-level ranking cannot be
excluded. Stage 1 CV and the chronological held-out estimate answer different
questions; with 17 failures the honest reading is "weak, uncertain signal".

## Limitations and non-claims

- Single dataset with 104 failures; CV estimates carry wide uncertainty.
- Random CV inside the training partition is not a temporal validation result.
- Anonymous features: no physical sensor meaning, units, or causal claims.
- No neural networks, SMOTE, synthetic data, or external datasets.
- The held-out partition was evaluated once in Stage 2A; it must not be reused for
  model or threshold tuning.

## Data attribution

SECOM, McCann & Johnston (2008), UCI Machine Learning Repository, DOI
10.24432/C54305, licensed CC BY 4.0. Raw files are redistributed here unmodified
under the same license.
