# SiliconGuard AI

Lightweight, CPU-only semiconductor yield-excursion (pass/fail) data mining on the
UCI **SECOM** dataset. The project is a university data-mining course deliverable
and portfolio piece: an auditable, leakage-safe Stage 1 study, a single frozen
chronological Stage 2A evaluation, and a lightweight Stage 2B Streamlit dashboard.
The v1.0.0 release is prepared locally; nothing has been published to GitHub.

**Status: v1.0.0 release candidate complete.** Stages 1, 2A, 2B, and final QA
(Stage 3) are complete. No model was retrained and no threshold was tuned after
the Stage 2A freeze.

## Purpose and non-claims

- Estimate failure ranking on anonymous process measurements (1567 rows, 590
  features, 104 failures) with a fixed, reproducible pipeline.
- Keep every modelling and evaluation decision inspectable and reproducible.
- Show that the strongest evidence is still weak and uncertain: this is an
  exploratory research prototype, **not a production defect detector**.
- Do not retrain, tune thresholds, add algorithms, add datasets, or invent sensor
  semantics. No production deployment reliability is claimed.

## Architecture

```
data/raw/                 unmodified SECOM files + provenance.json
data/processed/split.csv  frozen chronological train/test assignment
        |
        v
Stage 1 (scripts/run_stage1.py)
  audit -> chronological split -> leakage-safe preprocessing ->
  5-fold training-partition CV -> select Random Forest (444 inputs)
        |
        v
Stage 2A (scripts/run_stage2a.py)
  load frozen Stage 1 pipelines -> score held-out partition once at 0.5 ->
  metrics, risk budgets, bootstrap intervals, feature analysis
        |
        v
Stage 2B / v1.0.0 dashboard (app.py, Streamlit)
  read saved metadata/CSVs/figures -> validate 590-feature uploads ->
  SHA-256 verify frozen models -> score/rank/export without retraining
```

- `src/silicon_guard/config.py` - paths and frozen constants.
- `data/` - immutable raw files and the frozen split.
- `src/silicon_guard/{dataset,audit,splitting,preprocessing,modeling,evaluation}.py`
  - Stage 1/2A logic.
- `src/silicon_guard/{dashboard,dashboard_ui}.py` and `views/` - Streamlit-free
  dashboard core, shared theme, and four pages.
- `artifacts/` - persisted models, metadata, CV and evaluation outputs, figures,
  scanner templates, and browser screenshots.
- `scripts/` - reproducible Stage 1, Stage 2A, template preparation, and release
  verification entry points.
- `tests/` - 96 tests covering data, split, preprocessing, modelling, audit,
  Stage 2A/2B, artifact integrity, and dashboard interaction/rendering.

## Installation

Python 3.12 is required. Direct runtime dependencies are declared in
`pyproject.toml` and pinned in `requirements.txt` (pandas 3.1.2, numpy 2.5.5,
scikit-learn 1.10.0, matplotlib 3.11.2, seaborn 0.13.2, joblib 1.6.0,
streamlit 1.68.0, plus pinned transitive scipy 1.18.1). Pytest 9.2.0 is a
development-only dependency in `requirements-dev.txt`, which includes
`-r requirements.txt`. Install runtime dependencies only for the dashboard, or
`requirements-dev.txt` for tests:

```powershell
py -3.12 -m venv .venv
# Runtime only, preferred (uv resolves certificates via the OS trust store):
uv pip install --python .venv\Scripts\python.exe --system-certs -r requirements.txt
# Runtime only, pip alternative:
.\.venv\Scripts\python.exe -m pip install --use-feature=truststore -r requirements.txt
# Development/tests:
.\.venv\Scripts\python.exe -m pip install --use-feature=truststore -r requirements-dev.txt
```

Never disable TLS certificate verification and never use `--trusted-host`. On a
network with a private TLS-terminating proxy, install the organization's CA in the
operating-system trust store; the commands above then work unchanged.

## Execution

Run the dashboard from the project root (CPU only):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The sidebar opens four pages:

| Route | Page | Purpose |
| --- | --- | --- |
| `/overview` | **Overview** | Scope, provenance, dataset/split facts, saved headline metrics |
| `/defect-scanner` | **Defect Scanner** | Validate and score unlabeled 590-feature CSV batches |
| `/feature-intelligence` | **Feature Intelligence** | Missingness, filtering, ANOVA, PCA, and RF importance findings |
| `/model-analysis` | **Model Analysis** | Cross-validation vs held-out metrics, risk budgets, uncertainty caveats |

Scanner inputs and downloads:

- Header-only template (exactly columns `S000`-`S589`):
  `artifacts/templates/scanner_template.csv`.
- Five-row **illustrative** example with natural missing values from the first
  five training-period rows: `artifacts/templates/scanner_example.csv`. It is a
  demo of upload/scoring mechanics only, **not a performance evaluation**, and
  is not held-out or independent test data.
- Accepted uploads: exact 590-feature schema, numeric values converted to
  canonical floats before scoring, and legitimate missing cells. Rejected
  uploads (never scored): duplicate CSV headers (detected before pandas can
  rename them), missing/unexpected columns, boolean feature values
  (`TRUE`/`FALSE`, `yes`/`no`, `T`/`F`), non-numeric values, infinity, empty or
  header-only files, and entirely missing rows.
- The scanner reports missingness by cell, row, and column, warns when more than 50%
  of a row or column is missing, preselects Random Forest, allows switching among
  all five frozen pipelines, verifies model SHA-256 checksums (including mandatory
  freeze and checksum-registry entries) before loading, sanitizes exported CSV
  text against spreadsheet formula injection, and exports ranked uncalibrated
  scores, default-threshold labels, and inspection budget flags. It never claims
  discovery, failure-coverage, or lift rates for unlabeled uploads because their
  labels are unknown.

## Application screenshots

| Overview | Defect Scanner |
| --- | --- |
| ![Overview](artifacts/screenshots/stage2b_overview.png) | ![Defect Scanner](artifacts/screenshots/stage2b_scanner.png) |

| Scanner results and budgets | Feature Intelligence |
| --- | --- |
| ![Scanner results](artifacts/screenshots/stage2b_scanner_results.png) | ![Feature Intelligence](artifacts/screenshots/stage2b_features.png) |

| Model Analysis | Smaller viewport (500 x 844) |
| --- | --- |
| ![Model Analysis](artifacts/screenshots/stage2b_analysis.png) | ![Smaller viewport](artifacts/screenshots/stage3_small_viewport.png) |

The dashboard uses a dark navy theme with cyan accents from `.streamlit/config.toml`
and `dashboard_ui.py`. At narrow widths the sidebar collapses automatically.

## Dataset and provenance

| Item | Value |
| --- | --- |
| Dataset | SECOM (UCI Machine Learning Repository, id 179) |
| Page / download | <https://archive.ics.uci.edu/dataset/179/secom> |
| DOI | [10.24432/C54305](https://doi.org/10.24432/C54305) |
| License | CC BY 4.0 |
| Citation | McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI ML Repository. |
| Documented shape | 1567 instances x 591 features |
| **Actual verified shape** | **1567 rows x 590 features** |
| Labels | `-1` = pass (1463), `+1` = fail (104) |

The actual downloaded matrix contains **590 features**, not the 591 stated in the
published documentation. This verified count is recorded in
`artifacts/metadata/provenance.json` and asserted in the tests. Raw files
(`secom.data`, `secom_labels.data`, `secom.names`) are preserved unmodified under
`data/raw/` with SHA-256 digests. Features use neutral identifiers `S000`-`S589`:
the dataset publishes no sensor names, units, or process descriptions, so none are
invented or inferred.

See [`docs/attribution.md`](docs/attribution.md) for dataset attribution and
redistribution details.

## Audit findings

- Missing values: 41,951 of 924,530 cells (4.54%); 538 features contain at least one
  missing value; 28 features exceed 50% missing (maximum 91.19%); every row has at
  least one missing value.
- Degenerate features: 116 constant features, 122 with at most two distinct values,
  and 7 groups of mutually duplicated columns (exact verified group sizes: 3, 4,
  5, 10, 15, 33, and 41 columns).
- Rows: no exact duplicate rows and no identical feature vectors with conflicting
  labels.
- Time: 1567 rows span 2008-07-19 11:55 to 2008-10-17 06:07 (89.8 days), with 1534
  unique timestamps and 33 rows sharing a timestamp (32 groups, max 3 rows per
  timestamp). File order is already chronological.
- Class imbalance: 6.64% failures (pass:fail ratio 14.1:1).
- Distributions: 269 features have `|skew| > 2`, 186 have `|skew| > 5`, and 36
  contain negative values; feature ranges differ by orders of magnitude.

Full details are in `artifacts/metadata/audit.json`.

## Chronological split

Rows are sorted by timestamp and identical timestamps stay in one partition. The
training share is filled group by group until 80% of rows is reached, then the
boundary moves to the next timestamp group.

| Partition | Rows | Pass (-1) | Fail (+1) | Fail % | Timestamp groups | Time range |
| --- | --- | --- | --- | --- | --- | --- |
| Train | 1254 | 1167 | 87 | 6.94% | 1231 | 2008-07-19 11:55 - 2008-10-02 20:54 |
| Test | 313 | 296 | **17** | 5.43% | 303 | 2008-10-02 21:32 - 2008-10-17 06:07 |

No timestamp appears in both partitions and no test row duplicates a training
feature vector. Timestamps and labels are excluded from model inputs. The split is
frozen in `data/processed/split.csv`.

## Missing-value management and preprocessing

Each pipeline is fitted only on its fitting data (one training fold or the full
training partition), so no held-out information leaks into preprocessing:

1. Drop features with more than 50% missing values in the fitting data.
2. Impute remaining missing cells with training-fold medians (`SimpleImputer`).
3. Remove constant features (`VarianceThreshold(0)`).
4. Apply `StandardScaler` for linear/distance models (trees skip scaling).
5. Optionally apply `SelectKBest(f_classif, k=20|40)`, `PCA(n_components=0.95)`,
   or no reduction.

On the training partition this produces **590 -> 566 -> 444** features (24 columns
exceeded 50% missing in training; 122 constant columns were removed). The fitted
preprocessing steps and training medians are stored in the persisted joblib
pipelines, so legitimate missing values in uploaded CSVs (including values beyond
the training median) are handled without refitting. Upload-time missingness above
50% triggers a warning only; the frozen pipeline never drops columns based on
uploaded data.

## Cross-validation protocol and Stage 1 results

Identical `StratifiedKFold(5, shuffle=True, random_state=42)` folds are generated
once on the training partition and reused across searches and evaluations. This
random CV is **not** a temporal validation estimate; because the same folds drove
model and hyperparameter selection, its scores are model-selection estimates, not
unbiased generalisation estimates. Selection uses Average Precision (AP) as the
primary metric.

### Model comparison (full-feature preprocessing, 5-fold CV)

| Model | Best params | Accuracy | Balanced acc. | Fail prec. | Fail rec. | Fail F1 | ROC-AUC | AP | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | `max_depth=None, class_weight=None` | 0.931 | 0.500 | 0.000 | 0.000 | 0.000 | 0.763 | **0.224** | 0.000 |
| KNN | `n_neighbors=15, weights=distance` | 0.931 | 0.500 | 0.000 | 0.000 | 0.000 | 0.684 | 0.197 | 0.000 |
| Decision Tree | `max_depth=3, class_weight=None` | 0.917 | 0.503 | 0.083 | 0.022 | 0.032 | 0.653 | 0.138 | 0.013 |
| Logistic Regression | `alpha=10.0, class_weight=None` | 0.906 | 0.540 | 0.196 | 0.115 | 0.142 | 0.621 | 0.134 | 0.101 |
| Dummy (prior) | - | 0.931 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.069 | 0.000 |

The Dummy AP equals the 0.069 training failure rate. Random Forest was selected as
the primary model (mean CV AP 0.224, ROC-AUC 0.763); at its default 0.5 threshold it
predicts no training-fold failures.

### Feature selection and PCA findings

| Variant | Model inputs | Accuracy | Balanced acc. | Fail prec. | Fail rec. | Fail F1 | ROC-AUC | AP | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANOVA top 20 | 20 | 0.923 | 0.496 | 0.000 | 0.000 | 0.000 | 0.682 | **0.156** | -0.021 |
| ANOVA top 40 | 40 | 0.921 | 0.495 | 0.000 | 0.000 | 0.000 | 0.669 | 0.142 | -0.024 |
| Full features | 444 | 0.906 | 0.540 | 0.196 | 0.115 | 0.142 | 0.621 | 0.134 | 0.101 |
| PCA 95% variance | 159 | 0.909 | 0.515 | 0.147 | 0.058 | 0.081 | 0.594 | 0.115 | 0.049 |

The same folds and Logistic Regression settings are used; only the reduction step
changes. ANOVA-20 gave the best LR CV ranking (AP 0.156) while reducing inputs from
444 to 20. PCA-95 retained **159 components** explaining **95.01%** of training
variance. Components are anonymous linear combinations with no physical meaning.
In Stage 1, full-feature logistic regression retained the best thresholded precision
and MCC among LR variants. Hyperparameter search used an exhaustive small grid,
not stratified-uniform random search or Latin Hypercube sampling (LHS), so no
sampling-distribution sensitivity analysis was performed.

## Stage 2A: single chronological held-out evaluation

All five persisted pipelines were scored once on the 313-record held-out partition
(**17 failures**) at the fixed default 0.5 threshold. Scores are uncalibrated
rankings, not verified probabilities.

| Model | Inputs | Accuracy | Balanced acc. | Fail prec. | Fail rec. | ROC-AUC | AP | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest (primary) | 444 | 0.946 | 0.500 | 0.000 | **0.000** | 0.609 | **0.091** | 0.000 |
| Logistic Regression full | 444 | 0.946 | 0.555 | 0.500 | 0.118 | 0.766 | 0.212 | 0.224 |
| Logistic Regression ANOVA-20 | 20 | 0.949 | 0.529 | 1.000 | 0.059 | 0.779 | **0.332** | 0.236 |
| Logistic Regression ANOVA-40 | 40 | 0.949 | 0.529 | 1.000 | 0.059 | 0.640 | 0.204 | 0.236 |
| Logistic Regression PCA-95 | 159 | 0.946 | 0.555 | 0.500 | 0.118 | 0.730 | 0.194 | 0.224 |
| Majority baseline | 0 | 0.946 | 0.500 | 0.000 | 0.000 | 0.500 | 0.054 | 0.000 |

Key findings:

- The primary **Random Forest** achieved held-out AP **0.091** and **zero failure
  recall** at the default 0.5 threshold (0 of 17 failures flagged; no predicted
  failures). Its held-out AP is far below its CV estimate (0.224), and its
  bootstrap AP interval [0.045, 0.223] includes the 0.054 prevalence, so
  chance-level ranking cannot be excluded.
- Random Forest inspection budgets: 16 records capture 1 of 17 failures (lift
  1.15x), 31 capture 2 (1.19x), 63 capture 6 (1.75x), and 94 capture 7 (1.37x).
  Tie sensitivity: the 5% and 10% cutoffs have no boundary tie; at 20% the
  cutoff 0.116667 lies in a 6-record tie group, so captured failures range from
  5 (coverage 0.294, lift 1.46x) to the deterministic 6 (coverage 0.353, lift
  1.75x) depending on tie order; at 30% the boundary tie does not change the
  captured count of 7.
- **CV versus held-out deltas corrected:** held-out AP exceeded the CV mean for
  all four Logistic Regression variants, but **not** for ROC-AUC:
  `logistic_regression_select40` ROC-AUC fell from 0.669 to 0.640 (delta
  -0.029) while its AP rose from 0.142 to 0.204 (+0.062). The other three rose
  on both metrics: full AP +0.078 / ROC-AUC +0.145; select20 AP +0.176 /
  ROC-AUC +0.096; pca95 AP +0.079 / ROC-AUC +0.136. Single-partition deltas
  are not evidence that any variant generalises better.
- **Bootstrap intervals are post-hoc descriptive IID row resamples, not
  time-aware:** resampling individual held-out rows ignores timestamp grouping
  and chronological dependence. Brier score and ECE are not reported; scores
  are uncalibrated, so any calibration metric would be post-hoc descriptive
  only and would not justify an operational threshold.
- **Logistic Regression ANOVA-20** reached held-out AP **0.332** (precision 1.000,
  recall 0.059), but this is a **comparative finding, not a newly selected primary
  model**. The primary model was not replaced, no threshold was optimized, and the
  held-out partition was not reused for selection.
- **Stage 1 models that were not persisted** - Decision Tree, KNN, and the Stage 1
  Dummy(prior) baseline - could not be evaluated on the held-out partition without
  refitting and are explicitly declared in
  `artifacts/metadata/stage2a_freeze.json`. Only the five persisted pipelines and
  the recomputed majority baseline appear above.
- **Feature coefficients and collinearity:** there are no features named
  `p1`-`p4` in this repository and no saved raw-vs-standardized coefficient
  table. Logistic Regression receives standardized features inside each pipeline
  (coefficients would be standardized-scale associations, not raw-unit effects),
  and the 7 exact duplicate-column groups remain in the full feature set, creating
  collinearity. Individual coefficients are not interpreted as per-unit or causal
  effects. Random Forest importance is impurity-based (MDI); permutation and
  consumer-permutation sensitivity were not assessed.
- A training-only `modeling.forward_chaining_cv` diagnostic can score later
  training-period timestamp blocks using only earlier training blocks and the
  same frozen configurations. It uses no held-out rows or labels, was not used
  for selection, and is not evidence of better generalisation.

Full details: [`reports/stage2a_report.md`](reports/stage2a_report.md) and
[`reports/stage2b_report.md`](reports/stage2b_report.md).

## Reproducibility and verification

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts\run_stage1.py      # ~2 min, CPU only
.\.venv\Scripts\python.exe scripts\run_stage2a.py     # ~1.6 min (bootstrap)
.\.venv\Scripts\python.exe scripts\verify_release.py  # checksums, ZIP, models, example
.\.venv\Scripts\python.exe -m pytest                  # 96 tests
```

- `scripts/verify_release.py` verifies all 20 Stage 1 manifest entries, all 16
  Stage 2A manifest entries, 9 freeze pins (5 models, split, 3 raw files), the
  pinned SECOM ZIP digest, the 590-column template schema, loading all five
  checksum-verified pipelines (with mandatory freeze and checksum-registry
  entries), and scoring the five-row illustrative example input.
- Two consecutive Stage 1 pipeline runs produced identical metric values; only the
  `fit_seconds` timing column changes.
- Release QA previously verified a clean isolated Python 3.12 virtual environment
  with pinned dependencies, secure TLS certificate verification using the
  operating-system trust store, the test suite, dashboard startup, model loading,
  example CSV inference, CSV downloads, model switching, invalid-upload rejection,
  and a smaller viewport (500 x 844) using local headless Chrome. The GitHub
  Actions workflow in `.github/workflows/tests.yml` is provided for CI but has not
  been run remotely because the repository has not been pushed.
- Post-audit corrective revision (see `CHANGELOG.md`) fixed verified defects in
  preprocessing transforms, CSV validation/export, ZIP extraction, artifact
  checksum enforcement, duplicate-column audit metadata, and evaluation/report
  interpretation; the current suite has 96 tests.

## Artifacts

| Path | Content |
| --- | --- |
| `artifacts/models/best_model.joblib` | selected fitted pipeline (Random Forest, 444 inputs) |
| `artifacts/models/lr_{full,select20,select40,pca95}.joblib` | fitted LR pipelines per variant |
| `artifacts/metadata/feature_schema.json` | feature identifiers per stage and selected feature ids |
| `artifacts/metadata/{provenance,audit,split_metadata,best_model,stage1_summary}.json` | Stage 1 audit trail |
| `artifacts/metadata/checksums.json` | SHA-256 of every Stage 1 artifact |
| `artifacts/metadata/stage2a_freeze.json` | pre-evaluation freeze: threshold, models, split, raw pins |
| `artifacts/metadata/stage2a_checksums.json` | SHA-256 of Stage 2A artifacts and report |
| `artifacts/cv/*.csv` | model/variant comparison and per-fold scores |
| `artifacts/evaluation/` | held-out metrics, CV comparison, risk budgets, bootstrap intervals, predictions, feature analysis |
| `artifacts/templates/scanner_template.csv` | header-only 590-feature scanner template |
| `artifacts/templates/scanner_example.csv` | 5-row illustrative training-period example (demo only, not evaluation) |
| `artifacts/screenshots/*.png` | real-browser dashboard screenshots and small-viewport check |
| `reports/stage2a_report.md`, `reports/stage2b_report.md` | English stage reports |

## Limitations and honest interpretation

- Single dataset with 104 total failures and **only 17 failures** in the held-out
  partition; uncertainty intervals are wide and failure recall is fragile (a
  single failure moves recall by 0.059).
- Random CV inside the training partition is not a temporal validation result. The
  primary Random Forest degraded substantially on the chronological partition
  (AP 0.091, **zero failure recall** at 0.5). A training-only forward-chaining
  diagnostic is available, but it is diagnostic only and was not used for
  selection.
- LR ANOVA-20's held-out AP 0.332 is a comparative observation on one small
  partition, not evidence that it should replace the primary model or be deployed.
  Held-out AP exceeded CV mean for all four LR variants, but `select40` ROC-AUC
  fell (0.669 to 0.640).
- Bootstrap intervals are post-hoc descriptive IID row-level summaries and are
  **not time-aware**; Brier/ECE and calibration curves are not reported. Scores
  remain uncalibrated, and inspection-budget cutoffs can have ties (at 20% the
  deterministic 6 captured failures can be 5 under another tie break).
- Hyperparameter search used a small exhaustive grid, not stratified-uniform
  sampling or Latin Hypercube sampling (LHS); no sampling sensitivity analysis
  was performed. Importance is impurity-based (MDI), and permutation /
  consumer-permutation sensitivity was not assessed; correlated or duplicated
  columns can split or mask importance.
- Features are anonymous `S000`-`S589`; there are no physical sensor meanings,
  units, or causal interpretations. No `p1`-`p4` features exist, no raw-vs-
  standardized coefficient analysis is reported, and standardized LR coefficients
  are unstable under exact duplicate-column collinearity (7 groups of sizes 3-41)
  and are not causal effects.
- No dataset resampling or synthetic-sampling sensitivity (e.g. stratified
  uniform / LHS design) was performed; no new datasets or data collection were
  added.
- No neural networks, SMOTE, synthetic data, or external datasets were added.
- The held-out partition was evaluated once in Stage 2A and must not be reused for
  model or threshold tuning.
- **No production deployment reliability is established.** The dashboard is an
  exploratory research prototype and must not be used for real manufacturing
  decisions.

## Licensing

- **Dataset:** SECOM is distributed under **CC BY 4.0**. Attribution and citation
  details are in [`docs/attribution.md`](docs/attribution.md).
- **Original source code:** no license has been granted yet. **MIT is recommended**
  for the original source code pending approval from the repository owner. No
  author name or copyright holder is invented; see
  [`docs/licensing.md`](docs/licensing.md).

## Release documents

- [`CHANGELOG.md`](CHANGELOG.md)
- [`docs/release_notes_v1.0.0.md`](docs/release_notes_v1.0.0.md)
- [`docs/attribution.md`](docs/attribution.md)
- [`docs/licensing.md`](docs/licensing.md)
- [`reports/stage2a_report.md`](reports/stage2a_report.md)
- [`reports/stage2b_report.md`](reports/stage2b_report.md)
