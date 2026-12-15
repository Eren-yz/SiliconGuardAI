# SiliconGuard AI — Stage 2B dashboard report

## Summary

Stage 2B adds a lightweight, English-only Streamlit dashboard over the frozen Stage 1
pipelines and the single Stage 2A chronological held-out evaluation. The dashboard
reads saved artifacts (metadata, CV tables, evaluation CSVs, feature figures) instead
of hardcoding metrics, and performs no retraining, threshold tuning, algorithm
selection, or new data collection. It is an exploratory research prototype, not a
production defect detector.

- Entry point: `app.py` (`streamlit run app.py`)
- Theme: dark navy background (`#071426`) with cyan accents (`#22d3ee`) in
  `.streamlit/config.toml` and `src/silicon_guard/dashboard_ui.py`
- Core logic (Streamlit-free): `src/silicon_guard/dashboard.py`
- Views: `src/silicon_guard/views/{overview,scanner,features,analysis}.py`
- Pinned dependency: `streamlit==1.68.0` in `requirements.txt`
- Routes: `/overview`, `/defect-scanner`, `/feature-intelligence`, `/model-analysis`

## Pages

### Overview

Presents the project scope, dataset provenance, the frozen chronological split
(1,254 training-period rows and 313 held-out rows with 17 failures), and the saved
Stage 1/2A metrics. The page states plainly that this is exploratory manufacturing
data mining, that failure scores are uncalibrated rankings, and why the primary
Random Forest's chronological held-out average precision (0.091) is far below its
Stage 1 cross-validation estimate (0.224).

### Defect Scanner

The scanner validates uploaded CSVs against the exact 590-feature schema
`S000`–`S589`. It accepts legitimate missing cells (handled by the fitted
preprocessing pipelines), reports missingness by cell, row, and column, and warns
when columns or rows exceed 50% missing. It rejects missing or unexpected columns,
non-numeric values, infinity, empty or header-only files, and entirely missing rows;
rejected files are never scored.

All five frozen pipelines are selectable, with the primary Random Forest
preselected. The selected artifact is verified by SHA-256 against
`artifacts/metadata/stage2a_freeze.json` (cross-checked with
`feature_schema.json` and `checksums.json`) on every load before the cached model is
reused.

Results show uncalibrated failure scores, labels at the frozen default 0.5 threshold,
deterministic risk ranks (ties broken by upload row order), inspection-budget
columns at 5%, 10%, 20%, and 30%, and CSV export. The page never claims a discovery
rate for unlabeled uploads because labels are unknown. A header-only 590-column
template and a five-row unlabeled example with natural missing values are provided
under `artifacts/templates/` and can be downloaded from the page.

### Feature Intelligence

Displays the saved Stage 1/2A feature analysis: filtering counts
(590 → 566 → 444), ANOVA-20 and ANOVA-40 selections, the PCA-95 reduction
(444 inputs → 159 components retaining 95.01% of training variance), and saved
top-20 Random Forest importances. It emphasizes that features use anonymous
identifiers and have no assigned physical meaning, units, or causal interpretation.

### Model Analysis

Shows saved Stage 1 cross-validation and Stage 2A chronological held-out metrics side
by side, including the comparison table and risk-budget results. It explains why the
primary Random Forest degraded on the chronological held-out partition (313 records,
only 17 held-out failures), notes bootstrap uncertainty, and frames LR ANOVA-20
(held-out AP 0.332) as a comparative finding rather than a new primary model. No
threshold optimization or model replacement is offered.

## Trust, security, and TLS

- Model and schema checksums are verified against the frozen metadata before use;
  tampering tests cover modified pipelines and metadata.
- No retraining, threshold search, new algorithms, or additional datasets are part of
  the dashboard.
- Dependency installation keeps TLS verification enabled. In this environment the
  corporate TLS interception requires the organization's CA in the OS trust store;
  `--trusted-host` was not used and certificate verification was never disabled.
  Package installation used `uv pip install --system-certs`.

## Verification

- Automated tests: `tests/test_stage2b.py` adds 25 focused tests covering templates,
  validation and rejection paths, checksum verification and caching, model metadata,
  deterministic inference and ranking, inspection budgets, CSV export, theme and
  dependency pinning, all four pages via Streamlit AppTest, scanner upload and
  model-switch behavior, excessive-missingness warnings, and report/screenshot
  existence. The full suite (52 existing Stage 1/2A tests + 25 new tests) passes:
  **77 passed**.
- Browser verification: all four pages were loaded and inspected in the in-app
  Chromium browser against the local Streamlit server (`http://localhost:8501`).
  Verified the example upload scores five rows with 160 missing cells (5.42%), shows
  the uncalibrated-score and no-discovery-rate framing, the >50% missing-column
  warning, the ranked table and inspection-budget columns, and the downstream
  `silicon_guard_scanner_random_forest.csv` download (507 bytes, five ranked rows).
  Switching to Logistic Regression - ANOVA-20 selected `lr_select20.joblib` with a
  verified SHA-256 and rescored the upload. Uploading an invalid two-column CSV was
  rejected with missing-column details and no results or export button. Template and
  example download buttons were present on the page.
- Screenshots (real browser, dark navy theme):
  - `artifacts/screenshots/stage2b_overview.png`
  - `artifacts/screenshots/stage2b_scanner.png`
  - `artifacts/screenshots/stage2b_scanner_results.png`
  - `artifacts/screenshots/stage2b_features.png`
  - `artifacts/screenshots/stage2b_analysis.png`

## Blockers and limitations

No code or verification blockers remain for Stage 2B. The only environmental caveat
is the corporate TLS interception described above: package installation requires the
organization's CA in the operating-system store, and verification must remain
enabled.

Product limitations are unchanged from Stage 2A: a single small dataset with 104
failures, wide uncertainty on 17 held-out failures, anonymous feature identifiers,
and no production-readiness claim. Stage 2B was committed locally only; nothing was
pushed to GitHub.
