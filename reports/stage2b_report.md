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
when columns or rows exceed 50% missing. It rejects duplicate CSV headers before
pandas can rename them (including when the file begins with blank lines), empty
header names, missing or unexpected columns, boolean values (`TRUE`/`FALSE`,
`yes`/`no`, `T`/`F`) including Python boolean objects in object columns,
non-numeric values, infinity, empty or header-only files, and entirely missing
rows; accepted numeric cells are converted to canonical floats before scoring,
and rejected files are never scored.

All five frozen pipelines are selectable, with the primary Random Forest
preselected. Before any `joblib.load` call, the selected artifact path is resolved
inside the trusted `artifacts/models` directory (rejecting absolute paths, Windows
drive-relative paths, and parent traversal), and its SHA-256 is verified against
`artifacts/metadata/stage2a_freeze.json`, `feature_schema.json`, and a mandatory
`checksums.json` registry entry. Missing records or mismatched checksums fail
closed before loading. Checksums detect isolated or accidental changes; they do
not protect against an attacker who can modify both the model and its trusted
manifests.

Results show uncalibrated failure scores, labels at the frozen default 0.5 threshold,
deterministic risk ranks (ties broken by upload row order), inspection-budget
columns at 5%, 10%, 20%, and 30%, and CSV export with spreadsheet-formula
injection sanitization (including control characters and leading tabs/newlines).
The page never claims a discovery rate for unlabeled uploads because labels are
unknown. A header-only 590-column template is available under
`artifacts/templates/`; no bundled scored example is included, and the page shows
an explicit empty state until the user uploads a valid CSV.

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

- Trust, security, and TLS:
  - Model loaders resolve artifact paths inside the trusted `artifacts/models`
    directory, rejecting absolute paths, Windows drive-relative paths, and parent
    traversal, and require matching freeze, schema, and checksum-registry entries
    before any `joblib.load` call. Checksums detect isolated or accidental changes;
    they do not protect against an attacker who can alter both the model and its
    trusted manifests.
  - No retraining, threshold search, new algorithms, or additional datasets are part of
    the dashboard.
  - Dependency installation keeps TLS verification enabled; `--trusted-host` is
    not used and certificate verification is never disabled. On a network with a
    private TLS-terminating proxy, install the organization's CA in the OS trust
    store and use `uv pip install --system-certs` or
    `python -m pip install --use-feature=truststore`.
  - Raw SECOM ZIP archives are downloaded to a temporary file and digest-verified
    against the pinned SHA-256 before replacing any existing archive. Extraction
    rejects unexpected members, absolute paths, Windows drive-relative paths, and
    traversal using either slash style; existing raw files are verified against
    pinned digests before being treated as valid.

## Verification

- Automated tests: `tests/test_stage2b.py` includes 40 focused tests covering
  templates, validation and rejection paths (including duplicate headers after
  blank lines, duplicate empty headers, boolean values, and object booleans),
  checksum verification and caching, mandatory checksum entries, path traversal
  rejection, model metadata, deterministic inference and ranking,
  formula-injection-safe CSV export including control characters, theme and
  dependency pinning, all four pages via Streamlit AppTest, scanner upload and
  model-switch behavior, excessive-missingness warnings, and report/screenshot
  existence. `tests/test_artifact_security.py` adds 10 focused loader/path tests,
  and `tests/test_dataset.py` covers archive safety and existing raw-file
  verification. The full suite passes: **124 passed**.
- Browser verification (historical release QA): all four pages were loaded and
  inspected in the in-app Chromium browser against a local Streamlit server using
  a temporary five-row upload (the bundled demo input and its memorized-score
  results screenshot were removed in the release-blocker fix). The run checked
  the uncalibrated-score and no-discovery-rate framing, missingness warnings,
  ranked table and inspection-budget columns, ranked CSV download, model switching
  to Logistic Regression - ANOVA-20, and rejection of an invalid two-column CSV.
  Current empty-state behavior and synthetic-upload scoring are covered by
  Streamlit AppTest.
- Screenshots (real browser, dark navy theme):
  - `artifacts/screenshots/stage2b_overview.png`
  - `artifacts/screenshots/stage2b_scanner.png`
  - `artifacts/screenshots/stage2b_features.png`
  - `artifacts/screenshots/stage2b_analysis.png`

## Blockers and limitations

No code or verification blockers are recorded for Stage 2B. On networks with a
private TLS-terminating proxy, package installation requires the organization's
CA in the operating-system store and verification must remain enabled.

Product limitations are unchanged from Stage 2A: a single small dataset with 104
failures, wide uncertainty on 17 held-out failures, uncalibrated scores,
post-hoc IID bootstrap intervals that are not time-aware, anonymous feature
identifiers, and no production-readiness claim. Stage 2B was committed locally
only; nothing was pushed to GitHub.
