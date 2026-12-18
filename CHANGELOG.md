# Changelog

All notable changes to SiliconGuard AI are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and semantic versioning.

## Post-audit corrective revision (unreleased)

### Fixed

- `DropHighMissingColumns` now selects DataFrame columns by fitted names and
  rejects missing, unexpected, or duplicate input columns; array inputs retain
  positional selection. Reordered DataFrames therefore select the correct fitted
  columns instead of relying on positional `iloc`.
- `ClampedSelectKBest` no longer mutates `k` during `fit`; the effective fitted
  value is stored in `k_`, and `variant_description` reads `k_`.
- Scanner CSV validation detects duplicate headers before pandas can rename them,
  rejects boolean feature tokens, converts accepted numeric cells to canonical
  floats before prediction, and rejects duplicate DataFrame columns.
- CSV export sanitizes string cells against spreadsheet formula injection.
- Model loading now requires mandatory freeze and `checksums.json` SHA-256 entries
  and fails closed before joblib loading when an entry is missing or mismatched.
- Dataset download/extraction verifies the pinned SECOM ZIP SHA-256, rejects
  corrupt archives, rejects path traversal, and extracts only expected members.
- Model loaders resolve artifact paths inside `artifacts/models` and reject
  absolute paths, Windows drive-relative paths, and parent traversal before any
  `joblib.load` call; dashboard and evaluation loaders both require matching
  frozen artifact records and mandatory checksum-registry entries.
- Dataset downloads write to a temporary file and verify the pinned SECOM ZIP
  SHA-256 before replacing an existing archive. Extraction rejects unexpected
  members, absolute paths, Windows drive-relative paths, and traversal using either
  slash style; existing raw files are verified against pinned digests before use.
- CSV validation rejects duplicate headers even after leading blank lines, reports
  duplicate/blank header positions informatively, and rejects Python boolean values
  inside object columns. CSV export sanitizes leading tabs, carriage returns,
  newlines, and control characters and quotes all fields so embedded control
  characters remain valid CSV.
- Stage 2A report wording now states that the full and PCA pipelines flag four
  records each (TP=2, FP=2), matching the frozen metrics.
- Audit duplicate-column grouping verifies exact column equality after hashing
  and reports the corrected seven group sizes (3, 4, 5, 10, 15, 33, 41).
- Corrected Stage 2A interpretation: held-out AP exceeded the CV mean for all four
  LR variants, but `select40` ROC-AUC fell from 0.669 to 0.640; Random Forest has
  zero failure recall at 0.5; bootstrap intervals are labelled post-hoc
  descriptive IID summaries and not time-aware; Brier/ECE are explicitly not
  reported; inspection-budget tie sensitivity is reported (20% cutoff: 5-6 of 17
  failures depending on tie order).
- Reports/scripts no longer contain machine-specific install verification claims.
- Documentation now states that no `p1`-`p4` features exist, distinguishes
  standardized from raw-unit coefficient interpretation, and notes exact
  duplicate-column collinearity.

### Changed

- Removed the bundled five-row scanner demo (`scanner_example.csv`) and its
  download action, plus the memorized-score results screenshot and the stale
  `stage3_small_viewport.png` screenshot showing the removed download button. The
  scanner keeps the header-only feature template and shows an explicit empty state
  until a user uploads a valid CSV.
- Added a training-only `modeling.forward_chaining_cv` diagnostic using earlier
  timestamp blocks only; it does not use held-out data and was not used for
  selection.
- Added tie-sensitivity and core evaluation helpers/tests.
- Declared direct runtime dependencies in `pyproject.toml`/`requirements.txt` and
  moved pytest to `requirements-dev.txt`.
- Documented exhaustive small-grid search (not stratified-uniform/LHS sampling)
  and impurity-only importance (no permutation/consumer-permutation sensitivity)
  as limitations.

### Verified

- Full test suite (124 tests) passed; frozen models, split, and held-out result
  tables were not retrained, modified, or reused for selection.
- `scripts/verify_release.py` verifies both checksum manifests, all freeze pins,
  the pinned ZIP digest, template schema, and loading all five checksum-verified
  model pipelines without bundled demo scoring.

## [1.0.0] - 2026-12-16

### Added

- Final English README with architecture, provenance, installation, screenshots,
  cross-validation and chronological held-out results, missing-value and feature
  analysis, reproducibility steps, and limitations.
- Dataset attribution documentation, licensing recommendation, v1.0.0 release
  notes, and this changelog.
- `scripts/verify_release.py` to verify frozen checksums, model loading, template
  schema, and (at v1.0.0) temporary illustrative-upload scoring; the bundled scored
  demo was later removed.
- Minimal GitHub Actions test workflow in `.github/workflows/tests.yml`.
- Stage 3 smaller-viewport browser screenshot (`stage3_small_viewport.png`).

### Changed

- Package metadata (`pyproject.toml`) and `silicon_guard.__version__` bumped to
  `1.0.0`.
- Dashboard sidebar now uses `initial_sidebar_state="auto"` so it collapses at
  narrower viewports; no interface redesign was performed.
- README documents the actual 590 features, 17 held-out failures, Random Forest
  held-out AP 0.091 and zero failure recall, LR ANOVA-20 AP 0.332 as a comparative
  finding only, non-persisted Stage 1 models, and the absence of established
  production deployment reliability.

### Verified

- Clean isolated Python 3.12 environment with pinned dependencies installed using
  secure TLS verification and the OS trust store.
- All 77 tests passed in the clean environment.
- All 20 Stage 1 checksums, 16 Stage 2A checksums, and 9 freeze pins verified.
- Dashboard startup, model loading, temporary illustrative-upload inference, CSV
  downloads, model switching, invalid upload rejection, and smaller-viewport
  rendering verified.

## Earlier development stages (pre-release)

- **Stage 2B** - Added the dark navy/cyan Streamlit dashboard with Overview, Defect
  Scanner, Feature Intelligence, and Model Analysis pages.
- **Stage 2A** - Ran the single frozen chronological held-out evaluation and saved
  metrics, bootstrap intervals, risk budgets, and feature analysis.
- **Stage 1** - Completed dataset audit, frozen chronological split, leakage-safe
  preprocessing, cross-validation model selection, and persisted pipelines.
