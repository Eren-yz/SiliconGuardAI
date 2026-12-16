# Changelog

All notable changes to SiliconGuard AI are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and semantic versioning.

## [1.0.0] - 2026-12-16

### Added

- Final English README with architecture, provenance, installation, screenshots,
  cross-validation and chronological held-out results, missing-value and feature
  analysis, reproducibility steps, and limitations.
- Dataset attribution documentation, licensing recommendation, v1.0.0 release
  notes, and this changelog.
- `scripts/verify_release.py` to verify frozen checksums, model loading, template
  schema, and unlabeled example scoring.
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
- Dashboard startup, model loading, example CSV inference, CSV downloads, model
  switching, invalid upload rejection, and smaller-viewport rendering verified.

## Earlier development stages (pre-release)

- **Stage 2B** - Added the dark navy/cyan Streamlit dashboard with Overview, Defect
  Scanner, Feature Intelligence, and Model Analysis pages.
- **Stage 2A** - Ran the single frozen chronological held-out evaluation and saved
  metrics, bootstrap intervals, risk budgets, and feature analysis.
- **Stage 1** - Completed dataset audit, frozen chronological split, leakage-safe
  preprocessing, cross-validation model selection, and persisted pipelines.
