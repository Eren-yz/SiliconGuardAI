# SiliconGuard AI v1.0.0 release notes

**Release date:** 2026-12-16
**Status:** local release candidate prepared and committed; not published to GitHub

## Overview

v1.0.0 is the final QA and release-preparation milestone for an exploratory,
CPU-only study on the UCI SECOM semiconductor dataset. It includes the frozen
Stage 1 pipeline, the single chronological Stage 2A evaluation, and the Stage 2B
Streamlit dashboard, plus final documentation, attribution, licensing guidance,
release notes, and a minimal CI workflow.

No model was retrained, no threshold was optimized, no algorithm or dataset was
added, and frozen evaluation results were not modified.

## Included

- Four-page Streamlit dashboard (`app.py`): Overview, Defect Scanner, Feature
  Intelligence, Model Analysis.
- Five persisted frozen pipelines: primary Random Forest (444 inputs) and four
  Logistic Regression variants (full 444, ANOVA-20, ANOVA-40, PCA-95 159).
- Scanner validation for the exact 590-feature schema (`S000`-`S589`), missing-value
  diagnostics, SHA-256 model verification, uncalibrated scoring, deterministic risk
  ranking, inspection budgets, model switching, and ranked CSV export.
- Reproducibility scripts: `run_stage1.py`, `run_stage2a.py`, `prepare_stage2b.py`,
  and `verify_release.py`.
- Documentation: finalized README, attribution and licensing documents, changelog,
  and CI workflow.

## Key verified facts

- Verified dataset shape: **1567 rows x 590 features** (104 failures total).
- Chronological held-out partition: **313 records with only 17 failures**.
- Primary Random Forest held-out **AP 0.091** and **zero failure recall** at the
  default 0.5 threshold.
- Logistic Regression ANOVA-20 held-out **AP 0.332** is a comparative finding, not
  a newly selected primary model.
- Decision Tree, KNN, and Dummy(prior) from Stage 1 were not persisted and could not
  be evaluated on the held-out partition without refitting.
- No established production deployment reliability is claimed.

## Release verification

- **Clean environment:** isolated Python 3.12.13 virtual environment, pinned
  dependencies installed with `uv pip install --system-certs` (TLS verification
  enabled, OS trust store). All 51 installed packages were compatible.
- **Tests:** 77 passed at the v1.0.0 release; the post-audit corrective revisions
  expanded the suite to 124 tests (see `CHANGELOG.md`).
- **Artifact integrity:** 20 Stage 1 manifest entries, 16 Stage 2A manifest entries,
  and 9 freeze pins (5 model artifacts, split, 3 raw files) verified by SHA-256.
- **Runtime:** local Streamlit startup from the clean environment, all five model
  loads, and illustrative-upload scoring verified at release time. The bundled
  scored demo was later removed in the release-blocker fix; the scanner now shows
  an explicit empty state and keeps only the downloadable 590-column template.
- **Browser:** historical release QA used a temporary five-row upload for ranking
  and warning display, model switch to ANOVA-20 (`lr_select20.joblib`), ranked CSV
  download, invalid CSV rejection, and smaller-viewport rendering at 500 x 844.
  The memorized-score results screenshot from that demo was removed. Stage 2B
  browser evidence was reused for the desktop screenshots and interactions.
- **Audit:** no secrets, machine-specific paths, or tracked temporary/cache files
  found; imports compile; `pip check` / `uv pip check` report compatibility.
- **Corrective release blockers:** path-restricted model loaders with mandatory
  checksum records, complete archive safety (unexpected members, drive-relative
  paths, temporary verified downloads, existing raw-file verification), stricter
  CSV validation/export, and corrected Stage 2A report wording were added before
  the local corrective commit.

## Screenshots

See `artifacts/screenshots/` (`stage2b_overview.png`, `stage2b_scanner.png`,
`stage2b_features.png`, and `stage2b_analysis.png`). The memorized-score
`stage2b_scanner_results.png` screenshot and the stale `stage3_small_viewport.png`
screenshot of the removed example-download button were removed.

## Known limitations

- Small, single-dataset study; 17 held-out failures give wide uncertainty.
- Random training-partition CV is not a temporal validation result; bootstrap
  intervals are post-hoc IID row-level summaries and are not time-aware.
- Hyperparameter search used a small exhaustive grid, not stratified-uniform
  sampling or Latin Hypercube sampling (LHS); Random Forest importance is
  impurity-based and permutation/consumer-permutation sensitivity was not
  assessed.
- Anonymous feature identifiers carry no physical sensor meaning; no `p1`-`p4`
  features exist and standardized Logistic Regression coefficients are collinear
  and not causal effects.
- Scores are uncalibrated; Brier/ECE are not reported. Inspection-budget cutoffs
  can contain ties (20% cutoff: 5-6 captured failures by tie order).
- The dashboard is an exploratory prototype, not a production defect detector.

## Licensing

- Dataset: UCI SECOM, CC BY 4.0 (see `docs/attribution.md`).
- Original code: no license granted yet; MIT recommended pending owner approval
  (see `docs/licensing.md`).

## Upgrade / publication note

The repository remains local. A GitHub Actions workflow is included, but it has not
been executed remotely because the repository has not been pushed.
