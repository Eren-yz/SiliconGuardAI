# Dataset attribution and license

## SECOM dataset

| Field | Value |
| --- | --- |
| Dataset | SECOM |
| Repository | UCI Machine Learning Repository, dataset id 179 |
| Page | <https://archive.ics.uci.edu/dataset/179/secom> |
| DOI | [10.24432/C54305](https://doi.org/10.24432/C54305) |
| Citation | McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305 |
| License | Creative Commons Attribution 4.0 International (**CC BY 4.0**) |
| License text | <https://creativecommons.org/licenses/by/4.0/> |
| Documented shape | 1567 instances x 591 features |
| Actual verified shape | 1567 rows x 590 features |

SECOM is redistributed under **CC BY 4.0**. Any reuse or redistribution must retain
appropriate attribution to the dataset authors and UCI Machine Learning Repository,
link to the CC BY 4.0 license, and indicate whether changes were made. Attribution
must not imply endorsement by the dataset authors or UCI.

## Files and modifications

- `data/raw/secom.data`, `data/raw/secom_labels.data`, and `data/raw/secom.names`
  are preserved unmodified from the UCI distribution. Their source digests are
  recorded in `artifacts/metadata/provenance.json`.
- Derived artifacts in `data/processed/`, `artifacts/`, and `reports/` were created
  for this project. Modifications include a chronological train/test split,
  neutral feature identifiers `S000`-`S589`, leakage-safe preprocessing pipelines,
  cross-validation and held-out evaluation tables, figures, and an exploratory
  dashboard.
- The actual downloaded matrix contains 590 feature columns; the repository marks
  this difference from the documented 591 features explicitly.
- No physical sensor names, units, or process meanings were inferred or added.

## Original source code

The original source code in this repository is separate from the CC BY 4.0 dataset.
See [`licensing.md`](licensing.md) for its pending license recommendation.
