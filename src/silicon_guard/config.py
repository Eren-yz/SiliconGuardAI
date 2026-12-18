"""Project configuration and constants for Stage 1."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
CV_DIR = ARTIFACT_DIR / "cv"
META_DIR = ARTIFACT_DIR / "metadata"
FIGURE_DIR = ARTIFACT_DIR / "figures"

DATASET_NAME = "SECOM"
DATASET_ID = 179
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/179/secom"
DATASET_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
DATASET_DOI = "10.24432/C54305"
DATASET_LICENSE = "CC BY 4.0"
DATASET_CITATION = (
    "McCann, M. & Johnston, A. (2008). SECOM [Dataset]. "
    "UCI Machine Learning Repository. https://doi.org/10.24432/C54305"
)
DOCUMENTED_INSTANCES = 1567
DOCUMENTED_FEATURES = 591

RAW_ZIP_FILE = RAW_DIR / "secom.zip"
RAW_ZIP_SHA256 = "eea568baf3c2229096d7d294cf0b096b5502bd96d92c0b80a65b84714059be8e"
RAW_ARCHIVE_MEMBERS = ("secom.data", "secom_labels.data", "secom.names")
RAW_DATA_FILE = RAW_DIR / "secom.data"
RAW_LABEL_FILE = RAW_DIR / "secom_labels.data"
RAW_NAMES_FILE = RAW_DIR / "secom.names"

PASS_LABEL = -1
FAIL_LABEL = 1
TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M:%S"

TEST_SIZE = 0.20
CV_FOLDS = 5
RANDOM_STATE = 42
MISSING_COLUMN_THRESHOLD = 0.50
SELECT_K_VALUES = (20, 40)
PCA_EXPLAINED_VARIANCE = 0.95

PARTITION_TRAIN = "train"
PARTITION_TEST = "test"


def ensure_directories() -> None:
    """Create the artifact directories used by the Stage 1 pipeline."""
    for path in (PROCESSED_DIR, MODEL_DIR, CV_DIR, META_DIR, FIGURE_DIR):
        path.mkdir(parents=True, exist_ok=True)
