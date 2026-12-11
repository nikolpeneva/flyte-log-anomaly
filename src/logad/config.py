"""paths and constants"""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("LOGAD_DATA_DIR", "data")).resolve()

RAW_DIR = DATA_DIR / "raw"
HDFS_DIR = RAW_DIR / "hdfs_v1"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"

HDFS_URL = "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"
HDFS_ZIP = RAW_DIR / "HDFS_v1.zip"

HDFS_LOG_NAME = "HDFS.log"
HDFS_LABELS_NAME = "anomaly_label.csv"


def find_file(name: str, root: Path = HDFS_DIR) -> Path:
    """Find a file by name somewhere under `root`.
    The archive places labels in a preprocessed/ subdirectory, so search
    recursively instead of relying on an exact path.
    """
    matches = sorted(root.rglob(name))
    if not matches:
        raise FileNotFoundError(
            f"Cannot find '{name}' under {root}. Run first: uv run logad-download"
        )
    return matches[0]
