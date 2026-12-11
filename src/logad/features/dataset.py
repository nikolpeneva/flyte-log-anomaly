"""joining sequences with labels and splitting into train/test sets"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def attach_labels(sequences: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    merged = sequences.merge(labels, on="block_id", how="left")
    missing = int(merged["label"].isna().sum())
    if missing:
        print(f"Warning: {missing:,} blocks have no label and are dropped")
        merged = merged.dropna(subset=["label"])
    merged["label"] = merged["label"].astype("int8")
    return merged.reset_index(drop=True)


def split(
    data: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random train/test split, stratified by the label. Returns (train, test)."""
    train, test = train_test_split(
        data, test_size=test_size, random_state=seed, stratify=data["label"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)
