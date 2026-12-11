"""Isolation Forest training and saving/loading of the model bundle.

The model is unsupervised: fit() receives only the feature matrix, no labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from logad.features.vectorize import EventCountVectorizer


@dataclass
class ModelBundle:
    vectorizer: EventCountVectorizer
    model: IsolationForest

    def anomaly_scores(self, sequences) -> np.ndarray:
        """Higher score = more anomalous"""
        return -self.model.score_samples(self.vectorizer.transform(sequences))

    def predict(self, sequences) -> np.ndarray:
        """1 = anomaly, 0 = normal, using the threshold learned in training"""
        raw = self.model.predict(self.vectorizer.transform(sequences))  # -1 / +1
        return (raw == -1).astype(np.int8)


def train_isolation_forest(
    x_train: np.ndarray,
    n_estimators: int = 200,
    max_samples: int | float | str = "auto",
    contamination: float | str = "auto",
    seed: int = 42,
) -> IsolationForest:
    """
    n_estimators  - number of trees. More = more stable scores, slower.
    max_samples   - points per tree ("auto" = min(256, n)). Small samples are
                    the whole point of the method, so do not raise it blindly.
    contamination - expected share of anomalies, used ONLY to pick the
                    decision threshold. "auto" uses the threshold from the
                    original paper; a number like 0.03 forces ~3% to be flagged.
    """
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=seed,
        n_jobs=-1,
    )
    return model.fit(x_train)


def save_bundle(bundle: ModelBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: Path) -> ModelBundle:
    if not path.exists():
        raise FileNotFoundError(f"No saved model found: {path}. Run first: uv run logad-train")
    return joblib.load(path)
