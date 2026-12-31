"""Event-count vectorization of block sessions.

This module provides a simple vectorizer that converts sequences of events
into a matrix of event counts, with optional TF-IDF weighting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

UNKNOWN = "unknown"  # name of the extra column for events never seen in training


@dataclass
class EventCountVectorizer:
    """Fit/transform API in the style of scikit-learn.
    tfidf - if True, apply TF-IDF weighting on top of the raw counts.
    """

    tfidf: bool = False
    vocabulary: list[int] = field(default_factory=list)
    idf: np.ndarray | None = None

    @property
    def feature_names(self) -> list[str]:
        return [f"E{e}" for e in self.vocabulary] + [UNKNOWN]

    def fit(self, sequences: Sequence[Sequence[int]]) -> EventCountVectorizer:
        """Learn the vocabulary (and IDF weights) from the training sequences."""
        self.vocabulary = sorted({int(e) for seq in sequences for e in seq})
        if self.tfidf:
            counts = self._count(sequences)

            n = counts.shape[0]
            df = (counts > 0).sum(axis=0)
            self.idf = (np.log((1 + n) / (1 + df)) + 1).astype(np.float32)
        return self

    def transform(self, sequences: Sequence[Sequence[int]]) -> np.ndarray:
        """Turn sequences into a (n_blocks, n_features) float32 matrix."""
        if not self.vocabulary:
            raise RuntimeError("The vectorizer is not fitted. Call fit() first.")
        counts = self._count(sequences)
        if self.tfidf:
            weighted = counts * self.idf
            norms = np.linalg.norm(weighted, axis=1, keepdims=True)
            counts = weighted / np.maximum(norms, 1e-12)
        return counts

    def fit_transform(self, sequences: Sequence[Sequence[int]]) -> np.ndarray:
        return self.fit(sequences).transform(sequences)

    def _count(self, sequences: Sequence[Sequence[int]]) -> np.ndarray:
        column = {event: i for i, event in enumerate(self.vocabulary)}
        unknown_col = len(self.vocabulary)
        matrix = np.zeros((len(sequences), len(self.vocabulary) + 1), dtype=np.float32)
        for row, seq in enumerate(sequences):
            for event in seq:
                matrix[row, column.get(event, unknown_col)] += 1
        return matrix
