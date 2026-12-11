"""Tests for the vectorizer and the train/test split."""

import numpy as np
import pandas as pd
import pytest

from logad.features.dataset import attach_labels, split
from logad.features.vectorize import UNKNOWN, EventCountVectorizer


def test_counts_per_event():
    vec = EventCountVectorizer().fit([[1, 2, 1, 4, 4, 3]])

    assert vec.feature_names == ["E1", "E2", "E3", "E4", UNKNOWN]
    np.testing.assert_array_equal(vec.transform([[1, 2, 1, 4, 4, 3]]), [[2, 1, 1, 2, 0]])


def test_unseen_events_go_to_unknown_column():
    vec = EventCountVectorizer().fit([[1, 2]])

    np.testing.assert_array_equal(vec.transform([[1, 99, 98]]), [[1, 0, 2]])


def test_transform_before_fit_fails():
    with pytest.raises(RuntimeError):
        EventCountVectorizer().transform([[1]])


def test_tfidf_rows_have_unit_length_and_rare_events_weigh_more():
    # event 1 is in every block, event 2 only in one
    train = [[1, 1], [1], [1, 2]]
    vec = EventCountVectorizer(tfidf=True).fit(train)
    x = vec.transform(train)

    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.0, rtol=1e-6)
    assert vec.idf[1] > vec.idf[0]  # IDF of event 2 > IDF of event 1


def test_attach_labels_drops_unlabelled_blocks():
    sequences = pd.DataFrame({"block_id": ["a", "b", "c"], "events": [[1], [2], [3]]})
    labels = pd.DataFrame({"block_id": ["a", "b"], "label": [0, 1]})

    data = attach_labels(sequences, labels)

    assert data["block_id"].tolist() == ["a", "b"]
    assert data["label"].tolist() == [0, 1]


def test_split_keeps_anomaly_ratio_and_is_reproducible():
    data = pd.DataFrame(
        {
            "block_id": [f"b{i}" for i in range(1000)],
            "events": [[1]] * 1000,
            "label": [0] * 950 + [1] * 50,
        }
    )

    train, test = split(data, test_size=0.2, seed=7)
    train2, _ = split(data, test_size=0.2, seed=7)

    assert len(train) == 800 and len(test) == 200
    assert test["label"].sum() == 10  # 5% of 200
    assert train["block_id"].tolist() == train2["block_id"].tolist()
