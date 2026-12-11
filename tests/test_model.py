"""Tests for training, evaluation and saving of the model"""

import numpy as np

from logad.features.vectorize import EventCountVectorizer
from logad.model.evaluate import evaluate
from logad.model.train import ModelBundle, load_bundle, save_bundle, train_isolation_forest


def synthetic_sequences(seed=0):
    """500 'normal' blocks with the same shape + 10 clearly odd ones."""
    rng = np.random.default_rng(seed)
    normal = [[1, 2, 2, 2, 3, 3, 3, 4] + [5] * int(rng.integers(0, 2)) for _ in range(500)]
    odd = [[1, 6, 6, 6, 6, 7, 7] for _ in range(10)]
    return normal, odd


def test_isolation_forest_scores_odd_blocks_higher(tmp_path):
    normal, odd = synthetic_sequences()
    vec = EventCountVectorizer()
    model = train_isolation_forest(vec.fit_transform(normal + odd), n_estimators=50)
    bundle = ModelBundle(vectorizer=vec, model=model)

    scores = bundle.anomaly_scores(normal + odd)

    assert scores[500:].min() > np.median(scores[:500])

    # the saved bundle gives exactly the same scores
    save_bundle(bundle, tmp_path / "model.joblib")
    loaded = load_bundle(tmp_path / "model.joblib")
    np.testing.assert_allclose(loaded.anomaly_scores(normal + odd), scores)


def test_evaluate_counts_and_fpr():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.4])

    m = evaluate(y_true, y_pred, scores)

    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 3, 1)
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["fpr"] == 0.25
    assert 0 <= m["pr_auc"] <= 1
