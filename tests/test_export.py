"""Tests for the ONNX export: same scores as scikit-learn, metadata, report."""

import numpy as np
import pytest

from logad.features.vectorize import EventCountVectorizer
from logad.model.export import OnnxScorer, benchmark, export_onnx
from logad.model.train import ModelBundle, save_bundle, train_isolation_forest


def make_bundle(tfidf=False, seed=0):
    rng = np.random.default_rng(seed)
    normal = [[1, 2, 2, 2, 3, 3, 3, 4] + [5] * int(rng.integers(0, 3)) for _ in range(300)]
    odd = [[1, 6, 6, 6, 6, 7, 7] for _ in range(10)]
    sequences = normal + odd
    vec = EventCountVectorizer(tfidf=tfidf)
    model = train_isolation_forest(
        vec.fit_transform(sequences), n_estimators=30, contamination=0.03
    )
    return ModelBundle(vectorizer=vec, model=model), sequences


@pytest.mark.parametrize("tfidf", [False, True])
def test_onnx_gives_the_same_scores_and_labels(tmp_path, tfidf):
    bundle, sequences = make_bundle(tfidf=tfidf)
    path = export_onnx(bundle, tmp_path / "model.onnx")

    scorer = OnnxScorer(path)

    np.testing.assert_allclose(
        scorer.anomaly_scores(sequences), bundle.anomaly_scores(sequences), atol=1e-5
    )
    np.testing.assert_array_equal(scorer.predict(sequences), bundle.predict(sequences))


def test_metadata_carries_the_vectorizer(tmp_path):
    bundle, _ = make_bundle()
    scorer = OnnxScorer(export_onnx(bundle, tmp_path / "model.onnx"))

    assert scorer.vectorizer.vocabulary == bundle.vectorizer.vocabulary
    assert scorer.vectorizer.feature_names == bundle.vectorizer.feature_names
    assert scorer.vectorizer.transform([[999]])[0, -1] == 1


def test_benchmark_report(tmp_path):
    bundle, sequences = make_bundle()
    joblib_path = tmp_path / "model.joblib"
    save_bundle(bundle, joblib_path)
    onnx_path = export_onnx(bundle, tmp_path / "model.onnx")

    report = benchmark(bundle, joblib_path, onnx_path, sequences, single_runs=20)

    assert report.label_agreement == 1.0
    assert report.max_score_diff < 1e-5
    assert report.n_trees == 30
    assert report.onnx_kb > 0 and report.joblib_kb > 0
    assert report.onnx_single_ms_p50 > 0
    assert report.batch_rows == len(sequences)


def test_rejects_an_onnx_file_without_logad_metadata(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    path = tmp_path / "other.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))

    with pytest.raises(ValueError, match="not a logad model"):
        OnnxScorer(path)
