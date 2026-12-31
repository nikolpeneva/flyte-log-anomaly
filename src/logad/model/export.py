"""Export of the trained model to ONNX, verification and benchmark.

What goes into the .onnx file:
  * the Isolation Forest itself (all trees, as the TreeEnsemble operator)
  * in the file's metadata: the vectorizer's vocabulary (which event id is
    which column), its TF-IDF weights if any, and the score offset. So the
    one file is everything needed to score a new log.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType

from logad.features.vectorize import EventCountVectorizer
from logad.model.train import ModelBundle

INPUT_NAME = "features"
METADATA_KEY = "logad"  # key under which our vectorizer settings are stored
TARGET_OPSET = {"": 17, "ai.onnx.ml": 3}


def export_onnx(bundle: ModelBundle, path: Path) -> Path:
    n_features = len(bundle.vectorizer.feature_names)
    model = to_onnx(
        bundle.model,
        initial_types=[(INPUT_NAME, FloatTensorType([None, n_features]))],
        target_opset=TARGET_OPSET,
    )
    metadata = {
        "vocabulary": [int(e) for e in bundle.vectorizer.vocabulary],
        "tfidf": bundle.vectorizer.tfidf,
        "idf": None if bundle.vectorizer.idf is None else bundle.vectorizer.idf.tolist(),
        "offset": float(bundle.model.offset_),
        "feature_names": bundle.vectorizer.feature_names,
    }
    entry = model.metadata_props.add()
    entry.key = METADATA_KEY
    entry.value = json.dumps(metadata)
    model.doc_string = "Isolation Forest for HDFS log anomaly detection (logad)"

    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


class OnnxScorer:
    def __init__(self, path: Path | str):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        props = self.session.get_modelmeta().custom_metadata_map
        if METADATA_KEY not in props:
            raise ValueError(f"{path} is not a logad model (no '{METADATA_KEY}' metadata)")
        meta = json.loads(props[METADATA_KEY])
        self.offset = meta["offset"]
        self.vectorizer = EventCountVectorizer(
            tfidf=meta["tfidf"],
            vocabulary=meta["vocabulary"],
            idf=None if meta["idf"] is None else np.asarray(meta["idf"], dtype=np.float32),
        )

    def run(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Raw ONNX outputs for an already vectorized matrix: (label, decision)."""
        label, decision = self.session.run(None, {INPUT_NAME: x.astype(np.float32)})
        return label.ravel(), decision.ravel()

    def anomaly_scores(self, sequences) -> np.ndarray:
        """Higher = more anomalous (same scale as ModelBundle.anomaly_scores)."""
        _, decision = self.run(self.vectorizer.transform(sequences))
        return -(decision + self.offset)

    def predict(self, sequences) -> np.ndarray:
        """1 = anomaly, 0 = normal."""
        label, _ = self.run(self.vectorizer.transform(sequences))
        return (label == -1).astype(np.int8)


@dataclass
class ExportReport:
    joblib_kb: float
    onnx_kb: float
    n_features: int
    n_trees: int
    # correctness on the benchmark rows
    max_score_diff: float  # largest difference in anomaly score
    label_agreement: float  # share of rows with the same label (1.0 = all)
    # one block at a time (real-time scoring), milliseconds per block
    sklearn_single_ms_p50: float
    sklearn_single_ms_p95: float
    onnx_single_ms_p50: float
    onnx_single_ms_p95: float
    # many blocks at once (batch scoring), blocks per second
    sklearn_batch_rows_per_s: float
    onnx_batch_rows_per_s: float
    batch_rows: int


def _single_row_ms(fn, x: np.ndarray, runs: int) -> tuple[float, float]:
    """p50 and p95 latency of fn(one row), in milliseconds."""
    rows = x[np.arange(runs) % len(x)]
    fn(rows[:1])
    times = []
    for i in range(runs):
        start = time.perf_counter_ns()
        fn(rows[i : i + 1])
        times.append(time.perf_counter_ns() - start)
    ms = np.asarray(times) / 1e6
    return float(np.percentile(ms, 50)), float(np.percentile(ms, 95))


def _rows_per_s(fn, x: np.ndarray, repeats: int = 3) -> float:
    """Throughput of fn(all rows); best of a few repeats."""
    fn(x[:1])
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn(x)
        best = min(best, time.perf_counter() - start)
    return len(x) / best


def benchmark(
    bundle: ModelBundle,
    joblib_path: Path,
    onnx_path: Path,
    sequences,
    single_runs: int = 500,
    max_batch_rows: int = 50_000,
) -> ExportReport:
    """Compare the ONNX model with the original on the same rows."""
    scorer = OnnxScorer(onnx_path)
    x = bundle.vectorizer.transform(sequences)[:max_batch_rows]

    sk_scores = -bundle.model.score_samples(x)
    onnx_label, onnx_decision = scorer.run(x)
    onnx_scores = -(onnx_decision + scorer.offset)
    sk_label = bundle.model.predict(x)

    sk_single = _single_row_ms(bundle.model.score_samples, x, single_runs)
    onnx_single = _single_row_ms(scorer.run, x, single_runs)

    return ExportReport(
        joblib_kb=round(joblib_path.stat().st_size / 1024, 1),
        onnx_kb=round(onnx_path.stat().st_size / 1024, 1),
        n_features=x.shape[1],
        n_trees=len(bundle.model.estimators_),
        max_score_diff=float(np.abs(sk_scores - onnx_scores).max()),
        label_agreement=float((sk_label == onnx_label).mean()),
        sklearn_single_ms_p50=round(sk_single[0], 3),
        sklearn_single_ms_p95=round(sk_single[1], 3),
        onnx_single_ms_p50=round(onnx_single[0], 3),
        onnx_single_ms_p95=round(onnx_single[1], 3),
        sklearn_batch_rows_per_s=round(_rows_per_s(bundle.model.score_samples, x)),
        onnx_batch_rows_per_s=round(_rows_per_s(scorer.run, x)),
        batch_rows=len(x),
    )


def format_report(report: ExportReport) -> str:
    r = asdict(report)
    speedup = r["sklearn_single_ms_p50"] / max(r["onnx_single_ms_p50"], 1e-9)
    return "\n".join(
        [
            f"  Model:            {r['n_trees']} trees, {r['n_features']} features",
            f"  Size:             joblib {r['joblib_kb']} KB, ONNX {r['onnx_kb']} KB",
            f"  Max score diff:   {r['max_score_diff']:.2e}",
            f"  Label agreement:  {r['label_agreement']:.4%}",
            "  One block (ms):        p50      p95",
            f"    scikit-learn    {r['sklearn_single_ms_p50']:>8.3f}"
            f" {r['sklearn_single_ms_p95']:>8.3f}",
            f"    ONNX Runtime    {r['onnx_single_ms_p50']:>8.3f} {r['onnx_single_ms_p95']:>8.3f}"
            f"   ({speedup:.1f}x faster)",
            f"  Batch of {r['batch_rows']:,} blocks (blocks/s):",
            f"    scikit-learn    {r['sklearn_batch_rows_per_s']:>12,.0f}",
            f"    ONNX Runtime    {r['onnx_batch_rows_per_s']:>12,.0f}",
        ]
    )
