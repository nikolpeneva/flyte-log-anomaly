"""The training pipeline as a Flyte workflow.

Every stage from the plain scripts becomes one typed @task. The tasks do not
contain any ML logic of their own: they only call the functions from
logad.parsing, logad.features and logad.model. That way the same code runs
as a script, in a test and inside Flyte.

    log_file, labels_file
          |
     parse_logs        Drain3 -> per-block sequences + templates + Drain3 state
          |
     prepare_dataset   attach labels, stratified train/test split
          |
     train_model       event counts / TF-IDF + Isolation Forest -> model bundle
          |
     evaluate_model    precision, recall, F1, FPR, PR-AUC, ROC-AUC + Flyte Deck
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from flytekit import Deck, ImageSpec, Resources, current_context, task, workflow
from flytekit.deck import DeckField
from flytekit.types.file import FlyteFile

from logad.data.hdfs import iter_records, load_labels
from logad.features.dataset import attach_labels, split
from logad.features.vectorize import EventCountVectorizer
from logad.model.evaluate import evaluate
from logad.model.export import ExportReport, benchmark, export_onnx
from logad.model.train import ModelBundle, load_bundle, save_bundle, train_isolation_forest
from logad.parsing.drain import make_config, mine, save_miner, sequences_frame, templates_frame

REPO_ROOT = Path(__file__).resolve().parents[3]

image = ImageSpec(
    name="logad",
    python_version="3.11",
    requirements=str(REPO_ROOT / "uv.lock"),
    registry=os.environ.get("LOGAD_REGISTRY", "localhost:5050"),
    platform="linux/arm64",
    # flytekit's default uv (0.5.1) is too old to read a current uv.lock.
    # Keep this at the same minor version as `uv --version` on the Mac.
    builder_config={"uv_image": "ghcr.io/astral-sh/uv:0.11"},
)

# Bump this when the code of a task changes in a way that changes its output.
# Flyte reuses a cached result only if the task name, cache_version and ALL
# inputs are the same as in an earlier run.
CACHE_VERSION = "1"


@dataclass
class Metrics:
    """Evaluation results. A dataclass is a typed Flyte output, so the values
    are visible in FlyteConsole and can be consumed by other workflows."""

    precision: float
    recall: float
    f1: float
    fpr: float
    pr_auc: float
    roc_auc: float
    tp: int
    fp: int
    tn: int
    fn: int


def _contamination(value: str) -> float | str:
    return value if value == "auto" else float(value)


def _max_samples(value: str) -> int | float | str:
    if value == "auto":
        return value
    return float(value) if "." in value else int(value)


@task(
    container_image=image,
    cache=True,
    cache_version=CACHE_VERSION,
    requests=Resources(cpu="1", mem="2Gi"),
    limits=Resources(mem="8Gi"),
)
def parse_logs(
    log_file: FlyteFile, limit: int = 0, sim_th: float = 0.5
) -> tuple[pd.DataFrame, pd.DataFrame, FlyteFile]:
    log_path = log_file.download()
    records = iter_records(log_path, limit=limit or None)
    miner, sequences, skipped = mine(records, make_config(sim_th=sim_th))
    print(f"{len(sequences):,} blocks, {len(miner.drain.clusters)} templates, {skipped} skipped")

    state_path = Path(current_context().working_directory) / "drain3_state.bin"
    save_miner(miner, state_path)
    return sequences_frame(sequences), templates_frame(miner), FlyteFile(str(state_path))


@task(container_image=image, cache=True, cache_version=CACHE_VERSION)
def prepare_dataset(
    sequences: pd.DataFrame, labels_file: FlyteFile, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach the labels and make a stratified train/test split."""
    data = attach_labels(sequences, load_labels(labels_file.download()))
    train, test = split(data, test_size=test_size, seed=seed)
    print(f"train {len(train):,}, test {len(test):,}, anomalies {data['label'].mean():.2%}")
    return train, test


@task(
    container_image=image,
    cache=True,
    cache_version=CACHE_VERSION,
    retries=2,
    requests=Resources(cpu="1", mem="2Gi"),
    limits=Resources(mem="6Gi"),
)
def train_model(
    train: pd.DataFrame,
    features: str = "counts",
    n_estimators: int = 200,
    max_samples: str = "auto",
    contamination: str = "0.03",
    seed: int = 42,
) -> FlyteFile:
    if features not in ("counts", "tfidf"):
        raise ValueError(f"features must be 'counts' or 'tfidf', got {features!r}")
    vectorizer = EventCountVectorizer(tfidf=features == "tfidf")
    x_train = vectorizer.fit_transform(train["events"].tolist())
    model = train_isolation_forest(
        x_train,
        n_estimators=n_estimators,
        max_samples=_max_samples(max_samples),
        contamination=_contamination(contamination),
        seed=seed,
    )
    path = Path(current_context().working_directory) / "isolation_forest.joblib"
    save_bundle(ModelBundle(vectorizer=vectorizer, model=model), path)
    return FlyteFile(str(path))


@task(
    container_image=image,
    enable_deck=True,
    deck_fields=(DeckField.INPUT, DeckField.OUTPUT, DeckField.TIMELINE),
)
def evaluate_model(model: FlyteFile, test: pd.DataFrame, templates: pd.DataFrame) -> Metrics:
    """Score the test set and publish a Flyte Deck with the results."""
    bundle = load_bundle(Path(model.download()))
    sequences = test["events"].tolist()
    result = evaluate(
        test["label"].to_numpy(),
        bundle.predict(sequences),
        bundle.anomaly_scores(sequences),
    )

    table = pd.DataFrame(
        {
            "metric": ["precision", "recall", "F1", "FPR", "PR-AUC", "ROC-AUC"],
            "value": [result[k] for k in ("precision", "recall", "f1", "fpr", "pr_auc", "roc_auc")],
        }
    )
    confusion = pd.DataFrame(
        [[result["tn"], result["fp"]], [result["fn"], result["tp"]]],
        index=["real normal", "real anomaly"],
        columns=["predicted normal", "predicted anomaly"],
    )
    Deck(
        "Metrics",
        "<h3>Test set metrics</h3>"
        + table.to_html(index=False, float_format="%.4f")
        + "<h3>Confusion matrix</h3>"
        + confusion.to_html(),
    )
    Deck("Templates", templates.to_html(index=False))
    return Metrics(**result)


@task(
    container_image=image,
    enable_deck=True,
    deck_fields=(DeckField.INPUT, DeckField.OUTPUT, DeckField.TIMELINE),
    requests=Resources(cpu="1", mem="2Gi"),
)
def export_model(model: FlyteFile, test: pd.DataFrame) -> tuple[FlyteFile, ExportReport]:
    """Export to ONNX, verify it gives the same scores, and measure size and latency."""
    joblib_path = Path(model.download())
    bundle = load_bundle(joblib_path)
    onnx_path = Path(current_context().working_directory) / "isolation_forest.onnx"
    export_onnx(bundle, onnx_path)

    report = benchmark(bundle, joblib_path, onnx_path, test["events"].tolist())
    if report.label_agreement < 0.999:
        raise ValueError(f"ONNX labels differ from scikit-learn: {report.label_agreement:.4%}")

    rows = [
        ("File size (KB)", report.joblib_kb, report.onnx_kb),
        ("One block, p50 (ms)", report.sklearn_single_ms_p50, report.onnx_single_ms_p50),
        ("One block, p95 (ms)", report.sklearn_single_ms_p95, report.onnx_single_ms_p95),
        (
            f"Batch of {report.batch_rows:,} (blocks/s)",
            report.sklearn_batch_rows_per_s,
            report.onnx_batch_rows_per_s,
        ),
    ]
    table = pd.DataFrame(rows, columns=["", "scikit-learn (joblib)", "ONNX Runtime"])
    Deck(
        "ONNX export",
        f"<h3>{report.n_trees} trees, {report.n_features} features</h3>"
        + table.to_html(index=False)
        + f"<p>Max score difference: {report.max_score_diff:.2e}<br>"
        + f"Label agreement: {report.label_agreement:.4%}</p>",
    )
    return FlyteFile(str(onnx_path)), report


@workflow
def training_wf(
    log_file: FlyteFile,
    labels_file: FlyteFile,
    limit: int = 0,
    sim_th: float = 0.5,
    test_size: float = 0.2,
    features: str = "counts",
    n_estimators: int = 200,
    max_samples: str = "auto",
    contamination: str = "0.03",
    seed: int = 42,
) -> tuple[FlyteFile, FlyteFile, FlyteFile, Metrics, ExportReport]:
    """Raw logs -> trained model + metrics + ONNX export.
    Returns (model .joblib, model .onnx, drain3 state, metrics, export report).
    """
    sequences, templates, drain_state = parse_logs(log_file=log_file, limit=limit, sim_th=sim_th)
    train, test = prepare_dataset(
        sequences=sequences, labels_file=labels_file, test_size=test_size, seed=seed
    )
    model = train_model(
        train=train,
        features=features,
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        seed=seed,
    )
    metrics = evaluate_model(model=model, test=test, templates=templates)
    onnx_model, export_report = export_model(model=model, test=test)
    return model, onnx_model, drain_state, metrics, export_report
