"""Baseline: features -> Isolation Forest -> evaluation, as one script.

Input (from logad-parse):
    data/processed/sequences.parquet
    anomaly_label.csv from the dataset

Output:
    data/models/isolation_forest.joblib   vectorizer + model (for ONNX export and demo)
    data/models/metrics.json              metrics on the test set + the run settings
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from logad import config
from logad.data.hdfs import load_labels
from logad.features.dataset import attach_labels, split
from logad.features.vectorize import EventCountVectorizer
from logad.model.evaluate import evaluate, format_report
from logad.model.train import ModelBundle, save_bundle, train_isolation_forest


def contamination_arg(value: str) -> float | str:
    return value if value == "auto" else float(value)


def max_samples_arg(value: str) -> int | float | str:
    if value == "auto":
        return value
    return float(value) if "." in value else int(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the baseline model.")
    parser.add_argument(
        "--sequences",
        type=Path,
        default=config.PROCESSED_DIR / "sequences.parquet",
        help="per-block sequences from logad-parse",
    )
    parser.add_argument("--labels", type=Path, help="anomaly_label.csv (default: from dataset)")
    parser.add_argument("--out", type=Path, default=config.MODELS_DIR, help="output directory")
    parser.add_argument("--tfidf", action="store_true", help="use TF-IDF weighting")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-samples", type=max_samples_arg, default="auto")
    parser.add_argument("--contamination", type=contamination_arg, default="auto")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    labels_path = args.labels or config.find_file(config.HDFS_LABELS_NAME)
    sequences = pd.read_parquet(args.sequences)
    data = attach_labels(sequences, load_labels(labels_path))
    train, test = split(data, test_size=args.test_size, seed=args.seed)
    print(
        f"Blocks: {len(data):,} (train {len(train):,}, test {len(test):,}), "
        f"anomalies {data['label'].mean():.2%}"
    )

    vectorizer = EventCountVectorizer(tfidf=args.tfidf)
    x_train = vectorizer.fit_transform(train["events"].tolist())
    print(f"Features: {x_train.shape[1]} ({'TF-IDF' if args.tfidf else 'event counts'})")

    start = time.perf_counter()
    model = train_isolation_forest(
        x_train,
        n_estimators=args.n_estimators,
        max_samples=args.max_samples,
        contamination=args.contamination,
        seed=args.seed,
    )
    train_seconds = time.perf_counter() - start
    bundle = ModelBundle(vectorizer=vectorizer, model=model)

    test_seqs = test["events"].tolist()
    metrics = evaluate(
        test["label"].to_numpy(),
        bundle.predict(test_seqs),
        bundle.anomaly_scores(test_seqs),
    )
    print(f"\nTrained in {train_seconds:.1f} s. Test set metrics:")
    print(format_report(metrics))

    args.out.mkdir(parents=True, exist_ok=True)
    save_bundle(bundle, args.out / "isolation_forest.joblib")
    run = {
        "settings": {
            "features": "tfidf" if args.tfidf else "counts",
            "n_estimators": args.n_estimators,
            "max_samples": args.max_samples,
            "contamination": args.contamination,
            "test_size": args.test_size,
            "seed": args.seed,
        },
        "data": {"blocks": len(data), "train": len(train), "test": len(test)},
        "train_seconds": round(train_seconds, 2),
        "metrics": metrics,
    }
    (args.out / "metrics.json").write_text(json.dumps(run, indent=2))
    print(f"\nSaved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
