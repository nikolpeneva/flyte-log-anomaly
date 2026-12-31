# Export a trained model to ONNX and measure size and latency.

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from logad import config
from logad.model.export import benchmark, export_onnx, format_report
from logad.model.train import load_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the model to ONNX and benchmark it.")
    parser.add_argument("--model", type=Path, default=config.MODELS_DIR / "isolation_forest.joblib")
    parser.add_argument(
        "--sequences", type=Path, default=config.PROCESSED_DIR / "sequences.parquet"
    )
    parser.add_argument("--out", type=Path, default=config.MODELS_DIR, help="output directory")
    parser.add_argument("--rows", type=int, default=50_000, help="blocks used for the benchmark")
    args = parser.parse_args(argv)

    bundle = load_bundle(args.model)
    onnx_path = export_onnx(bundle, args.out / "isolation_forest.onnx")
    print(f"Exported {onnx_path}")

    sequences = pd.read_parquet(args.sequences)["events"].tolist()
    report = benchmark(bundle, args.model, onnx_path, sequences, max_batch_rows=args.rows)
    print(format_report(report))

    (args.out / "export_report.json").write_text(json.dumps(asdict(report), indent=2))
    print(f"\nSaved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
