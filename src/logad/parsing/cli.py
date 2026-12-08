"""Parse HDFS.log with Drain3 and save the result in data/processed/.

Usage:
    uv run logad-parse --limit 200000    # quick trial
    uv run logad-parse                   # the whole file (a few minutes)

Output:
    data/processed/templates.csv          the templates (event_id, template, count)
    data/processed/sequences.parquet      one row per block: block_id, events
    data/processed/drain3_state.bin       the trained Drain3 (for inference)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from logad import config
from logad.data.hdfs import iter_records
from logad.parsing.drain import (
    make_config,
    mine,
    save_miner,
    sequences_frame,
    templates_frame,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Drain3 parsing of an HDFS log.")
    parser.add_argument("--log", type=Path, help="path to the log file (default: HDFS.log)")
    parser.add_argument("--limit", type=int, help="only the first N lines")
    parser.add_argument("--sim-th", type=float, default=0.5, help="Drain3 similarity threshold")
    parser.add_argument("--out", type=Path, default=config.PROCESSED_DIR, help="output directory")
    args = parser.parse_args(argv)

    log_path = args.log or config.find_file(config.HDFS_LOG_NAME)
    print(f"Parsing {log_path} (sim_th={args.sim_th})")

    start = time.perf_counter()
    miner, sequences, skipped = mine(
        iter_records(log_path, limit=args.limit), make_config(sim_th=args.sim_th)
    )
    elapsed = time.perf_counter() - start

    templates = templates_frame(miner)
    seqs = sequences_frame(sequences)

    args.out.mkdir(parents=True, exist_ok=True)
    templates.to_csv(args.out / "templates.csv", index=False)
    seqs.to_parquet(args.out / "sequences.parquet", index=False)
    save_miner(miner, args.out / "drain3_state.bin")

    total = int(templates["count"].sum())
    lengths = seqs["events"].map(len)
    print(f"\nDone in {elapsed:.0f} s ({total / max(elapsed, 1e-9):,.0f} lines/s)")
    print(f"Templates:            {len(templates)}")
    print(f"Blocks (sessions):    {len(seqs):,}")
    print(f"Events per block:     median {lengths.median():.0f}, max {lengths.max()}")
    print(f"Lines without blk_ id: {skipped:,}")
    print("\nTop 10 templates:")
    for row in templates.head(10).itertuples():
        print(f"  E{row.event_id:<3} {row.count:>10,}  {row.template}")
    print(f"\nSaved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
