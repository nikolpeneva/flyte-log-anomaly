"""Template extraction with Drain3 and grouping of events per block.

What Drain3 does: it takes the free-text part of a line, e.g.

    Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: ...

and reduces it to a template (event template) with the variable parts masked:

    Receiving block <BLK> src: <IP> dest: <IP>

Every distinct template gets a number (cluster_id). From here on the model
only sees the numbers, not the text: "the block went through events 5, 5, 22, 11, 9...".

Outputs of this stage (for HDFS):
  * templates - table event_id -> template -> how many times it was seen
  * sequences - for each block: the sequence of event_ids in order of
                 appearance (this is the "session window" for HDFS)
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

from logad.data.hdfs import LogRecord

MASKS: list[tuple[str, str]] = [
    (r"blk_-?\d+", "BLK"),
    (r"/?\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?", "IP"),
    (r"(?<![\w])-?\d+(?![\w])", "NUM"),
]


def make_config(sim_th: float = 0.5, depth: int = 4) -> TemplateMinerConfig:
    """Drain3 configuration.

    sim_th - similarity threshold (0..1). Higher -> more, narrower templates.
    depth  - depth of the parse tree. 4 is the standard value for HDFS.
    """
    config = TemplateMinerConfig()
    config.drain_sim_th = sim_th
    config.drain_depth = depth
    config.masking_instructions = [MaskingInstruction(p, name) for p, name in MASKS]
    config.parametrize_numeric_tokens = True
    config.snapshot_interval_minutes = 10**9
    return config


def mine(
    records: Iterable[LogRecord],
    config: TemplateMinerConfig | None = None,
    progress_every: int = 1_000_000,
) -> tuple[TemplateMiner, dict[str, list[int]], int]:

    miner = TemplateMiner(config=config or make_config())
    sequences: dict[str, list[int]] = defaultdict(list)
    skipped = 0

    for n, record in enumerate(records, start=1):
        event_id = miner.add_log_message(record.content)["cluster_id"]
        if not record.block_ids:
            skipped += 1
        for block_id in record.block_ids:
            sequences[block_id].append(event_id)
        if progress_every and n % progress_every == 0:
            print(f"  ... {n:,} lines, {len(miner.drain.clusters)} templates", flush=True)

    return miner, dict(sequences), skipped


def templates_frame(miner: TemplateMiner) -> pd.DataFrame:
    rows = [
        {"event_id": c.cluster_id, "template": c.get_template(), "count": c.size}
        for c in miner.drain.clusters
    ]
    return pd.DataFrame(rows).sort_values("count", ascending=False, ignore_index=True)


def sequences_frame(sequences: dict[str, list[int]]) -> pd.DataFrame:
    """block_id -> list of event_ids, as a DataFrame (for parquet)."""
    return pd.DataFrame(
        {
            "block_id": list(sequences.keys()),
            "events": list(sequences.values()),
        }
    )


def save_miner(miner: TemplateMiner, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    miner.persistence_handler = FilePersistence(str(path))
    miner.save_state("final")
    miner.persistence_handler = None


def load_miner(path: Path, config: TemplateMinerConfig | None = None) -> TemplateMiner:
    if not path.exists():
        raise FileNotFoundError(f"No saved Drain3 state found: {path}")
    return TemplateMiner(FilePersistence(str(path)), config or make_config())
