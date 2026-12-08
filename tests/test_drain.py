"""Tests for the Drain3 stage. They do not need the downloaded dataset."""

from logad.data.hdfs import parse_line
from logad.parsing.drain import load_miner, mine, save_miner, sequences_frame, templates_frame

LINES = [
    "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_1 "
    "src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
    "081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: "
    "/mnt/hadoop/mapred/system/job_200811092030_0001/job.jar. blk_1",
    "081109 203519 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-2 "
    "src: /10.250.10.6:40524 dest: /10.250.10.6:50010",
    "081109 203520 145 INFO dfs.DataNode$PacketResponder: PacketResponder 1 "
    "for block blk_1 terminating",
    "081109 203521 145 INFO dfs.DataNode$PacketResponder: PacketResponder 2 "
    "for block blk_-2 terminating",
]


def records():
    return [parse_line(line, i) for i, line in enumerate(LINES, start=1)]


def test_same_message_with_different_ids_gives_same_template():
    miner, sequences, skipped = mine(records(), progress_every=0)
    templates = templates_frame(miner)

    assert skipped == 0
    receiving = templates[templates["template"].str.startswith("Receiving block")]
    assert len(receiving) == 1
    assert receiving.iloc[0]["count"] == 2
    assert "<BLK>" in receiving.iloc[0]["template"]
    assert "<IP>" in receiving.iloc[0]["template"]


def test_events_are_grouped_per_block_in_order():
    miner, sequences, _ = mine(records(), progress_every=0)

    assert set(sequences) == {"blk_1", "blk_-2"}
    assert len(sequences["blk_1"]) == 3
    assert len(sequences["blk_-2"]) == 2
    assert sequences["blk_1"][0] == sequences["blk_-2"][0]
    assert sequences["blk_1"][-1] == sequences["blk_-2"][-1]

    frame = sequences_frame(sequences)
    assert list(frame.columns) == ["block_id", "events"]


def test_saved_miner_matches_known_messages(tmp_path):
    miner, sequences, _ = mine(records(), progress_every=0)
    state = tmp_path / "drain3_state.bin"
    save_miner(miner, state)

    loaded = load_miner(state)
    new_line = "Receiving block blk_999 src: /10.1.1.1:1 dest: /10.1.1.1:50010"
    cluster = loaded.match(new_line)

    assert cluster is not None
    assert cluster.cluster_id == sequences["blk_1"][0]
