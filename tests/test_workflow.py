"""End-to-end test: the whole Flyte workflow, executed locally on a tiny log."""

import pytest

from logad.workflows.training import Metrics, training_wf

NORMAL_BLOCK = [
    "081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /tmp/f {blk}",
    "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block {blk} "
    "src: /10.0.0.1:1 dest: /10.0.0.1:50010",
    "081109 203519 145 INFO dfs.DataNode$PacketResponder: Received block {blk} "
    "of size 100 from /10.0.0.1",
    "081109 203520 145 INFO dfs.DataNode$PacketResponder: PacketResponder 1 "
    "for block {blk} terminating",
]
ANOMALOUS_BLOCK = [
    "081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /tmp/f {blk}",
    "081109 203519 143 WARN dfs.DataNode$DataXceiver: writeBlock {blk} "
    "received exception java.io.IOException: Could not read from stream",
    "081109 203519 143 WARN dfs.DataNode$DataXceiver: writeBlock {blk} "
    "received exception java.io.IOException: Could not read from stream",
]


@pytest.fixture
def tiny_dataset(tmp_path):
    lines, labels = [], ["BlockId,Label"]
    for i in range(80):
        blk = f"blk_{i}"
        lines += [line.format(blk=blk) for line in NORMAL_BLOCK]
        labels.append(f"{blk},Normal")
    for i in range(80, 90):
        blk = f"blk_{i}"
        lines += [line.format(blk=blk) for line in ANOMALOUS_BLOCK]
        labels.append(f"{blk},Anomaly")

    log = tmp_path / "tiny.log"
    log.write_text("\n".join(lines) + "\n")
    csv = tmp_path / "labels.csv"
    csv.write_text("\n".join(labels) + "\n")
    return log, csv


def test_training_workflow_runs_end_to_end(tiny_dataset, monkeypatch):
    # do not read from / write to the local Flyte cache in tests
    monkeypatch.setenv("FLYTE_LOCAL_CACHE_ENABLED", "false")
    log, csv = tiny_dataset

    model, onnx_model, drain_state, metrics, export_report = training_wf(
        log_file=str(log), labels_file=str(csv), contamination="0.1", n_estimators=50
    )

    assert isinstance(metrics, Metrics)
    # 18 test blocks (20% of 90): 16 normal + 2 anomalous
    assert metrics.tp + metrics.fp + metrics.tn + metrics.fn == 18
    # the anomalies here are trivially different, so all of them must be caught
    assert metrics.recall == 1.0
    assert model.path.endswith(".joblib")
    assert drain_state.path.endswith(".bin")
    assert onnx_model.path.endswith(".onnx")
    assert export_report.label_agreement == 1.0
