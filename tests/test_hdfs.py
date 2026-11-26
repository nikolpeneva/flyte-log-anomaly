"""tests for parsing HDFS logs. These do not require a downloaded dataset"""

from datetime import datetime

from logad.data.hdfs import iter_records, load_labels, load_logs, parse_line

LINE_RECEIVING = (
    "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block "
    "blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010"
)
LINE_DELETE = (
    "081110 103045 19 WARN dfs.FSNamesystem: BLOCK* ask 10.250.14.38:50010 to delete "
    "blk_38865049064139660 blk_-6952295868487656571 blk_38865049064139660"
)


def test_parse_line_extracts_all_fields():
    record = parse_line(LINE_RECEIVING, line_no=7)

    assert record is not None
    assert record.line_no == 7
    assert record.timestamp == datetime(2008, 11, 9, 20, 35, 18)
    assert record.pid == 143
    assert record.level == "INFO"
    assert record.component == "dfs.DataNode$DataXceiver"
    assert record.content.startswith("Receiving block blk_-1608999687919862906")
    assert record.block_ids == ("blk_-1608999687919862906",)


def test_parse_line_keeps_unique_block_ids_in_order():
    record = parse_line(LINE_DELETE)

    assert record is not None
    assert record.block_ids == ("blk_38865049064139660", "blk_-6952295868487656571")


def test_parse_line_rejects_garbage():
    assert parse_line("") is None
    assert parse_line("this is not a log line") is None
    assert parse_line("089999 999999 1 INFO a.B: invalid date blk_1") is None


def test_iter_records_skips_bad_lines_and_respects_limit(tmp_path):
    log = tmp_path / "mini.log"
    log.write_text(f"{LINE_RECEIVING}\ngarbage\n{LINE_DELETE}\n{LINE_RECEIVING}\n")

    assert [r.line_no for r in iter_records(log)] == [1, 3, 4]
    assert [r.line_no for r in iter_records(log, limit=3)] == [1, 3]


def test_load_logs_returns_dataframe(tmp_path):
    log = tmp_path / "mini.log"
    log.write_text(f"{LINE_RECEIVING}\n{LINE_DELETE}\n")

    frame = load_logs(log)

    assert list(frame.columns) == [
        "line_no", "timestamp", "pid", "level", "component", "content", "block_ids",
    ]  # fmt: skip
    assert len(frame) == 2
    assert frame["level"].tolist() == ["INFO", "WARN"]


def test_load_labels_maps_to_zero_and_one(tmp_path):
    csv = tmp_path / "anomaly_label.csv"
    csv.write_text("BlockId,Label\nblk_1,Normal\nblk_-2,Anomaly\n")

    labels = load_labels(csv)

    assert labels["block_id"].tolist() == ["blk_1", "blk_-2"]
    assert labels["label"].tolist() == [0, 1]