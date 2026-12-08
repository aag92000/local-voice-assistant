"""Log files locked by another program (Excel on Windows) must never crash the assistant."""
import csv
from pathlib import Path

from voice_assistant.latency import CsvLog, LatencyLogger, TurnTimer
from voice_assistant.watch import VISION_COLUMNS, VisionLatencyLogger


def rows(path):
    return list(csv.reader(Path(path).open(encoding="utf-8")))


def test_old_columns_are_set_aside(tmp_path):
    p = tmp_path / "v.csv"
    p.write_text("timestamp,old_column\n1,2\n")
    log = CsvLog(p, ["a", "b"])
    assert log.path == p and rows(p) == [["a", "b"]]
    assert len(list(tmp_path.glob("v_old_*.csv"))) == 1


def test_locked_file_at_start_up_uses_a_new_file(tmp_path, monkeypatch, capsys):
    p = tmp_path / "vision_latency.csv"
    p.write_text("timestamp,old_column\n")

    def locked(self, target):
        raise PermissionError(32, "The process cannot access the file because it is being used by another process")

    monkeypatch.setattr(Path, "rename", locked)
    logger = VisionLatencyLogger(str(p), "yolo26n.pt", 480)          # used to crash here
    assert logger.path != p and logger.path.name.startswith("vision_latency_")
    assert rows(logger.path)[0] == VISION_COLUMNS
    assert "locked" in capsys.readouterr().out


def test_file_locked_while_running_keeps_every_row(tmp_path, monkeypatch, capsys):
    p = tmp_path / "latency.csv"
    logger = LatencyLogger(p, "s", "l", "t")
    t = TurnTimer(turn=1)
    t.mark("speech_end", 0.0)
    logger.write(t)

    real_open = Path.open

    def excel_has_it(self, mode="r", *a, **k):
        if self == p and "a" in mode:
            raise PermissionError(13, "Permission denied")
        return real_open(self, mode, *a, **k)

    monkeypatch.setattr(Path, "open", excel_has_it)
    t2 = TurnTimer(turn=2)
    t2.mark("speech_end", 0.0)
    logger.write(t2)                                                  # used to crash the turn
    logger.write(t2)
    assert logger.path != p
    assert len(rows(p)) == 2                                          # header + turn 1
    assert len(rows(logger.path)) == 3                                # header + turn 2 twice
    assert capsys.readouterr().out.count("[log]") == 1                # warned once
