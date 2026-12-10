"""The four bottleneck fixes of 0.2.0, and the before/after comparison tooling."""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from test_pipeline import FakeLLM, make, tokens
from test_vision import FakeDetector, ScriptedSource, vcfg
from voice_assistant.config import Config, load_config
from voice_assistant.latency import LatencyLogger, TurnTimer, build_label
from voice_assistant.llm import Done
from voice_assistant.pipeline import BusyFlag
from voice_assistant.vision import SceneEvent, VisionWatcher
from voice_assistant.watch import VisionLatencyLogger, commentary_llm_config, is_no_change, merge_events

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ fix 1: merge queued comments
def test_changes_that_cancel_out_are_not_spoken():
    a = SceneEvent("change", {"cup": 1}, {}, 1.0, 2.0)
    b = SceneEvent("change", {}, {"cup": 1}, 3.0, 4.0)
    assert is_no_change(merge_events(a, b))


def test_ipad_session_merges_comments_that_queue_up(tmp_path):
    pytest.importorskip("fastapi")
    from test_ipad_camera import make as make_ipad

    client, sink, watcher, _ = make_ipad(tmp_path)
    with client.websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())
        json.loads(ws.receive_text())
        now = time.perf_counter()
        watcher.events.put(SceneEvent("change", {}, {"cup": 1}, now, now))
        comments, held = [], None
        while True:
            m = json.loads(ws.receive_text())
            if m["type"] == "commentary_start":
                comments.append(m["change"])
                if len(comments) == 1:          # while the first comment plays, three more changes arrive
                    for before, after in (({"cup": 1}, {"cup": 2}), ({"cup": 2}, {"cup": 3}),
                                          ({"cup": 3}, {"cup": 3, "book": 1})):
                        watcher.events.put(SceneEvent("change", before, after, now, now))
                    time.sleep(0.3)
            if m["type"] == "audio":
                held = m
                ws.receive_bytes()
                ws.send_text(json.dumps({"type": "started", "seq": m["seq"]}))
                ws.send_text(json.dumps({"type": "ended", "seq": m["seq"]}))
            if m["type"] == "commentary" and len(comments) == 2:
                break
    assert comments == ["1 cup appeared (1 now)", "1 book appeared (1 now); 2 more cups (3 now)"]
    assert held is not None
    rows = list(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))
    assert len(rows) == 2 and "coalesced_2" in rows[1]["events"]


# ------------------------------------------------------------------ fix 2: slow YOLO while busy
def test_detection_slows_while_assistant_is_busy():
    cfg = vcfg(busy_fps=2)
    busy = BusyFlag()
    w = VisionWatcher(cfg, ScriptedSource([1] * 400, period=0.005), FakeDetector(), verbose=False)
    w.busy = busy
    w.start()
    time.sleep(0.3)
    free = w.frames_processed
    with busy.hold():
        start = w.frames_processed
        time.sleep(0.6)
        during = w.frames_processed - start
        assert w.stats()["slowed_for_answer"] is True
    w.stop()
    assert free >= 20 and during <= 3          # ~2 fps while busy, much faster otherwise


def test_answering_and_transcribing_set_the_busy_flag():
    seen = {}

    class Watching(FakeLLM):
        def stream(self, user_text, cancel, context=None):
            seen["respond"] = a.busy.busy
            return super().stream(user_text, cancel, context)

    a, tts, timer = make()
    a.llm = Watching(tokens("Fine thanks.") + [(0, Done())])

    class STT:
        def transcribe(self, audio):
            seen["stt"] = a.busy.busy
            return "hello"

    a.stt = STT()
    import numpy as np

    a.transcribe(np.zeros(1600, np.float32), timer)
    a.respond("q", timer)
    assert seen == {"stt": True, "respond": True} and a.busy.busy is False


# ------------------------------------------------------------------ fixes 3 and 4: defaults
def test_new_defaults():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.stt.model == "base.en" and Config().stt.model == "base.en"
    assert cfg.vision.busy_fps == 1
    c = commentary_llm_config(cfg)
    assert c.num_predict == 24 and "12 words" in c.system_prompt


# ------------------------------------------------------------------ tracking and comparison
def test_build_label_is_logged(tmp_path):
    label = build_label(load_config(ROOT / "config.yaml"))
    assert label.startswith("0.4.4") and "llm=llama3.2:3b ctx=2048" in label and "stt=base.en" in label
    LatencyLogger(tmp_path / "l.csv", "s", "l", "t", build=label).write(TurnTimer(turn=1))
    VisionLatencyLogger(str(tmp_path / "v.csv"), "m", 480, build=label).write(
        SceneEvent("camera_lost", {}, {}, 0, 0), TurnTimer(turn=1), 0)
    for f in ("l.csv", "v.csv"):
        assert next(csv.DictReader((tmp_path / f).open(encoding="utf-8")))["build"] == label


def test_compare_runs_against_baseline(tmp_path):
    pytest.importorskip("pandas")
    logs = tmp_path / "logs"
    logs.mkdir()
    from voice_assistant.watch import VISION_COLUMNS

    with (logs / "vision_latency.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=VISION_COLUMNS)
        w.writeheader()
        for _ in range(3):
            w.writerow({"build": "0.2.0+test", "event": "change", "confirm_ms": 1000, "detect_ms": 60,
                        "frame_to_yolo_ms": 30, "context_to_first_token_ms": 2000, "tts_ttfa_ms": 800,
                        "e2e_text_ms": 4200, "e2e_ms": 5000})
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_runs.py"), "--logs", str(logs),
                          "--baseline", str(ROOT / "docs" / "perf" / "baseline-2026-12-08.json")],
                         capture_output=True, text=True, cwd=ROOT).stdout
    total = next(line for line in out.splitlines() if line.startswith("total"))
    assert "11.98" in total and "5.00 (-58%)" in total          # baseline vs this run
    queue = next(line for line in out.splitlines() if line.startswith("queue_and_sentence"))
    assert "6.22" in queue and "1.20" in queue
