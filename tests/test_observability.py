"""The added metrics: frame -> YOLO timing (with iPad clock sync), YOLO time, camera context ->
answer, and answer -> text on screen."""
import json
import time

import numpy as np
import pytest

from test_pipeline import FakeLLM, FakeSpeaker, FakeTTS, make, tokens
from test_vision import FakeDetector, ScriptedSource, vcfg
from voice_assistant.config import Config
from voice_assistant.latency import TurnTimer, console_text_printer
from voice_assistant.llm import Done
from voice_assistant.pipeline import Assistant
from voice_assistant.vision import FrameTiming, RemoteFrameSource, VisionContext, VisionWatcher


# ------------------------------------------------------------------ frame timing
def test_frame_timing_breakdown():
    t = FrameTiming(captured=10.000, arrived=10.060, yolo_start=10.085, yolo_end=10.125, decode_ms=4)
    assert t.as_dict() == {"uplink_ms": 60.0, "wait_ms": 25.0, "frame_to_yolo_ms": 85.0,
                           "yolo_ms": 40.0, "decode_ms": 4.0, "frame_to_result_ms": 125.0}


def test_watcher_stats_percentiles_and_fps():
    w = VisionWatcher(vcfg(), ScriptedSource([1] * 40, period=0.02), FakeDetector(), verbose=False).start()
    time.sleep(0.6)
    st = w.stats()
    w.stop()
    assert st["camera"] == "ok" and st["frames_processed"] >= 10
    assert st["uplink_ms"]["p50"] == 0.0                         # local source: no network trip
    assert st["yolo_ms"]["p95"] >= st["yolo_ms"]["p50"] >= 0
    assert st["detect_fps"] and st["detect_fps"] > 5
    assert set(st["last"]) == set(FrameTiming.KEYS)


def test_remote_source_records_arrival_and_decode_time():
    cv2 = pytest.importorskip("cv2")
    src = RemoteFrameSource()
    jpeg = cv2.imencode(".jpg", np.full((240, 320, 3), 90, np.uint8))[1].tobytes()
    src.push(jpeg, frame_time=5.0, arrival_time=5.07)
    src.latest()
    assert src.last_arrival == 5.07 and src.last_decode_ms > 0


def test_capture_time_never_after_arrival():
    cv2 = pytest.importorskip("cv2")
    src = RemoteFrameSource()
    jpeg = cv2.imencode(".jpg", np.zeros((24, 32, 3), np.uint8))[1].tobytes()
    src.push(jpeg, frame_time=9.0, arrival_time=8.9)            # clock estimate slightly off
    assert src.latest()[2] == 8.9


def test_event_carries_the_timing_of_its_frame():
    w = VisionWatcher(vcfg(), ScriptedSource([1] * 10 + [2] * 20), FakeDetector(), verbose=False).start()
    ev = w.events.get(timeout=3)
    w.stop()
    assert set(ev.frame) == set(FrameTiming.KEYS)


# ------------------------------------------------------------------ context -> answer
def test_context_age_and_context_to_answer_are_measured():
    w = VisionWatcher(vcfg(), ScriptedSource([2] * 100), FakeDetector(), verbose=False).start()
    for _ in range(100):
        if w.snapshot():
            break
        time.sleep(0.01)
    a, tts, timer = make(tokens("I can see two people.") + [(0, Done(5, 0.1))])
    a.context_provider = VisionContext(w)
    a.respond("What do you see?", timer)
    w.stop()
    s = timer.summary()
    assert s["context_age_ms"] is not None and 0 <= s["context_age_ms"] < 1000
    assert 0 <= s["context_to_first_token_ms"] <= s["context_to_reply_ms"]


# ------------------------------------------------------------------ text on screen
def test_console_shows_each_sentence_as_soon_as_ready(capsys):
    a, tts, timer = make(tokens("First part is here. Second part follows.") + [(0.2, Done())])
    a.on_text = console_text_printer()
    a.respond("q", timer)
    out = capsys.readouterr().out
    assert out == "Assistant: First part is here. Second part follows.\n"
    s = timer.summary()
    assert s["text_display_ms"] is not None and s["text_display_ms"] < 50
    assert s["reply_display_ms"] is not None
    assert timer.get("text_shown") < timer.get("llm_done")        # shown before the model finished


def test_only_fallback_phrases_send_text_with_audio():
    seen = []

    class Recorder(FakeSpeaker):
        def play(self, audio, sr, on_start=None, text=""):
            seen.append(text)
            super().play(audio, sr, on_start, text)

    cfg = Config()
    cfg.llm.first_token_soft_timeout_s = 0.1
    cfg.llm.first_token_hard_timeout_s = 2
    words = tokens("A slow but fine answer.")
    script = [(0.25, words[0][1])] + words[1:] + [(0, Done())]     # first token after the filler
    a = Assistant(cfg, None, FakeLLM(script),
                  FakeTTS(), None, Recorder(), verbose=False)
    a.on_text = lambda s, t: None
    timer = TurnTimer(turn=1)
    timer.mark("speech_end")
    a.respond("q", timer)
    assert seen[0] == cfg.fallback_phrases.filler and all(t == "" for t in seen[1:])


# ------------------------------------------------------------------ iPad end to end
def test_ipad_clock_sync_measures_wifi_uplink_and_text_display(tmp_path):
    pytest.importorskip("fastapi")
    cv2 = pytest.importorskip("cv2")
    from test_ipad_camera import make as make_ipad, back_to_listening_after

    client, sink, watcher, main_llm = make_ipad(tmp_path, commentary=False)
    ipad_clock = lambda: time.perf_counter() * 1000 - 5000.0    # the iPad's clock is 5 s behind  # noqa: E731
    jpeg = cv2.imencode(".jpg", np.full((240, 320, 3), 200, np.uint8))[1].tobytes()
    with client.websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())
        json.loads(ws.receive_text())
        best = None
        for _ in range(3):                                          # what the page does on connect
            t = ipad_clock()
            ws.send_text(json.dumps({"type": "ping", "t": t}))
            pong = json.loads(ws.receive_text())
            rtt = ipad_clock() - pong["t"]
            sample = (rtt, pong["s"] - (pong["t"] + rtt / 2))
            best = sample if best is None or sample[0] < best[0] else best
            ws.send_text(json.dumps({"type": "rtt", "ms": rtt, "offset": best[1]}))
        assert abs(best[1] - 5000) < 20                             # offset found within 20 ms
        for _ in range(6):                                          # frames captured 80 ms before sending
            ws.send_text(json.dumps({"type": "frame", "t": ipad_clock() - 80}))
            ws.send_bytes(jpeg)
            time.sleep(0.05)
        time.sleep(0.2)
        uplink = watcher.stats()["last"]["uplink_ms"]
        assert 60 < uplink < 120                                    # ~80 ms "Wi-Fi" measured correctly

        metrics = client.get("/metrics").json()
        assert abs(metrics["network"]["clock_offset_ms"] - 5000) < 20
        assert metrics["vision"]["frame_to_yolo_ms"]["p50"] >= uplink - 40

        ws.send_text(json.dumps({"type": "text", "text": "What do you see?"}))
        msgs = []
        while True:
            m = json.loads(ws.receive_text())
            msgs.append(m)
            if m["type"] == "text_chunk":
                ws.send_text(json.dumps({"type": "shown", "id": m["id"], "seq": m["seq"], "t": ipad_clock()}))
            if m["type"] == "text_end":
                ws.send_text(json.dumps({"type": "shown", "id": m["id"], "final": True, "t": ipad_clock()}))
            if m["type"] == "audio":
                ws.receive_bytes()
                ws.send_text(json.dumps({"type": "started", "seq": m["seq"]}))
                ws.send_text(json.dumps({"type": "ended", "seq": m["seq"]}))
            if back_to_listening_after("turn")(msgs):
                break
    lat = next(m for m in msgs if m["type"] == "turn")["latency"]
    assert lat["text_display_ms"] is not None and 0 <= lat["text_display_ms"] < 500
    assert lat["reply_display_ms"] is not None and lat["e2e_text_ms"] is not None
    assert lat["context_age_ms"] is not None and lat["context_to_first_token_ms"] is not None


def test_live_vision_stats_are_pushed_to_the_page(tmp_path):
    pytest.importorskip("fastapi")
    from test_ipad_camera import make as make_ipad, send_frames

    client, sink, watcher, _ = make_ipad(tmp_path, commentary=False)
    watcher.cfg.stale_after_s = 10            # the test stops sending frames before the 2 s push
    with client.websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())
        json.loads(ws.receive_text())
        send_frames(ws, 100, 5)
        deadline = time.time() + 5
        while time.time() < deadline:
            m = json.loads(ws.receive_text())
            if m["type"] == "vision_stats":
                break
    assert m["camera"] == "ok" and "yolo_ms" in m and "frame_to_yolo_ms" in m
