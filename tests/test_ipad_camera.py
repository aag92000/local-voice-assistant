"""The iPad as the camera: real JPEG frames over the WebSocket into the vision pipeline,
with scene comments spoken back on the iPad. Fake detector and language models."""
import json
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
cv2 = pytest.importorskip("cv2")
from fastapi.testclient import TestClient  # noqa: E402

from test_pipeline import FakeLLM, FakeSTT, FakeTTS, tokens  # noqa: E402
from test_server import energy_vad, pcm  # noqa: E402
from test_vision import det  # noqa: E402
from voice_assistant.config import Config, VisionConfig  # noqa: E402
from voice_assistant.latency import LatencyLogger  # noqa: E402
from voice_assistant.llm import Done  # noqa: E402
from voice_assistant.server import Components, create_app  # noqa: E402
from voice_assistant.vision import RemoteFrameSource, VisionWatcher  # noqa: E402
from voice_assistant.watch import VisionLatencyLogger  # noqa: E402


def jpeg(level):
    ok, buf = cv2.imencode(".jpg", np.full((240, 320, 3), level, np.uint8))
    return buf.tobytes()


class BrightnessDetector:
    """Dark frame: nothing. Grey: one person. Bright: two people."""

    def detect(self, frame):
        v = frame.mean()
        return [] if v < 50 else [det("person")] if v < 150 else [det("person"), det("person", x=50)]


_clients = []


@pytest.fixture(autouse=True)
def _close():
    yield
    while _clients:
        c, w = _clients.pop()
        w.stop()
        c.__exit__(None, None, None)


def make(tmp_path, commentary=True):
    cfg = Config()
    cfg.vad.min_silence_ms = 96
    cfg.server.playback_ack_timeout_s = 2
    cfg.vision = VisionConfig(source="ipad", debounce_s=0.15, min_event_interval_s=0, stale_after_s=1.0,
                              max_fps=0)
    sink = RemoteFrameSource()
    watcher = VisionWatcher(cfg.vision, sink, BrightnessDetector(), verbose=False).start()
    main_llm = FakeLLM(tokens("I can see two people.") + [(0, Done(5, 0.1))])
    comp = Components(
        stt=FakeSTT("what is bristol like"), tts=FakeTTS(), tts_fallback=None,
        make_llm=lambda: main_llm, make_vad=energy_vad,
        context_provider=None, vision=watcher, frame_sink=sink,
        make_commentary_llm=(lambda: FakeLLM(tokens("Someone has joined you.") + [(0, Done(4, 0.1))]))
        if commentary else None,
        vision_logger=VisionLatencyLogger(tmp_path / "v.csv", "fake", 480),
    )
    from voice_assistant.vision import VisionContext

    comp.context_provider = VisionContext(watcher)            # as serve() does
    app = create_app(cfg, comp, LatencyLogger(tmp_path / "lat.csv", "s", "l", "t"), verbose=False)
    client = TestClient(app).__enter__()
    _clients.append((client, watcher))
    return client, sink, watcher, main_llm


def send_frames(ws, level, n, gap=0.03):
    for _ in range(n):
        ws.send_text(json.dumps({"type": "frame"}))
        ws.send_bytes(jpeg(level))
        time.sleep(gap)


def read_until(ws, done, ack=True):
    msgs = []
    while True:
        m = json.loads(ws.receive_text())
        msgs.append(m)
        if m["type"] == "audio":
            ws.receive_bytes()
            if ack:
                ws.send_text(json.dumps({"type": "started", "seq": m["seq"]}))
                ws.send_text(json.dumps({"type": "ended", "seq": m["seq"]}))
        if done(msgs):
            return msgs


def back_to_listening_after(kind):
    return lambda ms: (ms[-1] == {"type": "state", "state": "listening"}
                       and any(x["type"] == kind for x in ms))


# ---------------------------------------------------------------------------- frame source
def test_remote_source_decodes_newest_frame_and_rejects_junk():
    src = RemoteFrameSource()
    assert src.latest()[1] is None
    assert src.push(jpeg(100), 1.0) and src.push(jpeg(200), 2.0)
    seq, frame, t = src.latest()
    assert t == 2.0 and abs(frame.mean() - 200) < 5
    assert not src.push(b"not a jpeg", 3.0)
    src.push(b"\xff\xd8" + b"\x00" * 10, 4.0)                     # starts like a JPEG, but corrupt
    seq2, frame2, t2 = src.latest()
    assert seq2 == seq and t2 == 2.0 and frame2 is frame          # old frame kept, not reported as new
    assert src.frames_rejected == 2


# ---------------------------------------------------------------------------- end to end
def test_ipad_is_told_to_send_camera_frames(tmp_path):
    client, *_ = make(tmp_path)
    with client.websocket_connect("/ws") as ws:
        cfg = json.loads(ws.receive_text())
        assert cfg["type"] == "config" and cfg["camera"] is True and cfg["fps"] == 4
        assert cfg["facing"] == "environment"


def test_scene_change_on_ipad_camera_is_spoken_on_ipad(tmp_path):
    client, sink, watcher, _ = make(tmp_path)
    with client.websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())                                   # config
        assert json.loads(ws.receive_text())["state"] == "listening"
        send_frames(ws, 100, 10)                                        # one person
        send_frames(ws, 200, 12)                                        # two people
        msgs = read_until(ws, back_to_listening_after("commentary"))
    start = next(m for m in msgs if m["type"] == "commentary_start")
    assert start["change"] == "1 more person (2 now)"
    # Template comment (0.3.5): built from the counts, not written by the model.
    assert [m["text"] for m in msgs if m["type"] == "text_chunk"] == ["Another person appeared; two now."]
    audio = [m for m in msgs if m["type"] == "audio"]
    assert len(audio) == 1                                           # its audio follows the text
    assert not audio[0].get("text")                                  # ...without the text again (shown once)
    done = next(m for m in msgs if m["type"] == "commentary")
    assert done["latency"]["e2e_ms"] is not None
    assert sink.frames_received >= 22
    assert "ipad" in (tmp_path / "v.csv").read_text() or "change" in (tmp_path / "v.csv").read_text()


def test_question_uses_what_the_ipad_camera_sees(tmp_path):
    client, sink, watcher, main_llm = make(tmp_path, commentary=False)
    with client.websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())
        json.loads(ws.receive_text())
        send_frames(ws, 200, 6)
        ws.send_text(json.dumps({"type": "text", "text": "What do you see?"}))
        read_until(ws, back_to_listening_after("turn"))
    assert "2 people" in main_llm.last_context


def test_comment_waits_until_the_user_has_finished_speaking(tmp_path):
    client, sink, watcher, _ = make(tmp_path)
    with client.websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())
        json.loads(ws.receive_text())
        send_frames(ws, 100, 8)
        ws.send_bytes(pcm(0.3, 20))                                     # user starts talking...
        send_frames(ws, 200, 12, gap=0.02)                              # ...while the scene changes
        time.sleep(0.3)
        ws.send_bytes(pcm(0.0, 8))                                      # user stops talking
        msgs = read_until(ws, lambda ms: sum(m["type"] in ("turn", "commentary") for m in ms) == 2
                          and ms[-1].get("state") == "listening")
    order = [m["type"] for m in msgs if m["type"] in ("transcript", "commentary_start")]
    assert order == ["transcript", "commentary_start"]                  # answered first, then commented


def test_disconnect_marks_camera_gone(tmp_path):
    client, sink, watcher, _ = make(tmp_path)
    with client.websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())
        send_frames(ws, 100, 3)
        assert sink.connected
    for _ in range(50):
        if not sink.connected:
            break
        time.sleep(0.05)
    assert not sink.connected


def test_frames_ignored_when_ipad_is_not_the_camera(tmp_path):
    cfg = Config()
    comp = Components(stt=FakeSTT("x"), tts=FakeTTS(), tts_fallback=None,
                      make_llm=lambda: FakeLLM([]), make_vad=energy_vad)
    app = create_app(cfg, comp, LatencyLogger(tmp_path / "lat.csv", "s", "l", "t"), verbose=False)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        assert json.loads(ws.receive_text())["camera"] is False
        assert json.loads(ws.receive_text())["state"] == "listening"
        send_frames(ws, 100, 3)                                         # must not be taken as audio
        ws.send_text(json.dumps({"type": "ping", "t": 1}))
        pong = json.loads(ws.receive_text())
        assert pong["type"] == "pong" and pong["t"] == 1 and "s" in pong


# ---------------------------------------------------------------------------- people (0.4.0)
def test_people_are_enrolled_listed_and_deleted_from_the_ipad(tmp_path):
    from test_faces import FakeEngine

    from voice_assistant.faces import FaceGallery, FaceRecognizer, set_known_names

    client, sink, watcher, _ = make(tmp_path, commentary=False)
    watcher.faces = FaceRecognizer(FakeEngine(), FaceGallery(tmp_path / "g.npz"))
    try:
        r = client.post("/faces/enroll?name=dad", content=jpeg(100), headers={"Content-Type": "image/jpeg"}).json()
        assert r["used"] and r["people"] == {"Dad": 1}
        r = client.post("/faces/enroll?name=Dad", content=jpeg(0), headers={"Content-Type": "image/jpeg"}).json()
        assert not r["used"] and "no face" in r["reason"]                  # a photo without a face
        assert client.post("/faces/enroll?name=", content=jpeg(100)).status_code == 400
        assert client.get("/faces").json()["people"] == {"Dad": 1}
        assert (tmp_path / "g.npz").exists()                                # fingerprints only, on the PC
        r = client.delete("/faces/Dad").json()
        assert r["removed"] == 1 and r["people"] == {}
    finally:
        set_known_names([])


def test_people_panel_is_on_the_page(tmp_path):
    client, *_ = make(tmp_path, commentary=False)
    page = client.get("/").text
    assert 'id="facesBtn"' in page and 'accept="image/*" multiple' in page and "toJpeg" in page
