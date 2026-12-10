"""End-to-end tests of the iPad WebSocket protocol, using fake STT / LLM / TTS and a fake client."""
import json
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from test_pipeline import FakeLLM, FakeSTT, FakeTTS, tokens  # noqa: E402
from voice_assistant.config import Config  # noqa: E402
from voice_assistant.latency import LatencyLogger  # noqa: E402
from voice_assistant.llm import Done  # noqa: E402
from voice_assistant.server import Components, FrameAssembler, create_app  # noqa: E402


_open_clients = []


@pytest.fixture(autouse=True)
def _close_clients():
    yield
    while _open_clients:
        _open_clients.pop().__exit__(None, None, None)


def energy_vad():
    return lambda frame: 0.9 if np.abs(frame).mean() > 0.05 else 0.0


def make_client(tmp_path, ack_timeout=2.0, reply="Bristol is lovely today. Shall I tell you more?"):
    cfg = Config()
    cfg.vad.min_silence_ms = 96
    cfg.server.playback_ack_timeout_s = ack_timeout
    cfg.llm.first_token_soft_timeout_s = 1.0
    cfg.llm.first_token_hard_timeout_s = 2.0
    comp = Components(
        stt=FakeSTT("what is bristol like"),
        tts=FakeTTS(),
        tts_fallback=None,
        make_llm=lambda: FakeLLM(tokens(reply) + [(0, Done(10, 0.2))]),
        make_vad=energy_vad,
    )
    logger = LatencyLogger(tmp_path / "lat.csv", "fake-stt", "fake-llm", "fake-tts")
    app = create_app(cfg, comp, logger, verbose=False)
    # Entering the client runs the app on ONE event loop for all connections, as uvicorn does.
    client = TestClient(app).__enter__()
    _open_clients.append(client)
    return client, tmp_path / "lat.csv"


def hello(ws):
    """Read the server's greeting: camera settings, then the first 'listening' state."""
    assert json.loads(ws.receive_text())["type"] == "config"
    return json.loads(ws.receive_text())


def run_turn(ws, ack=True):
    """Act like the iPad until the turn completes. Returns all JSON messages received."""
    msgs = []
    while True:
        m = json.loads(ws.receive_text())
        msgs.append(m)
        if m["type"] == "audio":
            # Like the iPad page: a status message may arrive between the header and its WAV bytes.
            while True:
                raw = ws.receive()
                if raw.get("bytes") is not None:
                    wav = raw["bytes"]
                    break
                msgs.append(json.loads(raw["text"]))
            assert wav[:4] == b"RIFF"
            if ack:
                ws.send_text(json.dumps({"type": "started", "seq": m["seq"]}))
                ws.send_text(json.dumps({"type": "ended", "seq": m["seq"]}))
        if m["type"] == "state" and m["state"] == "listening" and any(x["type"] == "turn" for x in msgs):
            return msgs


def pcm(level, frames):
    return (np.full(512 * frames, level, dtype=np.float32) * 32767).astype("<i2").tobytes()


def test_page_is_served(tmp_path):
    client, _ = make_client(tmp_path)
    r = client.get("/")
    assert r.status_code == 200 and "AudioWorkletProcessor" in r.text


def test_typed_question_round_trip(tmp_path):
    client, csv_path = make_client(tmp_path)
    with client.websocket_connect("/ws") as ws:
        assert hello(ws) == {"type": "state", "state": "listening"}
        ws.send_text(json.dumps({"type": "text", "text": "hello"}))
        msgs = run_turn(ws)
    audio = [m for m in msgs if m["type"] == "audio"]
    chunks = [m for m in msgs if m["type"] == "text_chunk"]
    assert [c["text"] for c in chunks] == ["Bristol is lovely today.", "Shall I tell you more?"]
    assert [c["seq"] for c in chunks] == [0, 1] and {"type": "text_end", "id": chunks[0]["id"]} in msgs
    assert len(audio) == 2 and all(a["text"] == "" for a in audio)    # answer text is not sent twice
    turn = next(m for m in msgs if m["type"] == "turn")
    assert turn["reply"] == "Bristol is lovely today. Shall I tell you more?"
    assert turn["latency"]["e2e_answer_ms"] is not None
    assert turn["events"] == []
    assert "ipad" in csv_path.read_text()


def test_spoken_question_uses_server_side_vad(tmp_path):
    client, _ = make_client(tmp_path)
    with client.websocket_connect("/ws") as ws:
        hello(ws)                                           # listening
        ws.send_bytes(pcm(0.0, 4))                          # silence
        # Speech arrives in odd-sized chunks, as a real network would deliver it.
        speech = pcm(0.3, 12)
        for i in range(0, len(speech), 700):
            ws.send_bytes(speech[i:i + 700])
        ws.send_bytes(pcm(0.0, 6))                          # trailing silence ends the utterance
        msgs = run_turn(ws)
    types = [m["type"] for m in msgs]
    assert types[0] == "vad"
    assert {"type": "transcript", "text": "what is bristol like"} in msgs
    assert "turn" in types


def test_rtt_is_recorded(tmp_path):
    client, _ = make_client(tmp_path)
    with client.websocket_connect("/ws") as ws:
        hello(ws)
        ws.send_text(json.dumps({"type": "ping", "t": 123.0}))
        pong = json.loads(ws.receive_text())
        assert pong["type"] == "pong" and pong["t"] == 123.0 and pong["s"] > 0
        ws.send_text(json.dumps({"type": "rtt", "ms": 42.5}))
        ws.send_text(json.dumps({"type": "text", "text": "hi"}))
        turn = next(m for m in run_turn(ws) if m["type"] == "turn")
    assert turn["latency"]["net_rtt_ms"] == 42.5


def test_client_that_never_plays_audio_does_not_hang_server(tmp_path):
    client, _ = make_client(tmp_path, ack_timeout=0.3)
    with client.websocket_connect("/ws") as ws:
        hello(ws)
        ws.send_text(json.dumps({"type": "text", "text": "hi"}))
        msgs = run_turn(ws, ack=False)
    turn = next(m for m in msgs if m["type"] == "turn")
    assert "playback_error" in turn["events"]


def test_new_device_takes_over_old_session(tmp_path):
    client, _ = make_client(tmp_path)
    with client.websocket_connect("/ws") as ws1:
        hello(ws1)
        with client.websocket_connect("/ws") as ws2:
            m = json.loads(ws1.receive_text())
            assert m["type"] == "error" and m["takeover"] is True
            assert hello(ws2)["state"] == "listening"
            ws2.send_text(json.dumps({"type": "text", "text": "hi"}))
            assert any(x["type"] == "turn" for x in run_turn(ws2))


def test_frame_assembler_rechunks():
    fa = FrameAssembler()
    data = pcm(0.5, 3)
    out = fa.add(data[:1000]) + fa.add(data[1000:2500]) + fa.add(data[2500:])
    assert len(out) == 3 and all(f.shape == (512,) for f in out)
    assert abs(out[0][0] - 0.5) < 1e-3


def test_device_can_reconnect_after_disconnect(tmp_path):
    client, _ = make_client(tmp_path)
    for _ in range(2):
        with client.websocket_connect("/ws") as ws:
            assert hello(ws)["state"] == "listening"
            ws.send_text(json.dumps({"type": "text", "text": "hi"}))
            run_turn(ws)
    for _ in range(50):                      # the server notices the disconnect asynchronously
        if client.get("/health").json()["busy"] is False:
            break
        time.sleep(0.05)
    assert client.get("/health").json()["busy"] is False
