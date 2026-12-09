"""Phase 4: use an iPad (or any browser) as the microphone and speaker.

    python -m voice_assistant --serve

The iPad opens https://<your-pc>:8443 in Safari. Its microphone audio streams to the
PC over a WebSocket; all processing (VAD, Whisper, Ollama, Piper) stays on the PC;
the spoken reply streams back sentence by sentence and plays on the iPad.

WebSocket protocol
------------------
iPad -> PC
    binary                      16 kHz mono int16 PCM microphone audio (any chunk size)
    {"type": "started", "seq"}  clip `seq` has started playing on the iPad
    {"type": "ended",   "seq"}  clip `seq` has finished playing
    {"type": "ping", "t"}       answered with {"type": "pong", "t", "s"} (s = PC clock, ms)
    {"type": "rtt", "ms", "offset"}   round trip, and PC-minus-iPad clock offset (ms), measured by the iPad
    {"type": "shown", "id", "seq" | "final", "t"}   reply text appeared on screen at iPad time t
    {"type": "text", "text"}    a typed question (no microphone needed)
    {"type": "frame", "t"}      followed by one binary JPEG camera frame captured at iPad time t
PC -> iPad
    {"type": "state", "state"}  listening | thinking   (the iPad shows "speaking" while it plays audio)
    {"type": "vad", "speech"}   speech detected
    {"type": "audio", "seq", "text", "duration"}  followed by one binary WAV message
    {"type": "transcript", "text"}
    {"type": "turn", "transcript", "reply", "latency", "events"}
    {"type": "error", "message"}
    {"type": "config", "camera", "fps", "width", "quality", "facing"}   sent on connect
    {"type": "commentary_start", "change"} / {"type": "commentary", "text", "latency"}
    {"type": "text_chunk", "id", "seq", "text"} / {"type": "text_end", "id"}   reply text as it is ready
    {"type": "vision_stats", ...}   live camera/YOLO metrics every 2 s

The pipeline is the same one used locally. Only the "speaker" differs: RemoteSpeaker
sends each clip to the iPad and reports back when it really started playing, so the
latency budget measures what the user hears, network included.
"""

import asyncio
import io
import ipaddress
import json
import queue
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .audio_io import UtteranceCollector
from .config import Config
from .latency import LatencyLogger, TurnTimer, build_label
from .pipeline import Assistant, BusyFlag
from .vad import FRAME_SAMPLES

WEB_DIR = Path(__file__).parent / "web"


# --------------------------------------------------------------------------- audio helpers
def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0), sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class FrameAssembler:
    """Re-chunks arbitrary-length int16 byte messages into 512-sample float32 frames."""

    def __init__(self):
        self._buf = np.zeros(0, dtype=np.float32)

    def add(self, data: bytes) -> List[np.ndarray]:
        if len(data) % 2:
            data = data[:-1]
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf, samples])
        n = len(self._buf) // FRAME_SAMPLES
        frames = [self._buf[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES] for i in range(n)]
        self._buf = self._buf[n * FRAME_SAMPLES:]
        return frames


# --------------------------------------------------------------------------- remote speaker
class ClientGone(ConnectionError):
    pass


class RemoteSpeaker:
    """Sends clips to the iPad. play() returns once the clip has *started* playing there,
    so the next sentence is already queued on the iPad while this one plays (no gaps)."""

    def __init__(self, send_json: Callable[[dict], None], send_bytes: Callable[[bytes], None],
                 ack_timeout_s: float = 5.0):
        self.send_json = send_json
        self.send_bytes = send_bytes
        self.ack_timeout_s = ack_timeout_s
        self._lock = threading.Lock()
        self._seq = 0
        self._acks: Dict[int, Tuple[threading.Event, threading.Event]] = {}
        self._last: Optional[Tuple[int, float]] = None     # (seq, duration) of the last clip sent
        self.closed = threading.Event()

    def play(self, audio: np.ndarray, sample_rate: int, on_start=None, text: str = "") -> None:
        if self.closed.is_set():
            raise ClientGone("iPad disconnected")
        if audio.size == 0:
            if on_start:
                on_start()
            return
        with self._lock:
            self._seq += 1
            seq = self._seq
            started, ended = threading.Event(), threading.Event()
            self._acks[seq] = (started, ended)
            prev_duration = self._last[1] if self._last else 0.0
            duration = len(audio) / sample_rate
            self._last = (seq, duration)
        self.send_json({"type": "audio", "seq": seq, "text": text, "duration": round(duration, 3)})
        self.send_bytes(wav_bytes(audio, sample_rate))
        # The iPad plays clips in order, so this one may wait for the previous clip to finish.
        if not started.wait(self.ack_timeout_s + prev_duration) or self.closed.is_set():
            if self.closed.is_set():
                raise ClientGone("iPad disconnected")
            raise TimeoutError(f"iPad did not start playing clip {seq}")
        if on_start:
            on_start()

    def on_client_event(self, kind: str, seq: int) -> None:
        with self._lock:
            ev = self._acks.get(seq)
        if not ev:
            return
        if kind == "started":
            ev[0].set()
        elif kind == "ended":
            ev[0].set()
            ev[1].set()
            with self._lock:
                self._acks.pop(seq, None)

    def wait_idle(self) -> None:
        """Block until the last clip has finished playing on the iPad (avoids hearing itself)."""
        with self._lock:
            last = self._last
            ev = self._acks.get(last[0]) if last else None
        if ev:
            ev[1].wait(last[1] + self.ack_timeout_s)

    def stop(self) -> None:
        try:
            self.send_json({"type": "stop"})
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        self.closed.set()
        with self._lock:
            for started, ended in self._acks.values():
                started.set()
                ended.set()


# --------------------------------------------------------------------------- session
@dataclass
class Components:
    """Models loaded once at start-up and shared by sessions (one session at a time)."""
    stt: object
    tts: object
    tts_fallback: object
    make_llm: Callable[[], object]
    make_vad: Callable[[], Callable[[np.ndarray], float]]
    context_provider: Optional[Callable[[], str]] = None     # e.g. the webcam view (Phase 5)
    vision: object = None                                    # VisionWatcher, when the camera is on
    frame_sink: object = None                                # RemoteFrameSource, when the iPad is the camera
    make_commentary_llm: Optional[Callable[[], object]] = None   # set = speak when the scene changes
    busy: object = None                                      # BusyFlag shared by all assistants and the camera
    vision_logger: object = None


class Session:
    def __init__(self, cfg: Config, comp: Components, send_json, send_bytes, logger: LatencyLogger,
                 verbose: bool = True):
        self.cfg = cfg
        self.send_json = send_json
        self.logger = logger
        self.verbose = verbose
        self.inbox: "queue.Queue" = queue.Queue()     # float32 frames or ("text", str)
        self.closed = threading.Event()
        self.rtt_ms: Optional[float] = None
        self.clock_offset_ms: Optional[float] = None     # PC clock minus iPad clock
        self._text_timers: dict = {}                      # reply id -> TurnTimer, for "shown" acks
        self._text_seq: dict = {}
        self.last_turn: Optional[dict] = None
        self.speaker = RemoteSpeaker(send_json, send_bytes, cfg.server.playback_ack_timeout_s)
        self.assistant = Assistant(cfg, comp.stt, comp.make_llm(), comp.tts, comp.tts_fallback,
                                   self.speaker, verbose=verbose)
        self.assistant.context_provider = comp.context_provider
        if comp.busy is not None:
            self.assistant.busy = comp.busy
        self.assistant.on_text = self._send_text
        self.collector = UtteranceCollector(cfg.vad, cfg.audio.sample_rate, vad=comp.make_vad())
        self.listening = False
        self.turn = 0
        self.taken_over = False
        # Phase 5: spoken comments when the camera scene changes (narrator model, no memory)
        self.vision = comp.vision
        self.vision_logger = comp.vision_logger
        self.commentary = None
        if comp.make_commentary_llm is not None and comp.vision is not None:
            self.commentary = Assistant(cfg, None, comp.make_commentary_llm(), comp.tts,
                                        comp.tts_fallback, self.speaker, verbose=verbose)
            self.commentary.on_text = self._send_text
            if comp.busy is not None:
                self.commentary.busy = comp.busy
        self.pending_event = None
        self.pending_merged = 0
        self.events_handled = 0

    # called from the WebSocket (event loop) side -------------------------------------
    def on_audio(self, frames: List[np.ndarray]) -> None:
        if self.listening:
            for f in frames:
                self.inbox.put(f)

    def on_text(self, text: str) -> None:
        self.inbox.put(("text", text))

    # ---- clocks and on-screen text ----------------------------------------------------
    def client_to_server(self, t_client_ms) -> Optional[float]:
        """An iPad timestamp (its performance.now(), ms) in this PC's perf_counter seconds."""
        if t_client_ms is None or self.clock_offset_ms is None:
            return None
        return (float(t_client_ms) + self.clock_offset_ms) / 1000.0

    def _send_text(self, sentence, timer) -> None:
        """Assistant.on_text hook: put reply text on the iPad as soon as each sentence is ready."""
        rid = f"{timer.mode}-{timer.turn}"
        if sentence is None:
            self.send_json({"type": "text_end", "id": rid})
            return
        seq = self._text_seq.get(rid, 0)
        self._text_seq[rid] = seq + 1
        self._text_timers[rid] = timer
        if len(self._text_timers) > 20:
            oldest = next(iter(self._text_timers))
            self._text_timers.pop(oldest, None)
            self._text_seq.pop(oldest, None)
        self.send_json({"type": "text_chunk", "id": rid, "seq": seq, "text": sentence})

    def on_shown(self, data: dict) -> None:
        """The page reports when text appeared. Converted to PC time with the clock offset;
        without one yet, estimated as arrival minus half the round trip."""
        timer = self._text_timers.get(str(data.get("id")))
        if timer is None:
            return
        when = self.client_to_server(data.get("t"))
        if when is None:
            when = time.perf_counter() - (self.rtt_ms or 0) / 2000
        if data.get("final"):
            timer.mark("reply_shown", when=when)
        elif data.get("seq") == 0:
            timer.mark("text_shown", when=when)

    def on_event(self, event) -> None:
        if self.commentary is not None:
            self.inbox.put(("event", event))

    def close(self) -> None:
        self.closed.set()
        self.speaker.close()

    # session thread --------------------------------------------------------------------
    def _set_state(self, state: str) -> None:
        self.listening = state == "listening"
        self.send_json({"type": "state", "state": state})

    def run(self) -> None:
        try:
            self._set_state("listening")
            while not self.closed.is_set():
                try:
                    item = self.inbox.get(timeout=0.25)
                except queue.Empty:
                    continue
                if isinstance(item, tuple):
                    if item[0] == "text":
                        self._turn(text=item[1], speech_end=time.perf_counter())
                    elif item[0] == "event":
                        self._queue_event(item[1])
                    continue
                utt = self.collector.push(
                    item, on_speech_start=lambda: self.send_json({"type": "vad", "speech": True}))
                if utt is not None:
                    self._turn(audio=utt.audio, speech_end=utt.speech_end)
                if self.pending_event is not None and not self.collector.in_speech:
                    self._event()
        except ClientGone:
            pass
        except Exception as exc:  # noqa: BLE001
            if not self.closed.is_set():
                self._log(f"[server] session error: {exc!r}")
                try:
                    self.send_json({"type": "error", "message": str(exc)})
                except Exception:  # noqa: BLE001
                    pass

    # ---- scene commentary -----------------------------------------------------------
    def _queue_event(self, event) -> None:
        from .watch import merge_events

        self.pending_event = event if self.pending_event is None else merge_events(self.pending_event, event)
        self._merge_waiting_events()
        if not self.collector.in_speech:       # never talk over someone who is mid-sentence
            self._event()

    def _merge_waiting_events(self) -> None:
        """Changes that arrived while the assistant was busy are merged into the pending one, so
        it makes one up-to-date comment instead of working through a backlog of stale ones.
        Microphone audio and typed questions keep their place in the queue."""
        from .watch import merge_events

        keep = []
        while True:
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, tuple) and item[0] == "event":
                self.pending_event = merge_events(self.pending_event, item[1])
                self.pending_merged += 1
            else:
                keep.append(item)
        for item in keep:
            self.inbox.put(item)

    def _event(self) -> None:
        from .watch import handle_event

        from .watch import is_no_change

        event, self.pending_event = self.pending_event, None
        merged, self.pending_merged = self.pending_merged, 0
        if is_no_change(event):                 # queued changes cancelled each other out
            return
        self.listening = False
        self.events_handled += 1
        self._set_state("thinking")
        self.send_json({"type": "commentary_start", "change": event.describe()})
        snap = self.vision.snapshot()
        row = handle_event(event, self.vision.describe(), self.commentary, self.vision_logger,
                           self.events_handled, getattr(self.vision, "fps", 0.0), mode="ipad-vision",
                           verbose=self.verbose, frame_time=snap.frame_time if snap else None,
                           skipped=merged)
        self.speaker.wait_idle()
        if self.closed.is_set():
            raise ClientGone()
        latency = {k: row.get(k) for k in ("uplink_ms", "wait_ms", "frame_to_yolo_ms", "detect_ms",
                                           "detect_fps", "confirm_ms", "context_to_first_token_ms",
                                           "llm_ttft_ms", "text_display_ms", "e2e_text_ms", "e2e_ms")}
        self.last_turn = {"commentary": latency}
        self.send_json({"type": "commentary", "text": row.get("reply", ""), "change": event.describe(),
                        "latency": latency})
        self._resume_listening()

    def _resume_listening(self) -> None:
        """Drop microphone audio captured while we were busy (it may hold our own voice),
        keep typed questions and scene events, then listen again."""
        keep = []
        while True:
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, tuple):
                keep.append(item)
        for item in keep:
            self.inbox.put(item)
        self.collector.reset()
        self._set_state("listening")

    def _turn(self, speech_end: float, audio: Optional[np.ndarray] = None, text: Optional[str] = None):
        self.listening = False
        self.turn += 1
        timer = TurnTimer(turn=self.turn, mode="ipad")
        timer.net_rtt_ms = self.rtt_ms
        timer.mark("speech_end", when=speech_end)
        self._set_state("thinking")
        if text is not None:
            timer.mark("stt_done", when=speech_end)
            timer.transcript = text.strip()
            user_text: Optional[str] = timer.transcript or None
        else:
            user_text = self.assistant.transcribe(audio, timer)
        if self.closed.is_set():
            raise ClientGone()
        reply = ""
        if user_text:
            self.send_json({"type": "transcript", "text": user_text})
            # The iPad shows "Speaking" itself while it has audio playing.
            reply = self.assistant.respond(user_text, timer)
        self.speaker.wait_idle()
        if self.closed.is_set():
            raise ClientGone()
        timer.mark("turn_end", overwrite=True)
        self.logger.write(timer)
        self._log(timer.pretty())
        self.last_turn = {"latency": timer.summary(), "events": timer.events}
        self.send_json({"type": "turn", "transcript": timer.transcript, "reply": reply,
                        "latency": timer.summary(), "events": timer.events})
        self._resume_listening()

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)


# --------------------------------------------------------------------------- web app
def create_app(cfg: Config, comp: Components, logger: LatencyLogger, verbose: bool = True):
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse

    app = FastAPI(title="Local Voice Assistant")
    # One conversation at a time. A new connection takes over from the old one, so an iPad
    # whose Wi-Fi dropped can reconnect at once instead of waiting for the dead socket to time out.
    active: dict = {"conn": None}          # (session, websocket, done-event, handler task)
    handover = asyncio.Lock()
    camera_cfg = {"type": "config", "camera": comp.frame_sink is not None,
                  "fps": cfg.vision.ipad_fps, "width": cfg.vision.ipad_width,
                  "quality": cfg.vision.ipad_jpeg_quality, "facing": cfg.vision.ipad_facing}

    if comp.vision is not None:
        def dispatch_scene_events() -> None:
            # Scene changes go to whoever is connected; with nobody listening they are dropped.
            while True:
                event = comp.vision.events.get()
                conn = active["conn"]
                if conn is not None:
                    conn[0].on_event(event)

        threading.Thread(target=dispatch_scene_events, daemon=True, name="scene-events").start()

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})

    # ---- people (faces.py): enrol from photos on the iPad; only face fingerprints are kept ----------
    faces_state: dict = {"engine": None, "gallery": None}

    def face_tools():
        rec = getattr(comp.vision, "faces", None) if comp.vision is not None else None
        if rec is not None:
            return rec.engine, rec.gallery
        if not cfg.faces.enabled:
            raise RuntimeError("face recognition is turned off in config.yaml (faces.enabled)")
        if faces_state["engine"] is None:
            from .faces import FaceEngine, FaceGallery

            faces_state["gallery"] = FaceGallery(cfg.faces.gallery, cfg.faces.match_threshold, cfg.faces.margin)
            faces_state["engine"] = FaceEngine(cfg.faces.models_dir, cfg.faces.min_face_px, verbose=verbose)
        return faces_state["engine"], faces_state["gallery"]

    def people_list(gallery) -> dict:
        from .faces import set_known_names

        people = gallery.people()
        set_known_names(people, cfg.faces.log_names)     # logs write these names as "known person"
        return {"enabled": cfg.faces.enabled, "people": people}

    @app.get("/faces")
    def faces_list():
        try:
            return people_list(face_tools()[1])
        except Exception as exc:  # noqa: BLE001
            return {"enabled": False, "people": {}, "error": str(exc)}

    @app.post("/faces/enroll")
    async def faces_enroll(request: Request, name: str = ""):
        """One photo per request, as JPEG (the page converts iPhone/iPad HEIC photos first)."""
        from .faces import clean_name, enrol_image

        name = clean_name(name)
        if not name:
            return JSONResponse({"used": False, "reason": "please enter a name"}, status_code=400)
        body = await request.body()
        if not body or len(body) > 12_000_000:
            return JSONResponse({"used": False, "reason": "photo missing or too large"}, status_code=400)

        def work() -> dict:
            import cv2
            import numpy as np

            engine, gallery = face_tools()
            img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return {"used": False, "reason": "not a readable image"}
            result = enrol_image(engine, gallery, name, img)
            return {**result, **people_list(gallery)}

        try:
            return await asyncio.to_thread(work)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"used": False, "reason": f"could not enrol: {exc}"}, status_code=500)

    @app.delete("/faces/{name}")
    def faces_delete(name: str):
        try:
            gallery = face_tools()[1]
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"removed": 0, "error": str(exc)}, status_code=500)
        removed = gallery.delete(name)
        return {"removed": removed, **people_list(gallery)}

    @app.get("/health")
    def health():
        return {"ok": True, "busy": active["conn"] is not None}

    @app.get("/metrics")
    def metrics():
        """Live observability: camera/YOLO frame timing and the last turn's latency budget."""
        conn = active["conn"]
        session = conn[0] if conn else None
        return {
            "connected": session is not None,
            "network": None if session is None else {"rtt_ms": session.rtt_ms,
                                                      "clock_offset_ms": session.clock_offset_ms},
            "vision": comp.vision.stats() if comp.vision is not None else None,
            "last_turn": None if session is None else session.last_turn,
        }

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        loop = asyncio.get_running_loop()

        def send_json(obj: dict) -> None:
            asyncio.run_coroutine_threadsafe(ws.send_text(json.dumps(obj)), loop).result(timeout=10)

        def send_bytes(data: bytes) -> None:
            asyncio.run_coroutine_threadsafe(ws.send_bytes(data), loop).result(timeout=10)

        async with handover:
            if active["conn"] is not None:
                old_session, old_ws, old_done, old_task = active["conn"]
                if verbose:
                    print("[server] new connection takes over from the previous one")
                old_session.close()
                try:
                    await asyncio.wait_for(old_ws.send_text(json.dumps(
                        {"type": "error", "takeover": True,
                         "message": "This conversation moved to another device or tab."})), timeout=1)
                    await asyncio.wait_for(old_ws.close(code=4001), timeout=1)
                except Exception:  # noqa: BLE001 - the old socket may already be dead
                    pass
                old_session.taken_over = True
                old_task.cancel()   # stop it waiting on a socket that may never answer
                try:
                    await asyncio.wait_for(old_done.wait(), timeout=6)
                except asyncio.TimeoutError:
                    pass
            done = asyncio.Event()
            session = Session(cfg, comp, send_json, send_bytes, logger, verbose=verbose)
            active["conn"] = (session, ws, done, asyncio.current_task())
            await ws.send_text(json.dumps(camera_cfg))

        assembler = FrameAssembler()
        expecting_frame = False
        frame_t_client = None
        stats_task = None
        if comp.vision is not None:
            async def push_stats() -> None:
                while True:
                    await asyncio.sleep(2)
                    await ws.send_text(json.dumps({"type": "vision_stats", **comp.vision.stats()}))

            stats_task = asyncio.create_task(push_stats())
        worker = threading.Thread(target=session.run, daemon=True, name="ipad-session")
        worker.start()
        if verbose:
            print(f"[server] client connected from {ws.client.host if ws.client else '?'}")
        try:
            while not session.closed.is_set():
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    if expecting_frame:
                        expecting_frame = False
                        if comp.frame_sink is not None:
                            arrived = time.perf_counter()
                            captured = session.client_to_server(frame_t_client)
                            if captured is None:      # no clock sync yet: assume half a round trip
                                captured = arrived - (session.rtt_ms or 0) / 2000
                            comp.frame_sink.push(msg["bytes"], captured, arrived)
                    else:
                        session.on_audio(assembler.add(msg["bytes"]))
                    continue
                data = json.loads(msg.get("text") or "{}")
                kind = data.get("type")
                if kind in ("started", "ended"):
                    session.speaker.on_client_event(kind, int(data.get("seq", -1)))
                elif kind == "ping":
                    await ws.send_text(json.dumps({"type": "pong", "t": data.get("t"),
                                                   "s": time.perf_counter() * 1000}))
                elif kind == "rtt":
                    session.rtt_ms = float(data.get("ms", 0))
                    if data.get("offset") is not None:
                        session.clock_offset_ms = float(data["offset"])
                elif kind == "shown":
                    session.on_shown(data)
                elif kind == "text" and data.get("text", "").strip():
                    session.on_text(data["text"])
                elif kind == "frame":
                    expecting_frame = True
                    frame_t_client = data.get("t")
        except (WebSocketDisconnect, RuntimeError, ValueError):
            pass   # disconnected, closed by a takeover, or a malformed message
        except asyncio.CancelledError:
            if not session.taken_over:
                raise              # a real shutdown: let it propagate
            # cancelled by our own takeover: finish normally
        finally:
            # This block can itself be cancelled (e.g. server shutdown), so the bookkeeping
            # that must always happen sits in an inner `finally` with no awaits.
            session.close()
            if stats_task is not None:
                stats_task.cancel()
            if comp.frame_sink is not None and active["conn"] is not None and active["conn"][0] is session:
                comp.frame_sink.disconnect()
            try:
                await loop.run_in_executor(None, worker.join, 5)
            finally:
                if active["conn"] is not None and active["conn"][0] is session:
                    active["conn"] = None
                done.set()
                if verbose:
                    print("[server] client disconnected")

    return app


# --------------------------------------------------------------------------- HTTPS certificate
def local_ip_addresses() -> List[str]:
    ips = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))        # no packet is sent; picks the LAN interface
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            ips.add(ip)
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def ensure_self_signed_cert(cert_file: str, key_file: str) -> None:
    """Create a self-signed certificate valid for this PC's hostname and LAN addresses."""
    cert_path, key_path = Path(cert_file), Path(key_file)
    if cert_path.exists() and key_path.exists():
        return
    import datetime as dt

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    host = socket.gethostname()
    names: list = [x509.DNSName("localhost"), x509.DNSName(host),
                   x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    names += [x509.IPAddress(ipaddress.ip_address(ip)) for ip in local_ip_addresses()]
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"Local Voice Assistant ({host})")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject).issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                           serialization.PrivateFormat.TraditionalOpenSSL,
                                           serialization.NoEncryption()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    print(f"[server] created self-signed certificate {cert_path} for {host}, {', '.join(local_ip_addresses())}")


# --------------------------------------------------------------------------- entry point
def serve(cfg: Config, vision_watcher=None, commentary: bool = False) -> int:
    import uvicorn

    from .llm import OllamaChat
    from .stt import SpeechToText
    from .tts import build_tts
    from .vad import StreamingVAD

    probe = OllamaChat(cfg.llm)
    try:
        probe.check()
    except RuntimeError as exc:
        print(f"\nERROR: {exc}")
        return 1
    probe.warm_up()
    stt = SpeechToText(cfg.stt)
    tts, tts_fallback = build_tts(cfg.tts)
    context_provider = None
    if vision_watcher is not None:
        from .vision import VisionContext

        context_provider = VisionContext(vision_watcher)
    make_commentary_llm = vision_logger = None
    if vision_watcher is not None and commentary:
        from .watch import VisionLatencyLogger, commentary_llm_config

        make_commentary_llm = lambda: OllamaChat(commentary_llm_config(cfg))  # noqa: E731
        vision_logger = VisionLatencyLogger(cfg.vision.latency_csv, cfg.vision.model, cfg.vision.imgsz,
                                            build=build_label(cfg))
    from .vision import RemoteFrameSource

    frame_sink = vision_watcher.source if isinstance(getattr(vision_watcher, "source", None),
                                                     RemoteFrameSource) else None
    comp = Components(stt=stt, tts=tts, tts_fallback=tts_fallback,
                      make_llm=lambda: OllamaChat(cfg.llm), make_vad=StreamingVAD,
                      context_provider=context_provider, vision=vision_watcher, frame_sink=frame_sink,
                      make_commentary_llm=make_commentary_llm, vision_logger=vision_logger,
                      busy=BusyFlag())
    if vision_watcher is not None:
        vision_watcher.busy = comp.busy             # slow detection while transcribing or answering
    logger = LatencyLogger(cfg.logging.latency_csv, cfg.stt.model, cfg.llm.model, tts.name, build=build_label(cfg))
    app = create_app(cfg, comp, logger)

    scheme = "https" if cfg.server.https else "http"
    ssl = {}
    if cfg.server.https:
        ensure_self_signed_cert(cfg.server.cert_file, cfg.server.key_file)
        ssl = {"ssl_certfile": cfg.server.cert_file, "ssl_keyfile": cfg.server.key_file}
    print("\nOpen one of these on your iPad (same Wi-Fi network):")
    for ip in local_ip_addresses() or ["<this-pc-ip>"]:
        print(f"   {scheme}://{ip}:{cfg.server.port}")
    print(f"On this PC: {scheme}://localhost:{cfg.server.port}")
    if frame_sink is not None:
        print("The iPad's camera is the vision source: allow camera access when Safari asks.")
    if make_commentary_llm is not None:
        print("Scene commentary is on: the iPad will speak when the camera view changes.")
    if vision_watcher is not None:
        from .vision import format_stats

        def print_vision_stats() -> None:
            while True:
                time.sleep(30)
                print(format_stats(vision_watcher.stats()))

        threading.Thread(target=print_vision_stats, daemon=True, name="vision-stats").start()
        print(f"Live metrics: {scheme}://localhost:{cfg.server.port}/metrics")
    print("Press Ctrl+C to stop.\n")
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="warning", **ssl)
    return 0


if __name__ == "__main__":
    import sys

    from .config import load_config

    sys.exit(serve(load_config()))
