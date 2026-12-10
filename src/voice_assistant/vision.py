"""Phase 5: webcam -> object detection -> language-model reasoning.

    python -m voice_assistant --watch            # spoken commentary when the scene changes
    python -m voice_assistant --vision --text    # ask questions; answers use the camera view
    python -m voice_assistant --vision           # same, by voice

Design: the detector is fast and runs continuously; the language model is slow and
is only asked when something changes (or when you ask a question). Between them sits
a plain-text scene summary, so the model never sees pixels, boxes or confidences.

    camera thread  : keeps only the newest frame (no stale backlog)
    vision thread  : YOLO + tracking on the newest frame, at most `max_fps`
                     -> SceneSnapshot (counts, positions)  -> ChangeDetector -> events
    main thread    : turns events / questions into prompts for the existing pipeline
"""
from __future__ import annotations

import collections
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .config import VisionConfig


# --------------------------------------------------------------------------- data
@dataclass
class Detection:
    name: str
    conf: float
    box: Tuple[float, float, float, float]    # x1, y1, x2, y2 in pixels
    track_id: Optional[int] = None


@dataclass
class SceneSnapshot:
    counts: Dict[str, int]
    objects: List[dict]                        # [{"name", "id", "conf", "box", "position", "size"}]
    frame_time: float                          # perf_counter() when the frame was captured
    infer_ms: float
    status: str = "ok"                         # ok | camera_lost | no_frames_yet


@dataclass
class SceneEvent:
    kind: str                                  # change | recognised | camera_lost | camera_restored
    before: Dict[str, int]
    after: Dict[str, int]
    first_seen: float                          # frame time when the change first appeared
    confirmed: float                           # when the debounce accepted it
    infer_ms: float = 0.0
    frame: dict = field(default_factory=dict)  # timing of the frame that confirmed it (FrameTiming)
    names_before: tuple = ()                   # recognised people in view before / after (faces.py)
    names_after: tuple = ()

    def describe(self) -> str:
        if self.kind == "camera_lost":
            return "The camera feed has stopped."
        if self.kind == "camera_restored":
            return "The camera feed is back."
        if self.kind == "recognised":              # a face recognised after its person was announced
            names = list(self.names_after)
            who = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            return f"{who} {'is' if len(names) == 1 else 'are'} here."
        parts = []
        for name in sorted(set(self.before) | set(self.after)):
            b, a = self.before.get(name, 0), self.after.get(name, 0)
            if b == 0 and a > 0:
                parts.append(f"{a} {plural(name, a)} appeared ({a} now)")
            elif a == 0 and b > 0:
                parts.append(f"{b} {plural(name, b)} no longer in view (0 now)")
            elif a > b:
                parts.append(f"{a - b} more {plural(name, a - b)} ({a} now)")
            elif a < b:
                parts.append(f"{b - a} fewer {plural(name, b - a)} ({a} now)")
        return "; ".join(parts) or "no change"


@dataclass
class FrameTiming:
    """Where the time went for one frame (perf_counter seconds; reported in ms).

    captured -> arrived      uplink: the Wi-Fi trip from the iPad (0 for a PC webcam)
    arrived  -> yolo_start   wait: JPEG decode plus waiting for the detector to be free
    yolo_start -> yolo_end   YOLO inference
    """
    captured: float
    arrived: float
    yolo_start: float
    yolo_end: float
    decode_ms: float = 0.0

    KEYS = ("uplink_ms", "wait_ms", "frame_to_yolo_ms", "yolo_ms", "decode_ms", "frame_to_result_ms")

    @property
    def uplink_ms(self) -> float:
        return max(0.0, (self.arrived - self.captured) * 1000)

    @property
    def wait_ms(self) -> float:
        return max(0.0, (self.yolo_start - self.arrived) * 1000)

    @property
    def frame_to_yolo_ms(self) -> float:
        return max(0.0, (self.yolo_start - self.captured) * 1000)

    @property
    def yolo_ms(self) -> float:
        return (self.yolo_end - self.yolo_start) * 1000

    @property
    def frame_to_result_ms(self) -> float:
        return max(0.0, (self.yolo_end - self.captured) * 1000)

    def as_dict(self) -> dict:
        return {k: round(getattr(self, k), 1) for k in self.KEYS}


# --------------------------------------------------------------------------- summarising
def plural(name: str, n: int) -> str:
    if n == 1:
        return name
    if name == "person":
        return "people"
    if name.endswith(("s", "sh", "ch", "x")):
        return name + "es"
    return name + "s"


def position_of(box, width: int) -> str:
    cx = (box[0] + box[2]) / 2
    if cx < width / 3:
        return "left"
    if cx > 2 * width / 3:
        return "right"
    return "centre"


def size_of(box, width: int, height: int) -> str:
    area = max(0.0, (box[2] - box[0]) * (box[3] - box[1])) / max(1, width * height)
    return "large" if area > 0.25 else "small" if area < 0.02 else "medium"


def summarise(detections: Sequence[Detection], width: int, height: int, frame_time: float,
              infer_ms: float, min_conf: float = 0.5, ignore: Sequence[str] = (),
              keep_conf: Optional[float] = None, present_ids: Optional[set] = None) -> SceneSnapshot:
    """Turn raw detections into counts plus a light description of each object.

    Confidence hysteresis: a new object must reach `min_conf` to be counted, but an object that
    was already counted (same tracking ID) stays counted down to `keep_conf`. Without this, an
    object whose confidence hovers around one threshold blinks in and out of the scene."""
    counts: Dict[str, int] = {}
    objects: List[dict] = []
    keep = min_conf if keep_conf is None else min(keep_conf, min_conf)
    present_ids = present_ids or set()
    for d in detections:
        if d.name in ignore:
            continue
        already_counted = d.track_id is not None and d.track_id in present_ids
        if d.conf < (keep if already_counted else min_conf):
            continue
        counts[d.name] = counts.get(d.name, 0) + 1
        objects.append({"name": d.name, "id": d.track_id, "conf": round(d.conf, 3), "box": d.box,
                        "position": position_of(d.box, width), "size": size_of(d.box, width, height)})
    return SceneSnapshot(counts=counts, objects=objects, frame_time=frame_time, infer_ms=infer_ms)


def known_names(snap: Optional["SceneSnapshot"]) -> tuple:
    """Names of the recognised people in a snapshot, sorted (empty if nobody is recognised)."""
    if snap is None:
        return ()
    return tuple(sorted({o["who"] for o in snap.objects if o.get("name") == "person" and o.get("who")}))


def _people_phrase(n: int, where: List[str], names: Sequence[str]) -> str:
    """'2 people (left, centre)', or with names: '2 people: Dad and one person not recognised (left, centre)'."""
    head = f"{n} {plural('person', n)}"
    names = list(names)[:n]
    if names:
        rest = n - len(names)
        who = names + ([f"{rest} {plural('person', rest)} not recognised"] if rest else [])
        head += ": " + (who[0] if len(who) == 1 else ", ".join(who[:-1]) + " and " + who[-1])
    return f"{head} ({', '.join(where)})"


def describe_scene(snap: Optional[SceneSnapshot], now: float, stale_after_s: float) -> str:
    """The text the language model receives about the current view."""
    if snap is None or snap.status == "no_frames_yet":
        return "The camera has not produced a picture yet."
    if snap.status == "camera_lost" or now - snap.frame_time > stale_after_s:
        return "The camera view is currently unavailable, so you cannot see anything right now."
    if not snap.counts:
        return "The camera sees no recognisable objects."
    by_name: Dict[str, List[str]] = {}
    for o in snap.objects:
        by_name.setdefault(o["name"], []).append(o["position"])
    parts = []
    for name in sorted(by_name, key=lambda n: (-len(by_name[n]), n)):
        where = sorted(set(by_name[name]), key=["left", "centre", "right"].index)
        if name == "person":
            parts.append(_people_phrase(len(by_name[name]), where, known_names(snap)))
            continue
        parts.append(f"{len(by_name[name])} {plural(name, len(by_name[name]))} ({', '.join(where)})")
    return "The camera currently sees: " + "; ".join(parts) + "."


# --------------------------------------------------------------------------- change detection
class AbsenceHold:
    """An object counts as gone only after it has been missing for `hold_s`.

    The smoothed count of each class is its highest count in the last `hold_s` seconds, so a
    detection that drops out for a few frames (motion blur, a hand passing, auto-exposure) does
    not register as "the phone has gone". New objects still appear straight away; the change
    detector's debounce decides when they count."""

    def __init__(self, hold_s: float = 4.0):
        self.hold_s = hold_s
        self._history: "collections.deque" = collections.deque()   # (t, counts, objects)

    def update(self, snap: "SceneSnapshot") -> "SceneSnapshot":
        if self.hold_s <= 0:
            return snap
        t = snap.frame_time
        self._history.append((t, dict(snap.counts), list(snap.objects)))
        while self._history and t - self._history[0][0] > self.hold_s:
            self._history.popleft()
        counts: Dict[str, int] = {}
        best: Dict[str, List[dict]] = {}
        for _, c, objs in self._history:        # oldest to newest: newest wins ties (fresh positions)
            for name, n in c.items():
                if n >= counts.get(name, 0):
                    counts[name] = n
                    best[name] = [o for o in objs if o["name"] == name]
        objects = [o for name in sorted(best) for o in best[name]]
        return SceneSnapshot(counts=counts, objects=objects, frame_time=snap.frame_time,
                             infer_ms=snap.infer_ms, status=snap.status)


class ChangeDetector:
    """Reports a change only when it has held for `debounce_s` (stops flicker), no more often
    than every `min_interval_s` (stops chatter), and not when it simply reverses the previous
    change within `repeat_window_s` (A -> B -> A: an object blinking in and out)."""

    def __init__(self, debounce_s: float = 1.0, min_interval_s: float = 4.0, repeat_window_s: float = 30.0):
        self.debounce_s = debounce_s
        self.min_interval_s = min_interval_s
        self.repeat_window_s = repeat_window_s
        self.stable: Optional[Dict[str, int]] = None
        self._candidate: Optional[Dict[str, int]] = None
        self._candidate_since = 0.0
        self._last_event = -1e9
        self._last_change: Optional[tuple] = None     # (before, after, t) of the last change, spoken or not
        self.suppressed = 0

    def update(self, counts: Dict[str, int], t: float, infer_ms: float = 0.0) -> Optional[SceneEvent]:
        if self.stable is None:                     # first picture: becomes the baseline silently
            self.stable = dict(counts)
            return None
        if counts == self.stable:
            self._candidate = None
            return None
        if counts != self._candidate:
            self._candidate = dict(counts)
            self._candidate_since = t
            return None
        if t - self._candidate_since < self.debounce_s or t - self._last_event < self.min_interval_s:
            return None
        before, after, first_seen = self.stable, dict(counts), self._candidate_since
        self.stable = after
        self._candidate = None
        last = self._last_change
        self._last_change = (before, after, t)
        if last is not None and after == last[0] and t - last[2] < self.repeat_window_s:
            self.suppressed += 1                       # it just went back: flicker, not news
            return None
        self._last_event = t
        return SceneEvent("change", before, after, first_seen, t, infer_ms)


# --------------------------------------------------------------------------- camera
def _open_capture(source):
    import cv2

    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        index = int(source)
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") and _is_windows() \
            else cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(str(source))
    return cap


def _is_windows() -> bool:
    import os

    return os.name == "nt"


class FrameSource:
    """Reads frames on its own thread and keeps only the newest one.

    Without this, a slow detector would work through the camera's buffered backlog and
    describe the room as it was seconds ago. For a video file it plays at the file's
    own speed, so replay timing matches real time.
    """

    def __init__(self, source, reconnect_s: float = 2.0, opener: Callable = _open_capture):
        self.source = source
        self.is_file = not (isinstance(source, int) or str(source).isdigit())
        self.reconnect_s = reconnect_s
        self._opener = opener
        self._lock = threading.Lock()
        self._frame = None
        self._frame_time = 0.0
        self._seq = 0
        self.connected = False
        self.ended = False                           # video file finished
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="camera")

    def start(self) -> "FrameSource":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def latest(self):
        """Returns (seq, frame, frame_time); seq goes up with every new frame."""
        with self._lock:
            return self._seq, self._frame, self._frame_time

    def _run(self) -> None:
        while not self._stop.is_set():
            cap = self._opener(self.source)
            if cap is None or not cap.isOpened():
                self.connected = False
                if self.is_file:
                    print(f"[vision] cannot open video file: {self.source}")
                    self.ended = True
                    return
                self._stop.wait(self.reconnect_s)
                continue
            fps = cap.get(5) if self.is_file else 0       # 5 = CAP_PROP_FPS
            period = 1.0 / fps if fps and fps > 1 else 0.0
            self.connected = True
            next_t = time.perf_counter()
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                with self._lock:
                    self._frame = frame
                    self._frame_time = time.perf_counter()
                    self._seq += 1
                if period:
                    next_t += period
                    self._stop.wait(max(0.0, next_t - time.perf_counter()))
            cap.release()
            self.connected = False
            if self.is_file:
                self.ended = True
                return
            self._stop.wait(self.reconnect_s)       # camera unplugged or taken: retry


class RemoteFrameSource:
    """Camera frames that arrive from the iPad as JPEGs over the WebSocket.

    Behaves like FrameSource for the vision thread: latest() returns the newest frame,
    decoded on the vision thread (not the network thread). If the iPad disconnects or
    Safari pauses the camera, frames simply stop, the view goes stale and the usual
    "camera feed has stopped" handling applies.
    """

    is_file = False
    MAX_JPEG_BYTES = 2_000_000

    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._time = 0.0
        self._seq = 0
        self._decoded_seq = -1
        self._good_seq = -1              # counts only frames that decoded: a corrupt one is not "new"
        self._arrival = 0.0
        self.last_arrival = 0.0          # arrival time of the frame latest() last returned
        self.last_decode_ms = 0.0
        self._frame = None
        self._frame_time = 0.0
        self.ended = False
        self.connected = False
        self.frames_received = 0
        self.frames_rejected = 0

    def start(self) -> "RemoteFrameSource":
        return self

    def stop(self) -> None:
        self.connected = False

    def push(self, jpeg: bytes, frame_time: float, arrival_time: Optional[float] = None) -> bool:
        """Called by the server for each frame: `frame_time` is when the iPad captured it (in
        this PC's clock), `arrival_time` when it reached the PC. Returns False if rejected."""
        if not jpeg or len(jpeg) > self.MAX_JPEG_BYTES or jpeg[:2] != b"\xff\xd8":
            self.frames_rejected += 1
            return False
        arrival = time.perf_counter() if arrival_time is None else arrival_time
        with self._lock:
            self._jpeg, self._time, self._arrival = jpeg, min(frame_time, arrival), arrival
            self._seq += 1
            self.frames_received += 1
            self.connected = True
        return True

    def disconnect(self) -> None:
        self.connected = False

    def latest(self):
        with self._lock:
            seq, jpeg, t, arrival = self._seq, self._jpeg, self._time, self._arrival
        if jpeg is not None and seq != self._decoded_seq:
            import cv2
            import numpy as np

            t0 = time.perf_counter()
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            self._decoded_seq = seq
            if frame is None:
                self.frames_rejected += 1
            else:
                self._frame, self._frame_time = frame, t
                self.last_arrival = arrival
                self.last_decode_ms = (time.perf_counter() - t0) * 1000
                self._good_seq += 1
        return self._good_seq, self._frame, self._frame_time


# --------------------------------------------------------------------------- detector
class YoloDetector:
    """Ultralytics YOLO with tracking, on the CPU unless told otherwise."""

    def __init__(self, cfg: VisionConfig):
        from ultralytics import YOLO

        self.cfg = cfg
        self.model = YOLO(cfg.model)                 # downloads yolo26n.pt on first use
        self._warm_up()

    def _warm_up(self) -> None:
        """The first inference is far slower than the rest (model set-up). Do it now, on a blank
        image and without the tracker, so it neither delays nor skews the real frame timings."""
        import numpy as np

        size = self.cfg.imgsz
        self.model.predict(np.zeros((size, size, 3), np.uint8), imgsz=size, device=self.cfg.device,
                           verbose=False)

    def detect(self, frame) -> List[Detection]:
        # Ask for detections down to keep_conf: objects already being tracked stay counted
        # until they drop below it (summarise applies min_conf to new ones).
        result = self.model.track(frame, persist=True, verbose=False, imgsz=self.cfg.imgsz,
                                  conf=min(self.cfg.min_conf, self.cfg.keep_conf), device=self.cfg.device)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        ids = boxes.id.tolist() if boxes.id is not None else [None] * len(boxes)
        return [Detection(result.names[int(c)], float(p), tuple(float(v) for v in b),
                          int(i) if i is not None else None)
                for c, p, b, i in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), ids)]


def parse_source(value):
    """'0' -> webcam 0; 'ipad' -> the iPad camera; anything else is a video file path."""
    if isinstance(value, int):
        return value
    if str(value).lower() == "ipad":
        return "ipad"
    return int(value) if str(value).isdigit() else str(value)


def is_ipad_source(value) -> bool:
    return parse_source(value) == "ipad"


def camera_context_text(scene: str) -> str:
    """What is added to a question about the camera: the detector results only. The rules for using
    them are in the camera system prompt (with_camera_rules), which stays cached between questions."""
    return "Camera (object detector): " + scene


def with_camera_rules(llm_cfg, vision_cfg):
    """Question-model settings while the camera is on. Questions about the camera get their own system
    prompt (the usual one with the camera rules after it) and the camera temperature (0); all other
    questions keep the usual prompt and temperature, so the rules can't leak into them. Both prompts
    start the same way and each stays unchanged between questions, so Ollama can reuse them from its
    cache; only the detector results and the question are read afresh."""
    import dataclasses

    return dataclasses.replace(
        llm_cfg, camera_system_prompt=llm_cfg.system_prompt.strip() + "\n" + vision_cfg.camera_rules.strip(),
        camera_temperature=vision_cfg.llm_temperature)


def vision_context(watcher: "VisionWatcher", snap: Optional["SceneSnapshot"] = None) -> str:
    """Per-turn context for questions asked while the camera is on."""
    scene = (describe_scene(snap, time.perf_counter(), watcher.cfg.stale_after_s) if snap is not None
             else watcher.describe())
    return camera_context_text(scene)


class VisionContext:
    """Context provider for the assistant: the current view, plus the capture time of the
    picture it came from, so the log can show how old the view was when the model used it."""

    def __init__(self, watcher: "VisionWatcher"):
        self.watcher = watcher
        self.last_frame_time: Optional[float] = None

    def __call__(self) -> str:
        snap = self.watcher.snapshot()
        self.last_frame_time = snap.frame_time if snap is not None and snap.status == "ok" else None
        fresh = (snap is not None and snap.status == "ok"
                 and time.perf_counter() - snap.frame_time <= self.watcher.cfg.stale_after_s)
        self.last_counts = dict(snap.counts) if fresh else {}
        self.last_names = known_names(snap) if fresh else ()
        return vision_context(self.watcher, snap)

    def make_check(self):
        """A grounding check for the answer, against the same detector results the model was given."""
        from .grounding import GroundingCheck

        faces = getattr(self.watcher, "faces", None)
        enrolled = set(faces.gallery.people()) if faces is not None else set()
        return GroundingCheck(counts=dict(getattr(self, "last_counts", {}) or {}),
                              names_present=set(getattr(self, "last_names", ()) or ()), names_known=enrolled)


def start_vision(cfg: VisionConfig, wait_s: float = 6.0, verbose: bool = True, faces=None) -> "VisionWatcher":
    """Open the camera (or video file), load YOLO and start watching. `faces`: a FaceRecognizer."""
    detector = YoloDetector(cfg)
    if is_ipad_source(cfg.source):
        watcher = VisionWatcher(cfg, RemoteFrameSource(), detector, verbose=verbose, faces=faces).start()
        if verbose:
            print(f"[vision] {cfg.model} on {cfg.device}, imgsz {cfg.imgsz}: waiting for the iPad camera "
                  f"(open the page on the iPad and allow camera access)")
        return watcher
    watcher = VisionWatcher(cfg, FrameSource(parse_source(cfg.source)), detector, verbose=verbose,
                            faces=faces).start()
    deadline = time.perf_counter() + wait_s
    while time.perf_counter() < deadline and watcher.snapshot() is None and not watcher.source.ended:
        time.sleep(0.1)
    if verbose:
        if watcher.snapshot() is None:
            print(f"[vision] WARNING: no picture from camera source {cfg.source!r} yet. Is the webcam "
                  f"connected and not in use by another app (Teams, Zoom, Camera)? Still trying...")
        else:
            snap = watcher.snapshot()
            print(f"[vision] {cfg.model} on {cfg.device}, imgsz {cfg.imgsz}: first frame took "
                  f"{snap.infer_ms:.0f} ms. {watcher.describe()}")
    return watcher


def format_stats(st: dict) -> str:
    """One console line from VisionWatcher.stats(): median (p95) values in ms."""
    if not st.get("last"):
        return f"[vision] camera {st.get('camera')}: no frames processed yet"
    p = lambda k: f"{st[k]['p50']:.0f} ({st[k]['p95']:.0f})"  # noqa: E731
    return (f"[vision] {st.get('detect_fps') or 0} fps, camera {st['camera']} | frame -> YOLO {p('frame_to_yolo_ms')} ms"
            f" = uplink {p('uplink_ms')} + wait {p('wait_ms')} | YOLO {p('yolo_ms')} ms, last "
            f"{st['last']['yolo_ms']:.0f} ms | median (p95)")


# --------------------------------------------------------------------------- watcher
class VisionWatcher:
    """Runs detection continuously and publishes the latest scene plus change events."""

    def __init__(self, cfg: VisionConfig, source: FrameSource, detector, verbose: bool = True, faces=None):
        self.cfg = cfg
        self.faces = faces                     # a faces.FaceRecognizer, or None
        self._names_stable: tuple = ()
        self._pending: Optional[tuple] = None  # (event, deadline): waiting briefly for a face to be named
        self._announced: Dict[str, float] = {}  # name -> frame time it was last announced
        self.source = source
        self.detector = detector
        self.verbose = verbose
        self.events: "queue.Queue[SceneEvent]" = queue.Queue()
        self.changes = ChangeDetector(cfg.debounce_s, cfg.min_event_interval_s, cfg.repeat_window_s)
        self.hold = AbsenceHold(cfg.absence_hold_s)
        self._present_ids: set = set()
        self._lock = threading.Lock()
        self._snapshot: Optional[SceneSnapshot] = None
        self.fps = 0.0
        self.errors = 0
        self.frames_processed = 0
        self.busy = None                       # a BusyFlag: detection slows to cfg.busy_fps while it is set
        self.throttled = False
        self.window = None                     # a viewer.CameraWindow when cfg.show_window is on
        if cfg.show_window:
            from .viewer import CameraWindow

            self.window = CameraWindow(verbose=verbose)
        self.timings: "collections.deque[FrameTiming]" = collections.deque(maxlen=120)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="vision")
        self._camera_ok = None

    def start(self) -> "VisionWatcher":
        self.source.start()
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self.source.stop()

    @property
    def finished(self) -> bool:
        """True when replaying a file that has ended and every frame has been processed."""
        return self.source.ended and not self._thread.is_alive()

    def snapshot(self) -> Optional[SceneSnapshot]:
        with self._lock:
            return self._snapshot

    def describe(self) -> str:
        return describe_scene(self.snapshot(), time.perf_counter(), self.cfg.stale_after_s)

    # ---- names in announcements (faces.py) --------------------------------------------------
    def _emit(self, event: SceneEvent, t: float) -> None:
        for n in event.names_after:
            if event.kind == "recognised" or n not in event.names_before:
                self._announced[n] = t
        self.events.put(event)

    def _unnamed_arrivals(self, event: SceneEvent) -> int:
        """People who appeared in this change without a name yet."""
        more = event.after.get("person", 0) - event.before.get("person", 0)
        named = len([n for n in event.names_after if n not in event.names_before])
        return max(0, more - named)

    def _handle_names(self, event, snap, timing, frame_time: float, infer_ms: float) -> None:
        names_now = known_names(snap)
        faces = self.faces
        enrolled = faces is not None and bool(faces.gallery.names)
        if self._pending is not None:
            pending, deadline = self._pending
            if snap.counts == pending.after:
                pending.names_after = names_now          # names found while waiting
                self._names_stable = names_now
            if event is not None or self._unnamed_arrivals(pending) == 0 or frame_time >= deadline \
                    or snap.counts != pending.after:
                self._pending = None
                self._emit(pending, frame_time)
        if event is not None:
            event.frame = timing.as_dict()
            event.names_before, event.names_after = self._names_stable, names_now
            self._names_stable = names_now
            wait = getattr(faces, "announce_wait_s", 0.0) if enrolled else 0.0
            if wait > 0 and self._unnamed_arrivals(event) > 0:
                self._pending = (event, frame_time + wait)   # "Dad appeared" beats "A person appeared"
            else:
                self._emit(event, frame_time)
        elif self._pending is None and snap.counts == self.changes.stable:
            # Faces recognised after their person was announced: "Dad is here.", once per visit.
            repeat = self.cfg.repeat_window_s
            new = tuple(n for n in names_now if n not in self._names_stable
                        and frame_time - self._announced.get(n, -1e9) > repeat)
            self._names_stable = names_now
            if new and enrolled and getattr(faces, "announce_recognised", True):
                ev = SceneEvent("recognised", dict(snap.counts), dict(snap.counts), frame_time, frame_time,
                                infer_ms, timing.as_dict(), names_before=(), names_after=new)
                self._emit(ev, frame_time)

    def stats(self) -> dict:
        """Live frame metrics: the last frame, plus median and 95th percentile over ~the last
        120 frames. All times in milliseconds."""
        with self._lock:
            timings = list(self.timings)
            snap = self._snapshot
        out: dict = {"frames_processed": self.frames_processed, "errors": self.errors,
                     "flicker_suppressed": self.changes.suppressed,
                     "slowed_for_answer": self.throttled,
                     "camera": "waiting" if snap is None else ("lost" if self._camera_ok is False else "ok")}
        src = self.source
        for name in ("frames_received", "frames_rejected"):
            if hasattr(src, name):
                out[name] = getattr(src, name)
        if not timings:
            return out
        if len(timings) >= 2:
            span = timings[-1].yolo_end - timings[0].yolo_end
            out["detect_fps"] = round((len(timings) - 1) / span, 1) if span > 0 else None
        out["frame_age_now_ms"] = round((time.perf_counter() - timings[-1].captured) * 1000, 1)
        out["last"] = timings[-1].as_dict()
        for key in FrameTiming.KEYS:
            vals = sorted(getattr(t, key) for t in timings)
            out[key] = {"p50": round(vals[len(vals) // 2], 1),
                        "p95": round(vals[min(len(vals) - 1, int(0.95 * len(vals)))], 1)}
        return out

    def _camera_status(self, ok: bool, now: float) -> None:
        if self._camera_ok is None:
            # Nothing to report until the camera has produced its first picture: a slow start
            # is not a "lost" camera, and the first frame is not a "restored" one.
            if ok:
                self._camera_ok = True
            return
        if ok != self._camera_ok:
            self._camera_ok = ok
            self.events.put(SceneEvent("camera_restored" if ok else "camera_lost", {}, {}, now, now))
            if not ok:
                with self._lock:
                    if self._snapshot is not None:
                        self._snapshot.status = "camera_lost"

    def _run(self) -> None:
        last_seq = -1
        full_period = 1.0 / self.cfg.max_fps if self.cfg.max_fps > 0 else 0.0
        busy_period = 1.0 / self.cfg.busy_fps if self.cfg.busy_fps > 0 else 0.0
        while not self._stop.is_set():
            started = time.perf_counter()
            seq, frame, frame_time = self.source.latest()
            stale = frame is None or started - frame_time > self.cfg.stale_after_s
            if self.source.ended and seq == last_seq:
                return
            self._camera_status(not stale, started)
            if frame is None or seq == last_seq:
                if self.window is not None:
                    self.window.pump()
                self._stop.wait(0.01)
                continue
            last_seq = seq
            arrival = getattr(self.source, "last_arrival", 0.0) or frame_time
            decode_ms = getattr(self.source, "last_decode_ms", 0.0)
            try:
                t0 = time.perf_counter()
                dets = self.detector.detect(frame)
                t1 = time.perf_counter()
                infer_ms = (t1 - t0) * 1000
            except Exception as exc:  # noqa: BLE001 - one bad frame must not stop vision
                self.errors += 1
                if self.verbose and self.errors <= 3:
                    print(f"[vision] detection failed on a frame: {exc!r}")
                continue
            h, w = frame.shape[:2]
            raw = summarise(dets, w, h, frame_time, infer_ms, self.cfg.min_conf, self.cfg.ignore_classes,
                            keep_conf=self.cfg.keep_conf, present_ids=self._present_ids)
            self._present_ids = {o["id"] for o in raw.objects if o["id"] is not None}
            if self.faces is not None:
                try:
                    who = self.faces.update(frame, [d for d in dets if d.name == "person"])
                except Exception as exc:  # noqa: BLE001 - names are a bonus; detection must go on
                    who = {}
                    if self.verbose and self.errors < 3:
                        self.errors += 1
                        print(f"[faces] recognition failed on a frame: {exc!r}")
                for o in raw.objects:
                    if o["name"] == "person":
                        o["who"] = who.get(o["id"])
            snap = self.hold.update(raw)
            timing = FrameTiming(captured=frame_time, arrived=arrival, yolo_start=t0, yolo_end=t1,
                                 decode_ms=decode_ms)
            with self._lock:
                self._snapshot = snap
                self.timings.append(timing)
                self.frames_processed += 1
            event = self.changes.update(snap.counts, frame_time, infer_ms)
            self._handle_names(event, snap, timing, frame_time, infer_ms)
            if self.window is not None:
                from .viewer import draw_frame

                self.window.show(draw_frame(frame, dets, raw.objects, {
                    "counts": snap.counts, "yolo_ms": infer_ms, "fps": self.fps, "slowed": self.throttled,
                    "names": known_names(snap)}))
            elapsed = time.perf_counter() - started
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(elapsed, 1e-3)) if self.fps else 1.0 / max(elapsed, 1e-3)
            self.throttled = bool(self.busy is not None and self.busy.busy and busy_period)
            min_period = max(full_period, busy_period) if self.throttled else full_period
            if min_period > elapsed:
                self._stop.wait(min_period - elapsed)

