"""Recognising the people in your home, on the PC.

Pipeline: YOLO finds a person -> OpenCV YuNet finds the face inside that person's box -> OpenCV SFace
turns it into a 128-number fingerprint -> the fingerprint is compared with the enrolled people
(cosine similarity). A name is given only when the best match clears `match_threshold` AND beats the
next person by `margin`; otherwise the person stays "unknown". A wrong name is worse than none.

Privacy: photos are never stored, only fingerprints, in faces/gallery.npz on this PC (ignored by git).
Logs write "known person" instead of names unless faces.log_names is set. `python scripts/faces.py
delete NAME` removes a person.

Both models ship with OpenCV's model zoo and are downloaded to models/ on first use
(YuNet about 0.2 MB, SFace about 37 MB). They run on the CPU in about 5-10 ms and 20-40 ms per face.
"""
from __future__ import annotations

import re
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
_SOURCES = {
    YUNET: ["https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET,
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/" + YUNET,
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/" + YUNET],
    SFACE: ["https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/" + SFACE,
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/" + SFACE,
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/" + SFACE],
}
_MIN_BYTES = {YUNET: 100_000, SFACE: 10_000_000}     # a Git LFS pointer file is a few hundred bytes


# ----------------------------------------------------------------------------- names in logs
_names_lock = threading.Lock()
_known_names: List[str] = []
_log_names = False


def set_known_names(names: Iterable[str], log_names: bool = False) -> None:
    """Names that logs replace with "known person" (unless log_names)."""
    global _known_names, _log_names
    with _names_lock:
        _known_names = sorted({n for n in names if n}, key=len, reverse=True)
        _log_names = log_names


def redact(text):
    """Replace every enrolled name in text written to a log file with "known person"."""
    if not text or _log_names or not isinstance(text, str):
        return text
    with _names_lock:
        names = list(_known_names)
    for name in names:
        text = re.sub(rf"\b{re.escape(name)}\b", "known person", text, flags=re.IGNORECASE)
    return text


# ----------------------------------------------------------------------------- models
def ensure_models(models_dir: str | Path, verbose: bool = True) -> Tuple[Path, Path]:
    """Download the two ONNX models on first use; later runs load them from models/."""
    folder = Path(models_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (YUNET, SFACE):
        path = folder / name
        if not path.exists() or path.stat().st_size < _MIN_BYTES[name]:
            if verbose:
                print(f"[faces] downloading {name} (once)...")
            last = None
            for url in _SOURCES[name]:
                try:
                    tmp = path.with_suffix(".part")
                    urllib.request.urlretrieve(url, tmp)
                    if tmp.stat().st_size < _MIN_BYTES[name]:
                        raise RuntimeError(f"{url} returned a {tmp.stat().st_size}-byte file, not the model")
                    tmp.replace(path)
                    break
                except Exception as exc:  # noqa: BLE001 - try the next mirror
                    last = exc
            else:
                raise RuntimeError(f"could not download {name}: {last}")
        paths.append(path)
    return paths[0], paths[1]


class FaceEngine:
    """YuNet face detection + SFace fingerprints (OpenCV, CPU)."""

    def __init__(self, models_dir: str | Path = "models", min_face_px: int = 32, verbose: bool = True,
                 detector=None, recognizer=None):
        import cv2

        self.cv2 = cv2
        self.min_face_px = min_face_px
        if detector is None or recognizer is None:
            yunet, sface = ensure_models(models_dir, verbose)
            detector = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), 0.8, 0.3, 5000)
            recognizer = cv2.FaceRecognizerSF.create(str(sface), "")
        self.detector = detector
        self.recognizer = recognizer
        self._lock = threading.Lock()                  # OpenCV DNN objects aren't shared safely

    def faces(self, img) -> np.ndarray:
        """Face rows (x, y, w, h, 10 landmark values, score), largest first; [] if none."""
        h, w = img.shape[:2]
        with self._lock:
            self.detector.setInputSize((w, h))
            _, found = self.detector.detect(img)
        if found is None or len(found) == 0:
            return np.zeros((0, 15), np.float32)
        found = found[np.argsort(-(found[:, 2] * found[:, 3]))]
        return found[(found[:, 2] >= self.min_face_px) & (found[:, 3] >= self.min_face_px)]

    def fingerprint(self, img, face_row) -> np.ndarray:
        with self._lock:
            aligned = self.recognizer.alignCrop(img, face_row)
            feat = self.recognizer.feature(aligned)
        feat = np.asarray(feat, np.float32).reshape(-1)
        return feat / (np.linalg.norm(feat) + 1e-9)


# ----------------------------------------------------------------------------- gallery
@dataclass
class Match:
    name: Optional[str]          # None = unknown
    score: float                 # best cosine similarity
    second: float = 0.0          # best score of any other person


class FaceGallery:
    """Enrolled people's fingerprints, in one .npz file on this PC."""

    def __init__(self, path: str | Path = "faces/gallery.npz", match_threshold: float = 0.42,
                 margin: float = 0.05):
        self.path = Path(path)
        self.match_threshold = match_threshold
        self.margin = margin
        self._lock = threading.Lock()
        self.names: List[str] = []
        self.feats = np.zeros((0, 128), np.float32)
        self.load()

    def load(self) -> None:
        with self._lock:
            if self.path.exists():
                data = np.load(self.path, allow_pickle=False)
                self.names = [str(n) for n in data["names"]]
                self.feats = data["feats"].astype(np.float32)
            else:
                self.names, self.feats = [], np.zeros((0, 128), np.float32)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, names=np.array(self.names, dtype=str), feats=self.feats)
        tmp.replace(self.path)

    def people(self) -> Dict[str, int]:
        """Enrolled names and how many photos each has."""
        with self._lock:
            out: Dict[str, int] = {}
            for n in self.names:
                out[n] = out.get(n, 0) + 1
            return out

    def add(self, name: str, feat: np.ndarray) -> None:
        with self._lock:
            self.names.append(name)
            self.feats = np.vstack([self.feats, feat.reshape(1, -1).astype(np.float32)])
            self._save()

    def delete(self, name: str) -> int:
        with self._lock:
            keep = [i for i, n in enumerate(self.names) if n.lower() != name.lower()]
            removed = len(self.names) - len(keep)
            self.names = [self.names[i] for i in keep]
            self.feats = self.feats[keep] if keep else np.zeros((0, 128), np.float32)
            self._save()
            return removed

    def identify(self, feat: np.ndarray) -> Match:
        with self._lock:
            if not self.names:
                return Match(None, 0.0)
            scores = self.feats @ feat.reshape(-1)
            best: Dict[str, float] = {}
            for n, s in zip(self.names, scores.tolist()):
                best[n] = max(best.get(n, -1.0), s)
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        name, score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if score >= self.match_threshold and score - second >= self.margin:
            return Match(name, score, second)
        return Match(None, score, second)


def clean_name(name: str) -> str:
    name = re.sub(r"[^\w '\-]", "", (name or "").strip(), flags=re.UNICODE)[:40].strip()
    return name[:1].upper() + name[1:] if name else ""


def enrol_image(engine: FaceEngine, gallery: FaceGallery, name: str, img) -> dict:
    """Add the largest face in one photo to a person. Photos with no usable face are skipped."""
    faces = engine.faces(img)
    if len(faces) == 0:
        return {"used": False, "reason": "no face found (try a clearer, front-on photo)"}
    gallery.add(name, engine.fingerprint(img, faces[0]))
    note = "used" if len(faces) == 1 else f"used the largest of {len(faces)} faces"
    return {"used": True, "reason": note}


# ----------------------------------------------------------------------------- live recognition
@dataclass
class _Track:
    name: Optional[str] = None
    score: float = 0.0
    checked: float = 0.0
    tries: int = 0


@dataclass
class FaceRecognizer:
    """Gives names to tracked people. Each YOLO track is checked when it first appears and then
    every few seconds (more often while still unknown), at most `max_per_frame` faces per frame,
    so recognition adds little to the vision loop."""
    engine: FaceEngine
    gallery: FaceGallery
    recheck_known_s: float = 10.0
    recheck_unknown_s: float = 2.0
    max_per_frame: int = 2
    announce_wait_s: float = 2.0               # hold "a person appeared" this long for a name
    announce_recognised: bool = True           # say "Dad is here." when a name comes later
    tracks: Dict[int, _Track] = field(default_factory=dict)
    last_ms: float = 0.0

    def update(self, frame, people: Sequence, now: Optional[float] = None) -> Dict[int, Optional[str]]:
        """people: Detection objects of class person with track ids. Returns {track id: name or None}."""
        now = time.perf_counter() if now is None else now
        if not self.gallery.names:
            return {}
        live = {d.track_id for d in people if d.track_id is not None}
        for tid in list(self.tracks):
            if tid not in live:
                del self.tracks[tid]
        due = []
        for d in people:
            if d.track_id is None:
                continue
            t = self.tracks.setdefault(d.track_id, _Track())
            wait = self.recheck_known_s if t.name else self.recheck_unknown_s
            if t.tries == 0 or now - t.checked >= wait:
                due.append((t.tries, d))
        due.sort(key=lambda x: x[0])                    # never-checked people first
        t0 = time.perf_counter()
        for _, d in due[: self.max_per_frame]:
            t = self.tracks[d.track_id]
            t.checked, t.tries = now, t.tries + 1
            match = self._identify(frame, d.box)
            if match is not None:
                if match.name is not None:
                    t.name, t.score = match.name, match.score
                elif t.name is None:
                    t.score = match.score
        if due:
            self.last_ms = (time.perf_counter() - t0) * 1000
        return {tid: t.name for tid, t in self.tracks.items()}

    def _identify(self, frame, box) -> Optional[Match]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in box)
        pad = int(0.1 * (x2 - x1))
        x1, x2 = max(0, x1 - pad), min(w, x2 + pad)
        y1, y2 = max(0, y1 - pad), min(h, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        faces = self.engine.faces(crop)
        if len(faces) == 0:
            return None                                  # back of the head, too far, too dark
        return self.gallery.identify(self.engine.fingerprint(crop, faces[0]))


def build_faces(cfg, verbose: bool = True) -> Optional[FaceRecognizer]:
    """The recogniser from config, or None if faces are off or the models can't be loaded."""
    if not cfg.enabled:
        return None
    gallery = FaceGallery(cfg.gallery, cfg.match_threshold, cfg.margin)
    set_known_names(gallery.people(), cfg.log_names)
    try:
        engine = FaceEngine(cfg.models_dir, cfg.min_face_px, verbose=verbose)
    except Exception as exc:  # noqa: BLE001 - the assistant works without names
        if verbose:
            print(f"[faces] face recognition is off: {exc}")
        return None
    if verbose:
        people = gallery.people()
        print(f"[faces] {len(people)} people enrolled" + (f": {', '.join(people)}" if people else
              " (add some from the iPad page: Faces)"))
    return FaceRecognizer(engine, gallery, cfg.recheck_known_s, cfg.recheck_unknown_s, cfg.max_faces_per_frame,
                          cfg.announce_wait_s, cfg.announce_recognised)
