"""Load config.yaml into simple typed dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    input_device: Optional[Any] = None
    output_device: Optional[Any] = None


@dataclass
class VadConfig:
    threshold: float = 0.5
    min_silence_ms: int = 2000
    speech_pad_ms: int = 300
    max_utterance_s: float = 30


@dataclass
class SttConfig:
    model: str = "base.en"
    device: str = "auto"
    compute_type: str = "auto"
    beam_size: int = 1
    language: str = "en"
    timeout_s: float = 10


@dataclass
class LlmConfig:
    host: str = "http://localhost:11434"
    model: str = "llama3.2:3b"
    temperature: float = 0.3
    seed: Optional[int] = 42
    num_predict: int = 120
    num_ctx: Optional[int] = 2048          # context window in tokens; the same for every request
    keep_alive: str = "30m"
    first_token_soft_timeout_s: float = 10
    first_token_hard_timeout_s: float = 30
    inter_token_timeout_s: float = 10
    max_history_turns: int = 3
    system_prompt: str = "You are a helpful voice assistant. Answer briefly."
    # Set while the camera is on (vision.with_camera_rules): used only for questions about the camera.
    camera_system_prompt: Optional[str] = None
    camera_temperature: Optional[float] = None


@dataclass
class TtsConfig:
    engine: str = "piper"
    piper_voice: str = "voices/en_GB-alba-medium.onnx"
    piper_use_cuda: bool = False
    sapi_rate: int = 185


@dataclass
class FallbackPhrases:
    filler: str = "Give me a moment."
    stt_empty: str = "Sorry, I didn't catch that. Could you say it again?"
    llm_failed: str = "Sorry, I'm having trouble thinking right now."
    llm_stalled: str = "Sorry, I lost my train of thought there."
    hallucinated: str = ("Sorry, the language model described things the camera didn't detect, "
                         "so I've discarded that answer. Please try again.")


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8443
    https: bool = True
    cert_file: str = "certs/cert.pem"
    key_file: str = "certs/key.pem"
    playback_ack_timeout_s: float = 5


@dataclass
class VisionConfig:
    source: Any = 0
    model: str = "yolo26n.pt"
    device: str = "cpu"
    imgsz: int = 480
    max_fps: float = 8
    busy_fps: float = 1
    llm_temperature: float = 0             # for every answer or comment that uses the camera
    min_conf: float = 0.5
    keep_conf: float = 0.3
    absence_hold_s: float = 4.0
    repeat_window_s: float = 30.0
    ignore_classes: list = field(default_factory=list)
    debounce_s: float = 1.0
    min_event_interval_s: float = 4
    stale_after_s: float = 2.0
    show_window: bool = False
    latency_csv: str = "logs/vision_latency.csv"
    ipad_fps: float = 4
    ipad_width: int = 640
    ipad_jpeg_quality: float = 0.7
    ipad_facing: str = "environment"
    camera_rules: str = (
        "This question is about what the camera sees. The list after 'Camera (object detector):' is "
        "everything it can see. Answer in one full spoken sentence that starts with 'I can see' (or "
        "'I can't see' for anything not listed), naming only the listed objects with their exact counts "
        "in words, and people's names where the list gives them. Mention nothing that isn't listed: no "
        "tables, furniture, rooms or where things are. "
        "The camera can't see actions, poses or clothing; if asked, say you can see the person but "
        "can't tell what they are doing.")
    commentary: str = "template"          # template = sentences built in code; llm = written by the model
    commentary_max_tokens: int = 24
    commentary_prompt: str = (
        "You are told what a camera's object detector saw change. Say it in one sentence of at most "
        "12 words. Name only the objects and counts given; nothing else: no actions, poses, positions, "
        "rooms or furniture.")


@dataclass
class FacesConfig:
    enabled: bool = True                   # recognise enrolled people (no effect until someone is enrolled)
    gallery: str = "faces/gallery.npz"     # fingerprints only, never photos; ignored by git
    models_dir: str = "models"             # YuNet + SFace, downloaded on first use
    match_threshold: float = 0.42          # cosine similarity; OpenCV suggests 0.363, higher = fewer wrong names
    margin: float = 0.05                   # best match must beat the next person by this much
    min_face_px: int = 32                  # smaller faces are too blurry to recognise
    recheck_known_s: float = 10.0
    recheck_unknown_s: float = 2.0
    max_faces_per_frame: int = 2
    announce_wait_s: float = 2.0           # hold "a person appeared" up to this long for their name
    announce_recognised: bool = True       # say "Dad is here." if the name comes after the announcement
    log_names: bool = False                # False: logs say "known person" instead of names


@dataclass
class LoggingConfig:
    latency_csv: str = "logs/latency.csv"
    save_utterances: bool = False
    recordings_dir: str = "recordings"


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    fallback_phrases: FallbackPhrases = field(default_factory=FallbackPhrases)
    server: ServerConfig = field(default_factory=ServerConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    faces: FacesConfig = field(default_factory=FacesConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _build(cls, data: dict | None):
    data = data or {}
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown keys in config section {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path)
    raw: dict = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section_types = {f.name: f.default_factory for f in fields(Config)}  # type: ignore[attr-defined]
    kwargs = {}
    for name, factory in section_types.items():
        cls = type(factory())
        kwargs[name] = _build(cls, raw.get(name))
    return Config(**kwargs)
