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
    num_predict: int = 200
    keep_alive: str = "30m"
    first_token_soft_timeout_s: float = 10
    first_token_hard_timeout_s: float = 30
    inter_token_timeout_s: float = 10
    max_history_turns: int = 6
    system_prompt: str = "You are a helpful voice assistant. Answer briefly."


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
    min_event_interval_s: float = 8
    stale_after_s: float = 2.0
    show_window: bool = False
    latency_csv: str = "logs/vision_latency.csv"
    ipad_fps: float = 4
    ipad_width: int = 640
    ipad_jpeg_quality: float = 0.7
    ipad_facing: str = "environment"
    commentary_prompt: str = (
        "You narrate what a camera in the user's home sees, using only the object detector's results. "
        "You are told what changed and the exact objects and counts in view. Rules: mention only "
        "objects named in the message, with exactly the counts given; never mention anything else "
        "(no doors, walls, windows, furniture or decor); never describe actions, poses, expressions "
        "or clothing, because the detector cannot see them. Reply with one plain spoken sentence of "
        "at most 15 words, about the change only. Never use markdown. "
        "Example: 'What changed: 1 more cup (2 now)' -> 'Another cup has appeared; there are two now.'")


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
