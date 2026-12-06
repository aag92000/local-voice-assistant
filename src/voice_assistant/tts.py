"""Text-to-speech engines.

Piper  - fast, natural, fully local neural TTS (primary).
SAPI   - the voice built into Windows (via pyttsx3). Lower quality, but needs no model
         files, so it is also the automatic fallback if Piper fails to load or crashes.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Protocol, Tuple

import numpy as np

from .config import TtsConfig


class TtsEngine(Protocol):
    name: str

    def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        """Return (float32 audio in [-1, 1], sample_rate)."""
        ...


class PiperTTS:
    name = "piper"

    def __init__(self, voice_path: str, use_cuda: bool = False):
        try:
            from piper_tts import PiperVoice      # piper-tts >= 1.9
        except ImportError:                       # older releases used the 'piper' module name
            from piper import PiperVoice  # type: ignore
        if not Path(voice_path).exists():
            raise FileNotFoundError(
                f"Piper voice not found: {voice_path}. Download it with:\n"
                f"  python -m piper_tts.download_voices en_GB-alba-medium --download-dir voices"
            )
        self.voice = PiperVoice.load(voice_path, use_cuda=use_cuda)

    def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        chunks = list(self.voice.synthesize(text))
        if not chunks:
            return np.zeros(0, dtype=np.float32), 22050
        sr = chunks[0].sample_rate
        audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
        return audio, sr


class SapiTTS:
    """Windows built-in voice. Renders to a temporary WAV so it plays through the same path as Piper."""

    name = "sapi"

    def __init__(self, rate: int = 185):
        import pyttsx3

        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", rate)

    def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        import soundfile as sf

        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            self.engine.save_to_file(text, path)
            self.engine.runAndWait()
            audio, sr = sf.read(path, dtype="float32", always_2d=True)
            return audio.mean(axis=1), sr
        finally:
            try:
                os.remove(path)
            except OSError:
                pass


def build_tts(cfg: TtsConfig) -> Tuple[TtsEngine, "TtsEngine | None"]:
    """Return (primary, fallback). Fallback is SAPI when the primary is Piper."""
    if cfg.engine == "sapi":
        return SapiTTS(cfg.sapi_rate), None
    try:
        primary: TtsEngine = PiperTTS(cfg.piper_voice, cfg.piper_use_cuda)
    except Exception as exc:
        print(f"[tts] Piper unavailable ({exc}). Using Windows SAPI voice instead.")
        return SapiTTS(cfg.sapi_rate), None
    try:
        fallback = SapiTTS(cfg.sapi_rate)
    except Exception:
        fallback = None
    print(f"[tts] Piper voice loaded: {cfg.piper_voice}" + (" (SAPI fallback ready)" if fallback else ""))
    return primary, fallback
