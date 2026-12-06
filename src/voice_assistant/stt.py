"""Speech-to-text with faster-whisper. Uses an NVIDIA GPU if available, otherwise CPU."""
from __future__ import annotations

import numpy as np

from .config import SttConfig


def _cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


class SpeechToText:
    def __init__(self, cfg: SttConfig):
        from faster_whisper import WhisperModel

        self.cfg = cfg
        device = cfg.device
        if device == "auto":
            device = "cuda" if _cuda_available() else "cpu"

        def compute_type_for(dev: str) -> str:
            if cfg.compute_type != "auto":
                return cfg.compute_type
            return "float16" if dev == "cuda" else "int8"

        try:
            self.model = WhisperModel(cfg.model, device=device, compute_type=compute_type_for(device))
            self.device = device
            if device == "cuda":
                self._warm_up()   # missing cuBLAS/cuDNN DLLs only show up on first use
        except Exception as exc:
            if device != "cuda":
                raise
            print(f"[stt] CUDA failed ({exc.__class__.__name__}: {exc}). Falling back to CPU.")
            self.model = WhisperModel(cfg.model, device="cpu", compute_type=compute_type_for("cpu"))
            self.device = "cpu"
        print(f"[stt] Whisper '{cfg.model}' loaded on {self.device}")

    def _warm_up(self) -> None:
        self.transcribe(np.zeros(16000, dtype=np.float32))

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _info = self.model.transcribe(
            audio,
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            vad_filter=False,               # we have already trimmed the audio with our own VAD
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()
