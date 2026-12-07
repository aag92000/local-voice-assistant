"""Streaming Silero VAD using the ONNX model bundled with faster-whisper.

faster-whisper ships `silero_vad_v6.onnx`, so we get Silero without installing PyTorch.
Its own wrapper resets the model state on every call, which is fine for whole files
but not for a live microphone, so this class keeps the recurrent state (h, c) and the
64-sample context between 512-sample frames.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

FRAME_SAMPLES = 512        # 32 ms at 16 kHz - the frame size Silero expects
CONTEXT_SAMPLES = 64


def _default_model_path() -> str:
    from faster_whisper.utils import get_assets_path

    assets = get_assets_path()
    for name in sorted(os.listdir(assets), reverse=True):
        if name.startswith("silero_vad") and name.endswith(".onnx"):
            return os.path.join(assets, name)
    raise FileNotFoundError(f"No Silero VAD ONNX model found in {assets}")


class StreamingVAD:
    def __init__(self, model_path: Optional[str] = None):
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(
            model_path or _default_model_path(),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """Return speech probability (0-1) for one 512-sample float32 frame."""
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.shape[0] != FRAME_SAMPLES:
            raise ValueError(f"VAD frame must be {FRAME_SAMPLES} samples, got {frame.shape[0]}")
        x = np.concatenate([self._context, frame])[None, :]
        prob, self._h, self._c = self.session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._context = frame[-CONTEXT_SAMPLES:].copy()
        return float(np.asarray(prob).reshape(-1)[0])


class Endpointer:
    """Turns per-frame speech probabilities into 'speech started' / 'speech ended' decisions."""

    def __init__(self, threshold: float, min_silence_ms: int, sample_rate: int = 16000):
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01)   # hysteresis, as in Silero's own iterator
        frame_ms = FRAME_SAMPLES / sample_rate * 1000
        # round up, so the wait is never shorter than configured
        self.silence_frames_needed = max(1, math.ceil(min_silence_ms / frame_ms - 1e-9))
        self.triggered = False
        self._silent_frames = 0

    def update(self, prob: float) -> Optional[str]:
        if not self.triggered:
            if prob >= self.threshold:
                self.triggered = True
                self._silent_frames = 0
                return "start"
            return None
        if prob < self.neg_threshold:
            self._silent_frames += 1
            if self._silent_frames >= self.silence_frames_needed:
                self.triggered = False
                self._silent_frames = 0
                return "end"
        else:
            self._silent_frames = 0
        return None
