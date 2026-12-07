"""Microphone capture (with voice activity detection), playback and WAV helpers."""
from __future__ import annotations

import collections
import queue
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .config import AudioConfig, VadConfig
from .vad import FRAME_SAMPLES, Endpointer, StreamingVAD


@dataclass
class Utterance:
    audio: np.ndarray          # float32 mono, 16 kHz
    speech_end: float          # perf_counter() when the end of speech was detected
    duration_s: float


def list_devices() -> str:
    import sounddevice as sd

    return str(sd.query_devices())


class Microphone:
    def __init__(self, audio_cfg: AudioConfig, vad_cfg: VadConfig):
        self.audio_cfg = audio_cfg
        self.vad_cfg = vad_cfg
        self.vad = StreamingVAD()

    def listen(self, on_speech_start=None) -> Optional[Utterance]:
        """Block until one utterance has been spoken. Returns None if interrupted."""
        import sounddevice as sd

        sr = self.audio_cfg.sample_rate
        frames: "queue.Queue[np.ndarray]" = queue.Queue()

        def callback(indata, _frames, _time, status):
            if status:
                # Overflows are logged rather than fatal - audio glitches should not crash the assistant.
                print(f"[mic] {status}")
            frames.put(indata[:, 0].copy())

        pad_frames = max(1, int(self.vad_cfg.speech_pad_ms / 1000 * sr / FRAME_SAMPLES))
        pre_roll: collections.deque = collections.deque(maxlen=pad_frames)
        endpointer = Endpointer(self.vad_cfg.threshold, self.vad_cfg.min_silence_ms, sr)
        max_frames = int(self.vad_cfg.max_utterance_s * sr / FRAME_SAMPLES)
        self.vad.reset()
        speech: list = []

        with sd.InputStream(
            samplerate=sr, channels=1, dtype="float32", blocksize=FRAME_SAMPLES,
            device=self.audio_cfg.input_device, callback=callback,
        ):
            while True:
                frame = frames.get()
                if frame.shape[0] != FRAME_SAMPLES:
                    continue
                decision = endpointer.update(self.vad(frame))
                if not endpointer.triggered and decision != "end":
                    pre_roll.append(frame)
                    continue
                if decision == "start":
                    speech.extend(pre_roll)
                    pre_roll.clear()
                    if on_speech_start:
                        on_speech_start()
                speech.append(frame)
                if decision == "end" or len(speech) >= max_frames:
                    speech_end = time.perf_counter()
                    break

        audio = np.concatenate(speech).astype(np.float32)
        return Utterance(audio=audio, speech_end=speech_end, duration_s=len(audio) / sr)


class Speaker:
    """Plays float32 audio arrays, blocking until each finishes.

    Many Windows output devices refuse sample rates other than their native one
    (usually 44.1 or 48 kHz), while Piper voices produce 22.05 kHz. If opening the
    stream at the source rate fails, the audio is resampled to the device's own
    default rate and that rate is used for the rest of the session.
    """

    def __init__(self, audio_cfg: AudioConfig, mute: bool = False):
        self.device = audio_cfg.output_device
        self.mute = mute
        self._device_rate: Optional[int] = None   # set once the source rate has been rejected

    def _native_rate(self, sd) -> int:
        info = sd.query_devices(self.device, "output")
        return int(info["default_samplerate"])

    def play(self, audio: np.ndarray, sample_rate: int) -> None:
        if self.mute or audio.size == 0:
            return
        import sounddevice as sd

        if self._device_rate is None:
            try:
                sd.play(audio, sample_rate, device=self.device)
                sd.wait()
                return
            except sd.PortAudioError as exc:
                self._device_rate = self._native_rate(sd)
                if self._device_rate == sample_rate:
                    raise
                print(f"[audio] Speaker rejected {sample_rate} Hz ({exc}); "
                      f"resampling to {self._device_rate} Hz from now on")
        rate = self._device_rate
        sd.play(resample_linear(audio, sample_rate, rate), rate, device=self.device)
        sd.wait()

    def stop(self) -> None:
        if self.mute:
            return
        import sounddevice as sd

        sd.stop()


def resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio.astype(np.float32)
    n_out = int(round(len(audio) * dst_sr / src_sr))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def load_wav_16k_mono(path: str | Path, target_sr: int = 16000) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    return resample_linear(audio, sr, target_sr)


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")
