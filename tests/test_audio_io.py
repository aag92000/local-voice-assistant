"""Speaker sample-rate fallback, using a fake 'sounddevice' module (no audio hardware needed)."""
import sys
import types

import numpy as np

from voice_assistant.audio_io import Speaker, resample_linear
from voice_assistant.config import AudioConfig


class FakeSD(types.ModuleType):
    class PortAudioError(Exception):
        pass

    def __init__(self, accepted_rate):
        super().__init__("sounddevice")
        self.accepted_rate = accepted_rate
        self.played = []

    def play(self, audio, rate, device=None):
        if rate != self.accepted_rate:
            raise self.PortAudioError("Error opening OutputStream: Invalid sample rate [PaErrorCode -9997]")
        self.played.append((len(audio), rate))

    def wait(self):
        pass

    def query_devices(self, device, kind):
        return {"default_samplerate": float(self.accepted_rate)}


def test_resamples_when_device_rejects_rate(monkeypatch):
    sd = FakeSD(accepted_rate=48000)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    spk = Speaker(AudioConfig())
    spk.play(np.zeros(22050, dtype=np.float32), 22050)    # 1 s of Piper audio
    spk.play(np.zeros(11025, dtype=np.float32), 22050)    # later clips go straight to 48 kHz
    assert sd.played == [(48000, 48000), (24000, 48000)]


def test_plays_directly_when_rate_supported(monkeypatch):
    sd = FakeSD(accepted_rate=22050)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    Speaker(AudioConfig()).play(np.zeros(100, dtype=np.float32), 22050)
    assert sd.played == [(100, 22050)]


def test_resample_preserves_duration():
    out = resample_linear(np.ones(22050, dtype=np.float32), 22050, 44100)
    assert out.shape == (44100,) and out.dtype == np.float32
