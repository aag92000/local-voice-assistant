import numpy as np
import pytest

faster_whisper = pytest.importorskip("faster_whisper")

from voice_assistant.vad import FRAME_SAMPLES, Endpointer, StreamingVAD  # noqa: E402


def test_streaming_matches_faster_whisper_batch():
    """Frame-by-frame results must equal faster-whisper's own whole-file computation."""
    from faster_whisper.vad import get_vad_model

    rng = np.random.default_rng(0)
    t = np.arange(FRAME_SAMPLES * 40) / 16000
    audio = (0.3 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t))
             + 0.05 * rng.standard_normal(t.size)).astype(np.float32)

    batch = np.asarray(get_vad_model()(audio)).reshape(-1)
    vad = StreamingVAD()
    stream = np.array([vad(audio[i:i + FRAME_SAMPLES]) for i in range(0, audio.size, FRAME_SAMPLES)])
    np.testing.assert_allclose(stream, batch, atol=1e-4)


def test_silence_is_not_speech():
    vad = StreamingVAD()
    probs = [vad(np.zeros(FRAME_SAMPLES, dtype=np.float32)) for _ in range(20)]
    assert max(probs) < 0.2


def test_endpointer_start_and_end():
    ep = Endpointer(threshold=0.5, min_silence_ms=96)   # 3 frames of silence
    seq = [0.1, 0.9, 0.8, 0.2, 0.2, 0.2, 0.1]
    decisions = [ep.update(p) for p in seq]
    assert decisions == [None, "start", None, None, None, "end", None]


def test_endpointer_brief_pause_does_not_end():
    ep = Endpointer(threshold=0.5, min_silence_ms=96)
    seq = [0.9, 0.1, 0.1, 0.9, 0.1, 0.1]
    assert "end" not in [ep.update(p) for p in seq]
