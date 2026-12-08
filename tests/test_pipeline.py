"""Failure-mode tests for the pipeline using fake STT / LLM / TTS components.

Each test corresponds to a row in docs/FMEA.md, so the failure-mode analysis
has executable evidence behind it.
"""
import queue
import threading
import time

import numpy as np

from voice_assistant.config import Config
from voice_assistant.latency import TurnTimer
from voice_assistant.llm import Done, Failed, Token
from voice_assistant.pipeline import Assistant


class FakeLLM:
    def __init__(self, script):
        self.script = script          # list of (delay_s, item)
        self.history = []

    def stream(self, user_text, cancel, context=None):
        self.last_prompt, self.last_context = user_text, context
        q = queue.Queue()

        def run():
            for delay, item in self.script:
                time.sleep(delay)
                if cancel.is_set():
                    return
                q.put(item)

        threading.Thread(target=run, daemon=True).start()
        return q

    def remember(self, user_text, reply):
        self.history += [user_text, reply]


class FakeTTS:
    name = "fake"

    def __init__(self, fail=False, delay=0.0):
        self.fail, self.delay, self.spoken = fail, delay, []

    def synthesize(self, text):
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("tts crashed")
        self.spoken.append(text)
        return np.zeros(160, dtype=np.float32), 16000


class FakeSpeaker:
    def __init__(self):
        self.clips = 0

    def play(self, audio, sr, on_start=None, text=""):
        if on_start:
            on_start()
        self.clips += 1

    def stop(self):
        pass


class FakeSTT:
    def __init__(self, text="", delay=0.0, fail=False):
        self.text, self.delay, self.fail = text, delay, fail

    def transcribe(self, audio):
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("stt crashed")
        return self.text


def make(script=(), tts=None, fallback=None, stt=None, **llm_overrides):
    cfg = Config()
    cfg.llm.first_token_soft_timeout_s = 0.2
    cfg.llm.first_token_hard_timeout_s = 0.6
    cfg.llm.inter_token_timeout_s = 0.3
    cfg.stt.timeout_s = 0.3
    for k, v in llm_overrides.items():
        setattr(cfg.llm, k, v)
    tts = tts or FakeTTS()
    a = Assistant(cfg, stt or FakeSTT("hello"), FakeLLM(list(script)), tts, fallback, FakeSpeaker(), verbose=False)
    timer = TurnTimer(turn=1)
    timer.mark("speech_end")
    timer.mark("stt_done")
    return a, tts, timer


def tokens(text, delay=0.01):
    return [(delay, Token(text[i:i + 4])) for i in range(0, len(text), 4)]


def test_normal_turn_streams_sentences_and_records_budget():
    a, tts, timer = make(tokens("Bristol is a city in England. It sits on the River Avon.") + [(0, Done(15, 0.5))])
    reply = a.respond("where is bristol", timer)
    assert reply == "Bristol is a city in England. It sits on the River Avon."
    assert tts.spoken == ["Bristol is a city in England.", "It sits on the River Avon."]
    s = timer.summary()
    assert s["llm_ttft_ms"] is not None and s["e2e_answer_ms"] is not None
    assert s["llm_tokens_per_s"] == 30.0
    assert timer.events == []
    assert a.llm.history == ["where is bristol", reply]


def test_first_sentence_spoken_before_llm_finishes():
    a, tts, timer = make(tokens("This is the first sentence. ") + [(0.4, Token("Second part."))] + [(0, Done())],
                         inter_token_timeout_s=1.0)
    a.respond("q", timer)
    assert timer.get("tts_first_audio") < timer.get("llm_done")


def test_slow_first_token_speaks_filler_then_answer():
    a, tts, timer = make([(0.35, Token("Here is the answer you wanted."))] + [(0, Done())])
    a.respond("q", timer)
    assert "filler_spoken" in timer.events
    assert tts.spoken[0] == a.cfg.fallback_phrases.filler
    assert tts.spoken[-1] == "Here is the answer you wanted."
    # perceived latency (filler) is shorter than time to the real answer
    assert timer.summary()["e2e_ms"] < timer.summary()["e2e_answer_ms"]


def test_no_first_token_times_out_with_apology():
    a, tts, timer = make([(5, Token("too late"))])
    t0 = time.perf_counter()
    reply = a.respond("q", timer)
    assert time.perf_counter() - t0 < 1.5
    assert {"filler_spoken", "llm_timeout"} <= set(timer.events)
    assert tts.spoken[-1] == a.cfg.fallback_phrases.llm_failed
    assert reply == ""
    assert a.llm.history == []


def test_stream_stall_mid_answer_is_handled():
    a, tts, timer = make(tokens("The first sentence arrives fine. Then it") + [(5, Token(" never ends"))])
    a.respond("q", timer)
    assert "llm_stalled" in timer.events
    assert tts.spoken == ["The first sentence arrives fine.", "Then it", a.cfg.fallback_phrases.llm_stalled]


def test_llm_error_gives_spoken_apology():
    a, tts, timer = make([(0.01, Failed(ConnectionError("ollama down")))])
    a.respond("q", timer)
    assert "llm_error" in timer.events
    assert tts.spoken == [a.cfg.fallback_phrases.llm_failed]


def test_tts_failure_switches_to_fallback_voice():
    fallback = FakeTTS()
    a, tts, timer = make(tokens("This answer must still be heard.") + [(0, Done())],
                         tts=FakeTTS(fail=True), fallback=fallback)
    a.respond("q", timer)
    assert "tts_fallback" in timer.events
    assert fallback.spoken == ["This answer must still be heard."]
    assert a.speaker.clips == 1


def test_stt_empty_prompts_user_to_repeat():
    a, tts, timer = make(stt=FakeSTT(""))
    assert a.transcribe(np.zeros(16000, dtype=np.float32), timer) is None
    assert "stt_empty" in timer.events
    assert tts.spoken == [a.cfg.fallback_phrases.stt_empty]


def test_stt_timeout_is_bounded():
    a, tts, timer = make(stt=FakeSTT("late", delay=2))
    t0 = time.perf_counter()
    assert a.transcribe(np.zeros(16000, dtype=np.float32), timer) is None
    assert time.perf_counter() - t0 < 1.0
    assert "stt_timeout" in timer.events


def test_stt_crash_is_handled():
    a, tts, timer = make(stt=FakeSTT(fail=True))
    assert a.transcribe(np.zeros(16000, dtype=np.float32), timer) is None
    assert "stt_error" in timer.events


class BrokenSpeaker(FakeSpeaker):
    def play(self, audio, sr, on_start=None, text=""):
        raise OSError("Error opening OutputStream: Invalid sample rate")


def test_speaker_failure_does_not_crash_turn():
    a, tts, timer = make(tokens("The reply is still produced. And printed.") + [(0, Done())])
    a.speaker = BrokenSpeaker()
    reply = a.respond("q", timer)
    assert reply == "The reply is still produced. And printed."
    assert timer.events.count("playback_error") == 1
    a.say("Hello.", timer)   # fixed phrases must not raise either


def test_no_filler_if_answer_arrives_before_soft_timeout():
    a, tts, timer = make([(0.35, Token("A quick enough answer here."))] + [(0, Done())],
                         first_token_soft_timeout_s=0.5, first_token_hard_timeout_s=1.0)
    a.respond("q", timer)
    assert "filler_spoken" not in timer.events
    assert a.cfg.fallback_phrases.filler not in tts.spoken


def test_default_timings_match_requirements():
    from voice_assistant.config import load_config

    cfg = load_config("config.yaml")
    assert cfg.llm.first_token_soft_timeout_s >= 10      # "Give me a moment" no sooner than 10 s
    assert cfg.vad.min_silence_ms >= 2000                # 2 s of silence before the question is sent
