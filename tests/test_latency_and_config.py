import csv

import pytest

from voice_assistant.config import load_config
from voice_assistant.latency import CSV_COLUMNS, LatencyLogger, TurnTimer


def test_summary_computes_budget():
    t = TurnTimer(turn=1)
    t.mark("speech_end", 10.000)
    t.mark("stt_done", 10.300)
    t.mark("llm_request", 10.310)
    t.mark("llm_first_token", 10.610)
    t.mark("first_sentence", 10.900)
    t.mark("tts_first_audio", 11.050)
    t.mark("playback_start", 11.060)
    t.mark("answer_playback", 11.060)
    s = t.summary()
    assert s["stt_ms"] == 300.0
    assert s["llm_ttft_ms"] == 300.0
    assert s["tts_ttfa_ms"] == 150.0
    assert s["e2e_ms"] == 1060.0
    assert s["e2e_answer_ms"] == 1060.0


def test_first_mark_wins_unless_overwritten():
    t = TurnTimer(turn=1)
    t.mark("playback_start", 1.0)
    t.mark("playback_start", 2.0)
    assert t.get("playback_start") == 1.0
    t.mark("playback_start", 3.0, overwrite=True)
    assert t.get("playback_start") == 3.0


def test_unknown_mark_rejected():
    with pytest.raises(ValueError):
        TurnTimer(turn=1).mark("nonsense")


def test_logger_writes_csv(tmp_path):
    path = tmp_path / "lat.csv"
    log = LatencyLogger(path, "small.en", "llama3.2:3b", "piper")
    t = TurnTimer(turn=1)
    t.mark("speech_end", 0.0)
    t.event("filler_spoken")
    log.write(t)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert rows[0]["events"] == "filler_spoken"
    assert rows[0]["llm_model"] == "llama3.2:3b"


def test_repo_config_loads():
    cfg = load_config("config.yaml")
    assert cfg.audio.sample_rate == 16000
    assert cfg.llm.first_token_soft_timeout_s < cfg.llm.first_token_hard_timeout_s


def test_unknown_config_key_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  modle: typo\n")
    with pytest.raises(ValueError):
        load_config(p)
