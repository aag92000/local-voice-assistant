"""Per-turn latency budget: timestamps for every stage, written to CSV.

The numbers that matter:
  stt_ms           end of speech detected -> transcript ready
  llm_ttft_ms      request sent to Ollama  -> first token received
  first_sentence_ms request sent           -> first complete sentence ready for TTS
  tts_ttfa_ms      first sentence ready    -> its audio is ready to play
  e2e_ms           end of speech detected -> first audio starts playing  (what the user feels)
  e2e_answer_ms    end of speech detected -> first audio of the real answer (differs if a filler was spoken)
"""
from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

MARKS = (
    "speech_end",        # VAD decided the user stopped speaking (or replay/text input arrived)
    "stt_done",          # transcript available
    "llm_request",       # request sent to Ollama
    "llm_first_token",   # first token streamed back
    "first_sentence",    # first sentence handed to TTS
    "tts_first_audio",   # first sentence synthesised
    "playback_start",    # first audio (filler or answer) sent to the speaker
    "answer_playback",   # first audio of the actual answer sent to the speaker
    "llm_done",          # final token received
    "turn_end",          # all audio finished playing
)

CSV_COLUMNS = [
    "timestamp", "turn", "mode", "stt_model", "llm_model", "tts_engine",
    "stt_ms", "llm_ttft_ms", "first_sentence_ms", "tts_ttfa_ms", "e2e_ms", "e2e_answer_ms",
    "llm_total_ms", "turn_total_ms", "llm_tokens", "llm_tokens_per_s", "net_rtt_ms",
    "events", "transcript", "reply",
]


def _ms(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round((b - a) * 1000, 1)


@dataclass
class TurnTimer:
    turn: int
    mode: str = "live"
    marks: Dict[str, float] = field(default_factory=dict)
    events: list = field(default_factory=list)   # e.g. "filler_spoken", "llm_timeout"
    transcript: str = ""
    reply: str = ""
    llm_tokens: Optional[int] = None
    llm_eval_s: Optional[float] = None
    net_rtt_ms: Optional[float] = None    # iPad client only: last measured WebSocket round trip
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def mark(self, name: str, when: Optional[float] = None, overwrite: bool = False) -> None:
        if name not in MARKS:
            raise ValueError(f"Unknown latency mark: {name}")
        with self._lock:
            if overwrite or name not in self.marks:
                self.marks[name] = time.perf_counter() if when is None else when

    def event(self, name: str) -> None:
        with self._lock:
            self.events.append(name)

    def get(self, name: str) -> Optional[float]:
        return self.marks.get(name)

    def summary(self) -> dict:
        m = self.get
        tps = None
        if self.llm_tokens and self.llm_eval_s:
            tps = round(self.llm_tokens / self.llm_eval_s, 1)
        return {
            "stt_ms": _ms(m("speech_end"), m("stt_done")),
            "llm_ttft_ms": _ms(m("llm_request"), m("llm_first_token")),
            "first_sentence_ms": _ms(m("llm_request"), m("first_sentence")),
            "tts_ttfa_ms": _ms(m("first_sentence"), m("tts_first_audio")),
            "e2e_ms": _ms(m("speech_end"), m("playback_start")),
            "e2e_answer_ms": _ms(m("speech_end"), m("answer_playback")),
            "llm_total_ms": _ms(m("llm_request"), m("llm_done")),
            "turn_total_ms": _ms(m("speech_end"), m("turn_end")),
            "llm_tokens": self.llm_tokens,
            "llm_tokens_per_s": tps,
            "net_rtt_ms": None if self.net_rtt_ms is None else round(self.net_rtt_ms, 1),
        }

    def pretty(self) -> str:
        s = self.summary()

        def f(v):
            return "  -  " if v is None else f"{v:>6.0f}"

        line = (
            f"[turn {self.turn}] STT {f(s['stt_ms'])} ms | LLM TTFT {f(s['llm_ttft_ms'])} ms | "
            f"TTS first audio {f(s['tts_ttfa_ms'])} ms | END-TO-END {f(s['e2e_ms'])} ms"
        )
        if s["e2e_answer_ms"] is not None and s["e2e_answer_ms"] != s["e2e_ms"]:
            line += f" (answer at {s['e2e_answer_ms']:.0f} ms)"
        if s["llm_tokens_per_s"]:
            line += f" | {s['llm_tokens_per_s']} tok/s"
        if s["net_rtt_ms"] is not None:
            line += f" | network RTT {s['net_rtt_ms']:.0f} ms"
        if self.events:
            line += f" | events: {','.join(self.events)}"
        return line


class LatencyLogger:
    """Appends one row per turn to a CSV file."""

    def __init__(self, path: str | Path, stt_model: str, llm_model: str, tts_engine: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.meta = {"stt_model": stt_model, "llm_model": llm_model, "tts_engine": tts_engine}
        if self.path.exists():
            with self.path.open(newline="", encoding="utf-8") as fh:
                header = next(csv.reader(fh), None)
            if header != CSV_COLUMNS:
                # Columns changed in a newer version: keep the old log rather than corrupt it.
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.path.rename(self.path.with_name(f"{self.path.stem}_old_{stamp}{self.path.suffix}"))
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(CSV_COLUMNS)

    def write(self, timer: TurnTimer) -> None:
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "turn": timer.turn,
            "mode": timer.mode,
            **self.meta,
            **timer.summary(),
            "events": ";".join(timer.events),
            "transcript": timer.transcript,
            "reply": timer.reply,
        }
        with self.path.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=CSV_COLUMNS).writerow(row)
