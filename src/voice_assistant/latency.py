"""Per-turn latency budget: timestamps for every stage, written to CSV.

The numbers that matter:
  stt_ms           end of speech detected -> transcript ready
  llm_ttft_ms      request sent to Ollama  -> first token received
  first_sentence_ms request sent           -> first complete sentence ready for TTS
  tts_ttfa_ms      first sentence ready    -> its audio is ready to play
  e2e_ms           end of speech detected -> first audio starts playing  (what the user feels)
  e2e_answer_ms    end of speech detected -> first audio of the real answer (differs if a filler was spoken)

With the camera on (Phase 5):
  context_age_ms             how old the camera picture was when it was given to the model
  context_to_first_token_ms  camera context ready -> model's first token
  context_to_reply_ms        camera context ready -> model's complete reply
Text on screen:
  text_display_ms   first sentence ready -> shown on screen (console, or the web page's own clock)
  reply_display_ms  model finished -> complete reply shown on screen
  e2e_text_ms       end of speech detected -> first words of the answer on screen
"""
from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from .faces import redact

MARKS = (
    "speech_end",        # VAD decided the user stopped speaking (or replay/text input arrived)
    "stt_done",          # transcript available
    "context_ready",     # extra context (the camera view) built for this request
    "llm_request",       # request sent to Ollama
    "llm_first_token",   # first token streamed back
    "first_sentence",    # first sentence handed to TTS
    "tts_first_audio",   # first sentence synthesised
    "playback_start",    # first audio (filler or answer) sent to the speaker
    "answer_playback",   # first audio of the actual answer sent to the speaker
    "llm_done",          # final token received
    "text_shown",        # first sentence of the answer displayed on screen
    "reply_shown",       # complete answer displayed on screen
    "turn_end",          # all audio finished playing
)

CSV_COLUMNS = [
    "timestamp", "build", "turn", "mode", "stt_model", "llm_model", "tts_engine",
    "stt_ms", "llm_ttft_ms", "first_sentence_ms", "tts_ttfa_ms", "e2e_ms", "e2e_answer_ms",
    "llm_total_ms", "turn_total_ms", "llm_tokens", "llm_tokens_per_s",
    "llm_prompt_tokens", "llm_prompt_ms", "llm_load_ms", "net_rtt_ms",
    "context_age_ms", "context_to_first_token_ms", "context_to_reply_ms",
    "text_display_ms", "reply_display_ms", "e2e_text_ms",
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
    llm_prompt_tokens: Optional[int] = None     # Ollama: prompt tokens processed (not cached)
    llm_prompt_s: Optional[float] = None        # Ollama: time to process them
    llm_load_s: Optional[float] = None          # Ollama: time to load the model, if it had to
    net_rtt_ms: Optional[float] = None    # iPad client only: last measured WebSocket round trip
    context_frame_time: Optional[float] = None   # capture time of the camera picture used as context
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
            "llm_prompt_tokens": self.llm_prompt_tokens,
            "llm_prompt_ms": None if self.llm_prompt_s is None else round(self.llm_prompt_s * 1000, 1),
            "llm_load_ms": None if self.llm_load_s is None else round(self.llm_load_s * 1000, 1),
            "net_rtt_ms": None if self.net_rtt_ms is None else round(self.net_rtt_ms, 1),
            "context_age_ms": _ms(self.context_frame_time, m("context_ready")),
            "context_to_first_token_ms": _ms(m("context_ready"), m("llm_first_token")),
            "context_to_reply_ms": _ms(m("context_ready"), m("llm_done")),
            "text_display_ms": _ms(m("first_sentence"), m("text_shown")),
            "reply_display_ms": _ms(m("llm_done"), m("reply_shown")),
            "e2e_text_ms": _ms(m("speech_end"), m("text_shown")),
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
        if s["context_to_first_token_ms"] is not None:
            age = f"view {s['context_age_ms']:.0f} ms old, " if s["context_age_ms"] is not None else ""
            line += (f"\n         camera: {age}context -> first token {s['context_to_first_token_ms']:.0f} ms"
                     + (f", -> full reply {s['context_to_reply_ms']:.0f} ms"
                        if s["context_to_reply_ms"] is not None else ""))
        if s["text_display_ms"] is not None:
            line += (f"\n         screen: first words shown {s['text_display_ms']:.0f} ms after ready"
                     + (f", full reply {s['reply_display_ms']:.0f} ms after the model finished"
                        if s["reply_display_ms"] is not None else "")
                     + (f" (question to first words {s['e2e_text_ms']:.0f} ms)" if s["e2e_text_ms"] else ""))
        if self.events:
            line += f" | events: {','.join(self.events)}"
        return line


def build_label(cfg=None) -> str:
    """Which code and settings produced a log row, so runs can be compared later
    (scripts/compare_runs.py groups by it). E.g. '0.4.0+24cd213 llm=llama3.2:3b ctx=2048 stt=base.en yolo=480@8'."""
    import subprocess

    from . import __version__

    label = __version__
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                timeout=3, cwd=Path(__file__).resolve().parent).stdout.strip()
        if commit:
            label += "+" + commit
    except Exception:  # noqa: BLE001 - no git: the version alone will do
        pass
    if cfg is not None:
        label += f" llm={cfg.llm.model} ctx={cfg.llm.num_ctx or 'default'} stt={cfg.stt.model} yolo={cfg.vision.imgsz}@{cfg.vision.max_fps:g}"
    return label


def console_text_printer(prefix: str = "Assistant: "):
    """An Assistant.on_text hook for the console: prints each sentence the moment it is ready
    and records when the first words and the full reply appeared on screen."""

    def on_text(sentence: Optional[str], timer: "TurnTimer") -> None:
        if sentence is None:
            print(flush=True)
            timer.mark("reply_shown")
            return
        if timer.get("text_shown") is None:
            print(prefix + sentence, end="", flush=True)
            timer.mark("text_shown")
        else:
            print(" " + sentence, end="", flush=True)

    return on_text


class CsvLog:
    """A CSV log file that can never stop the assistant.

    Windows locks a file while another program (typically Excel) has it open, so renaming or
    appending can fail. Instead of crashing, the log moves to a new file next to the original,
    say so once on the console, and carries on: no row is lost.
    """

    def __init__(self, path: str | Path, columns: list):
        self.columns = columns
        self.requested = Path(path)
        self.requested.parent.mkdir(parents=True, exist_ok=True)
        self.path = self._prepare(self.requested)

    def _alternative(self, reason: Exception) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        alt = self.requested.with_name(f"{self.requested.stem}_{stamp}{self.requested.suffix}")
        print(f"[log] {self.requested} is locked ({reason.__class__.__name__}), probably open in Excel or "
              f"another running copy of the assistant. Logging to {alt} instead. Close the file to use "
              f"the usual name next time.")
        self._write_header(alt)
        return alt

    def _write_header(self, path: Path) -> None:
        if not path.exists():
            with path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(self.columns)

    def _prepare(self, path: Path) -> Path:
        try:
            if path.exists():
                with path.open(newline="", encoding="utf-8") as fh:
                    header = next(csv.reader(fh), None)
                if header == self.columns:
                    return path
                # Columns changed in a newer version: keep the old log rather than corrupt it.
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                path.rename(path.with_name(f"{path.stem}_old_{stamp}{path.suffix}"))
            self._write_header(path)
            return path
        except OSError as exc:
            return self._alternative(exc)

    def append(self, row: dict) -> None:
        try:
            with self.path.open("a", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=self.columns).writerow(row)
        except OSError as exc:
            if self.path != self.requested:      # already on the fallback file: give up quietly
                return
            self.path = self._alternative(exc)   # file was opened in Excel while we were running
            self.append(row)


class LatencyLogger:
    """Appends one row per turn to a CSV file."""

    def __init__(self, path: str | Path, stt_model: str, llm_model: str, tts_engine: str, build: str = ""):
        self.log = CsvLog(path, CSV_COLUMNS)
        self.meta = {"stt_model": stt_model, "llm_model": llm_model, "tts_engine": tts_engine, "build": build}

    @property
    def path(self) -> Path:
        return self.log.path

    def write(self, timer: TurnTimer) -> None:
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "turn": timer.turn,
            "mode": timer.mode,
            **self.meta,
            **timer.summary(),
            "events": ";".join(timer.events),
            "transcript": redact(timer.transcript),       # names of enrolled people -> "known person"
            "reply": redact(timer.reply),
        }
        self.log.append(row)
