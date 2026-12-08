"""Watch mode: the assistant comments out loud when the camera scene changes.

    python -m voice_assistant --watch [--camera recordings/desk.mp4] [--show]

Each change event becomes one short prompt to the language model; the reply is
spoken through the normal pipeline. The latency budget per event is logged to
logs/vision_latency.csv:

    detect_ms       YOLO inference time on the frame that confirmed the change
    confirm_ms      change first seen -> accepted after debounce (mostly `vision.debounce_s`)
    llm_ttft_ms     prompt sent -> first token
    tts_ttfa_ms     first sentence -> its audio ready
    e2e_ms          change first seen -> first audio playing (what the user experiences)
"""
from __future__ import annotations

import csv
import dataclasses
import queue

from datetime import datetime
from pathlib import Path

from .config import Config
from .latency import TurnTimer
from .vision import SceneEvent, VisionWatcher

VISION_COLUMNS = ["timestamp", "event", "model", "imgsz", "detect_fps", "detect_ms", "confirm_ms",
                  "llm_ttft_ms", "tts_ttfa_ms", "e2e_ms", "events", "change", "reply"]


def _ms(a, b):
    return None if a is None or b is None else round((b - a) * 1000, 1)


class VisionLatencyLogger:
    def __init__(self, path: str, model: str, imgsz: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.meta = {"model": model, "imgsz": imgsz}
        if self.path.exists():
            with self.path.open(newline="", encoding="utf-8") as fh:
                if next(csv.reader(fh), None) != VISION_COLUMNS:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    self.path.rename(self.path.with_name(f"{self.path.stem}_old_{stamp}{self.path.suffix}"))
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(VISION_COLUMNS)

    def write(self, event: SceneEvent, timer: TurnTimer, fps: float) -> dict:
        m = timer.get
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "event": event.kind,
            **self.meta,
            "detect_fps": round(fps, 1),
            "detect_ms": round(event.infer_ms, 1),
            "confirm_ms": _ms(event.first_seen, event.confirmed),
            "llm_ttft_ms": _ms(m("llm_request"), m("llm_first_token")),
            "tts_ttfa_ms": _ms(m("first_sentence"), m("tts_first_audio")),
            "e2e_ms": _ms(event.first_seen, m("playback_start")),
            "events": ";".join(timer.events),
            "change": event.describe(),
            "reply": timer.reply,
        }
        with self.path.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=VISION_COLUMNS).writerow(row)
        return row


def commentary_prompt(event: SceneEvent, scene: str) -> str:
    return f"What changed: {event.describe()}\nWhat is in view now: {scene}"


def merge_events(older: SceneEvent, newer: SceneEvent) -> SceneEvent:
    """Two changes that queued up while the assistant was busy become one comment."""
    if older.kind == "change" and newer.kind == "change":
        return SceneEvent("change", older.before, newer.after, older.first_seen, newer.confirmed,
                          newer.infer_ms)
    return newer


def handle_event(event: SceneEvent, scene: str, assistant, logger: VisionLatencyLogger, n: int,
                 fps: float, mode: str = "vision", skipped: int = 0, verbose: bool = True) -> dict:
    """Speak one comment for one scene event, and log its latency. Shared by --watch and the iPad."""
    timer = TurnTimer(turn=n, mode=mode)
    timer.mark("speech_end", when=event.first_seen)
    timer.mark("stt_done", when=event.confirmed)
    if skipped:
        timer.event(f"coalesced_{skipped}")
    if verbose:
        print(f"\n[vision] {event.describe()}")
    if event.kind != "change":
        assistant.say(event.describe(), timer)
        timer.reply = event.describe()
    else:
        if verbose:
            print("Assistant: ", end="", flush=True)
        reply = assistant.respond(commentary_prompt(event, scene), timer)
        if verbose:
            print(reply or "(no reply)")
    row = logger.write(event, timer, fps)
    if verbose:
        print(f"[event {n}] detect {row['detect_ms']} ms @ {row['detect_fps']} fps | "
              f"confirm {row['confirm_ms']} ms | LLM TTFT {row['llm_ttft_ms']} ms | "
              f"END-TO-END {row['e2e_ms']} ms")
    return row


def run_watch(cfg: Config, watcher: VisionWatcher, assistant, logger: VisionLatencyLogger,
              stop_when_finished: bool = True, max_events: int | None = None) -> int:
    """Speak a short comment for each scene change until Ctrl+C (or the replay video ends)."""
    handled = 0
    try:
        while max_events is None or handled < max_events:
            try:
                event = watcher.events.get(timeout=0.5)
            except queue.Empty:
                if stop_when_finished and watcher.finished and watcher.events.empty():
                    break
                continue
            # If several changes queued up while we were talking, only the newest matters.
            skipped = 0
            while True:
                try:
                    event = merge_events(event, watcher.events.get_nowait())
                    skipped += 1
                except queue.Empty:
                    break
            handled += 1
            handle_event(event, watcher.describe(), assistant, logger, handled, watcher.fps,
                         skipped=skipped)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        watcher.stop()
    return handled


def commentary_llm_config(cfg: Config):
    """Same model as the assistant, with the narrator prompt and no conversation memory."""
    return dataclasses.replace(cfg.llm, system_prompt=cfg.vision.commentary_prompt,
                               max_history_turns=0, num_predict=60)
