"""Watch mode: the assistant comments out loud when the camera scene changes.

    python -m voice_assistant --watch [--camera recordings/desk.mp4] [--show]

Each change event becomes one short prompt to the language model; the reply is
spoken through the normal pipeline. The latency budget per event is logged to
logs/vision_latency.csv:

    uplink_ms       frame captured -> arrived at the PC (iPad camera: the Wi-Fi trip; webcam: 0)
    wait_ms         arrived -> YOLO started on it (JPEG decode + waiting for the detector)
    frame_to_yolo_ms  captured -> YOLO started (uplink + wait)
    detect_ms       YOLO inference time on the frame that confirmed the change
    confirm_ms      change first seen -> accepted after debounce (mostly `vision.debounce_s`)
    context_to_first_token_ms  scene prompt ready -> narrator model's first token
    llm_ttft_ms     prompt sent -> first token
    tts_ttfa_ms     first sentence -> its audio ready
    text_display_ms first sentence ready -> shown on screen
    e2e_text_ms     change first seen -> comment text on screen
    e2e_ms          change first seen -> first audio playing (what the user experiences)
"""
from __future__ import annotations

import dataclasses
import queue
import re
import time

from datetime import datetime
from pathlib import Path

from .config import Config
from .faces import redact
from .latency import CsvLog, TurnTimer
from .vision import SceneEvent, VisionWatcher, plural

VISION_COLUMNS = ["timestamp", "build", "event", "model", "imgsz", "detect_fps", "uplink_ms", "wait_ms",
                  "frame_to_yolo_ms", "detect_ms", "confirm_ms", "context_to_first_token_ms",
                  "llm_ttft_ms", "llm_prompt_tokens", "llm_prompt_ms", "llm_load_ms", "tts_ttfa_ms", "text_display_ms", "e2e_text_ms", "e2e_ms",
                  "events", "change", "reply"]


def _ms(a, b):
    return None if a is None or b is None else round((b - a) * 1000, 1)


class VisionLatencyLogger:
    def __init__(self, path: str, model: str, imgsz: int, build: str = ""):
        self.log = CsvLog(path, VISION_COLUMNS)
        self.meta = {"model": model, "imgsz": imgsz, "build": build}

    @property
    def path(self) -> Path:
        return self.log.path

    def write(self, event: SceneEvent, timer: TurnTimer, fps: float) -> dict:
        m = timer.get
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "event": event.kind,
            **self.meta,
            "detect_fps": round(fps, 1),
            "uplink_ms": event.frame.get("uplink_ms"),
            "wait_ms": event.frame.get("wait_ms"),
            "frame_to_yolo_ms": event.frame.get("frame_to_yolo_ms"),
            "detect_ms": round(event.infer_ms, 1),
            "confirm_ms": _ms(event.first_seen, event.confirmed),
            "context_to_first_token_ms": _ms(m("context_ready"), m("llm_first_token")),
            "llm_ttft_ms": _ms(m("llm_request"), m("llm_first_token")),
            "llm_prompt_tokens": timer.llm_prompt_tokens,
            "llm_prompt_ms": None if timer.llm_prompt_s is None else round(timer.llm_prompt_s * 1000, 1),
            "llm_load_ms": None if timer.llm_load_s is None else round(timer.llm_load_s * 1000, 1),
            "tts_ttfa_ms": _ms(m("first_sentence"), m("tts_first_audio")),
            "text_display_ms": _ms(m("first_sentence"), m("text_shown")),
            "e2e_text_ms": _ms(event.first_seen, m("text_shown")),
            "e2e_ms": _ms(event.first_seen, m("playback_start")),
            "events": ";".join(timer.events),
            "change": redact(event.describe()),
            "reply": redact(timer.reply),                 # names of enrolled people -> "known person"
        }
        self.log.append(row)
        return row


def commentary_prompt(event: SceneEvent, scene: str = "") -> str:
    """Only the change, which already carries the new counts ("1 cup appeared (1 now)"). The full
    view is left out: it made comments mention objects that hadn't changed, and costs tokens.
    Labelled, because a bare "1 cup appeared (1 now)" was copied back instead of being described."""
    return "Change: " + event.describe()


_WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def _num(n: int) -> str:
    return _WORDS[n] if 0 <= n < len(_WORDS) else str(n)


def _a(name: str) -> str:
    return ("an " if name[0] in "aeiou" else "a ") + name


def _join(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def _people_items(n: int, names, fresh: bool) -> list:
    """n people as list items, named where known: ["Dad"], ["Dad", "another person"], ["two people"]."""
    names = list(names)[:n]
    rest = n - len(names)
    if not names:
        return [_a("person") if n == 1 and fresh else f"{_num(n)} {plural('person', n)}"]
    if rest == 0:
        return names
    return names + ["another person" if rest == 1 else f"{_num(rest)} other people"]


def _people(n: int, names, fresh: bool) -> str:
    return _join(_people_items(n, names, fresh))


def comment_text(event: SceneEvent) -> str:
    """The spoken comment for a scene change, built from the detector's counts alone, so it cannot
    mention anything that wasn't detected. "1 cup appeared (1 now)" -> "A cup appeared.";
    two cups leaving -> "Two cups left; none now." Changes of one kind are grouped into one sentence."""
    if event.kind != "change":
        return event.describe()
    came = [n for n in event.names_after if n not in event.names_before]     # recognised people
    went = [n for n in event.names_before if n not in event.names_after]
    appeared, left, sentences = [], [], []
    for name in sorted(set(event.before) | set(event.after)):
        b, a = event.before.get(name, 0), event.after.get(name, 0)
        person = name == "person"
        if b == 0 and a > 0:
            if person:
                appeared[:0] = _people_items(a, came, True)          # people first: "Dad, Mum and a cup"
            else:
                appeared.append(_a(name) if a == 1 else f"{_num(a)} {plural(name, a)}")
        elif a == 0 and b > 0:
            left.append((name, b))
        elif a > b:
            d = a - b
            if person and came:
                sentences.append(f"{_people(d, came, False)} appeared; {_num(a)} {plural(name, a)} now.")
                continue
            first = f"another {name}" if d == 1 else f"{_num(d)} more {plural(name, d)}"
            sentences.append(f"{first} appeared; {_num(a)} now.")
        elif a < b:
            d = b - a
            if person and went:
                sentences.append(f"{_people(d, went, False)} left; {_num(a)} {plural(name, a)} now.")
                continue
            first = _a(name) if d == 1 else f"{_num(d)} {plural(name, d)}"
            sentences.append(f"{first} left; {_num(a)} now.")
    if appeared:
        sentences.insert(0, f"{_join(appeared)} appeared.")

    def gone(n: str, b: int) -> str:
        if n == "person" and went:
            return _people(b, went, False)
        return f"the {n}" if b == 1 else f"{_num(b)} {plural(n, b)}"

    if len(left) == 1:
        name, b = left[0]
        named = name == "person" and went
        sentences.append(f"{gone(name, b)} left." if b == 1 or named and len(went) >= b
                         else f"{gone(name, b)} left; none now.")
    elif left:
        sentences.append(_join(gone(n, b) for n, b in left) + " left.")
    return " ".join(_cap(s) for s in sentences) or "Nothing changed."


def spoken_part(comment: str) -> str:
    """The sentences of a comment that are spoken: arrivals. Departures ("The book left.",
    "Two cups left; one now.") are only shown as text, so the voice isn't busy with things going."""
    sentences = re.split(r"(?<=\.)\s+", comment.strip())
    return " ".join(s for s in sentences if s and not re.search(r"\bleft\b", s))


def merge_events(older: SceneEvent, newer: SceneEvent) -> SceneEvent:
    """Two changes that queued up while the assistant was busy become one comment, from the
    scene before the first to the scene after the last."""
    if older.kind == "change" and newer.kind == "change":
        return SceneEvent("change", older.before, newer.after, older.first_seen, newer.confirmed,
                          newer.infer_ms, newer.frame, names_before=older.names_before,
                          names_after=newer.names_after)
    if older.kind == "change" and newer.kind == "recognised":
        # A name that arrived while the change waited: say it in the change itself.
        names = tuple(dict.fromkeys(older.names_after + newer.names_after))
        return dataclasses.replace(older, names_after=names)
    if older.kind == "recognised" and newer.kind == "recognised":
        return dataclasses.replace(newer, names_after=tuple(dict.fromkeys(older.names_after + newer.names_after)))
    return newer


def is_no_change(event: SceneEvent) -> bool:
    """Queued changes can cancel out (a cup put down, then picked up): nothing to say."""
    return event.kind == "change" and event.before == event.after


def handle_event(event: SceneEvent, scene: str, assistant, logger: VisionLatencyLogger, n: int,
                 fps: float, mode: str = "vision", skipped: int = 0, verbose: bool = True,
                 frame_time: float | None = None) -> dict:
    """Speak one comment for one scene event, and log its latency. Shared by --watch and the iPad."""
    timer = TurnTimer(turn=n, mode=mode)
    timer.mark("speech_end", when=event.first_seen)
    timer.mark("stt_done", when=event.confirmed)
    if skipped:
        timer.event(f"coalesced_{skipped}")
    if verbose:
        print(f"\n[vision] {event.describe()}")
    vision_cfg = getattr(getattr(assistant, "cfg", None), "vision", None)
    template = getattr(vision_cfg, "commentary", "template") != "llm"
    if event.kind != "change":
        assistant.say(event.describe(), timer)
        timer.reply = event.describe()
    elif template:
        # Built from the detector's counts: no model call, nothing to check, nothing to invent.
        timer.event("template")
        text = comment_text(event)
        assistant.announce(text, timer, speak=spoken_part(text))
        if verbose and assistant.on_text is None:
            print(f"Assistant: {timer.reply}")
    else:
        prompt = commentary_prompt(event, scene)
        timer.mark("context_ready")
        timer.context_frame_time = frame_time
        printing = verbose and assistant.on_text is None
        if printing:
            print("Assistant: ", end="", flush=True)
        from .grounding import GroundingCheck

        # The comment may name what is in view now and anything that just left; counts must match.
        check = GroundingCheck(counts=dict(event.after), also_allowed=set(event.before))
        reply = assistant.respond(prompt, timer, check=check)
        if printing:
            print(reply or "(no reply)")
    row = logger.write(event, timer, fps)
    if verbose:
        print(f"[event {n}] detect {row['detect_ms']} ms @ {row['detect_fps']} fps | "
              f"confirm {row['confirm_ms']} ms | LLM TTFT {row['llm_ttft_ms']} ms | "
              f"END-TO-END {row['e2e_ms']} ms")
        if row["frame_to_yolo_ms"] is not None:
            print(f"          frame -> YOLO {row['frame_to_yolo_ms']} ms (uplink {row['uplink_ms']} ms, "
                  f"wait {row['wait_ms']} ms) | context -> first token {row['context_to_first_token_ms']} ms"
                  f" | text on screen {row['text_display_ms']} ms after ready")
    return row


def run_watch(cfg: Config, watcher: VisionWatcher, assistant, logger: VisionLatencyLogger,
              stop_when_finished: bool = True, max_events: int | None = None) -> int:
    """Speak a short comment for each scene change until Ctrl+C (or the replay video ends)."""
    from .vision import format_stats

    handled = 0
    next_status = time.perf_counter() + 30
    try:
        while max_events is None or handled < max_events:
            try:
                event = watcher.events.get(timeout=0.5)
            except queue.Empty:
                if stop_when_finished and watcher.finished and watcher.events.empty():
                    break
                if time.perf_counter() >= next_status:          # a metrics line every 30 s
                    print(format_stats(watcher.stats()))
                    next_status = time.perf_counter() + 30
                continue
            # If several changes queued up while we were talking, only the newest matters.
            skipped = 0
            while True:
                try:
                    event = merge_events(event, watcher.events.get_nowait())
                    skipped += 1
                except queue.Empty:
                    break
            if is_no_change(event):
                continue
            handled += 1
            snap = watcher.snapshot()
            handle_event(event, watcher.describe(), assistant, logger, handled, watcher.fps,
                         skipped=skipped, frame_time=snap.frame_time if snap else None)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        watcher.stop()
    return handled


def commentary_llm_config(cfg: Config):
    """Same model as the assistant, with the narrator prompt and no conversation memory."""
    return dataclasses.replace(cfg.llm, system_prompt=cfg.vision.commentary_prompt,
                               max_history_turns=0, num_predict=cfg.vision.commentary_max_tokens,
                               temperature=cfg.vision.llm_temperature)
