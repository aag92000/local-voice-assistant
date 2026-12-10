"""Phase 5 tests. Most use fake cameras and detectors, so they need no webcam or YOLO.
The last test runs the real YOLO26 model if its weights are available."""
import csv
import os
import time

import numpy as np
import pytest

from test_pipeline import FakeLLM, FakeSpeaker, FakeTTS, tokens
from voice_assistant.config import Config, VisionConfig
from voice_assistant.llm import Done
from voice_assistant.pipeline import Assistant
from voice_assistant.vision import (ChangeDetector, Detection, FrameSource, SceneEvent, VisionWatcher,
                                    describe_scene, parse_source, plural, summarise, vision_context)
from voice_assistant.watch import VisionLatencyLogger, commentary_llm_config, commentary_prompt, run_watch


def det(name, conf=0.9, x=320, w=100, tid=None):
    return Detection(name, conf, (x - w / 2, 100, x + w / 2, 300), tid)


# ------------------------------------------------------------------ summarising
def test_summarise_counts_positions_and_filters():
    dets = [det("person", x=50), det("person", x=600), det("cup", x=320),
            det("cup", conf=0.3), det("chair", x=300)]
    snap = summarise(dets, 640, 480, 1.0, 40.0, min_conf=0.5, ignore=["chair"])
    assert snap.counts == {"person": 2, "cup": 1}
    assert [o["position"] for o in snap.objects] == ["left", "right", "centre"]


def test_describe_scene_reads_naturally():
    snap = summarise([det("person", x=50), det("person", x=320), det("cup", x=600)], 640, 480, 10.0, 40)
    assert describe_scene(snap, 10.5, 2.0) == \
        "The camera currently sees: 2 people (left, centre); 1 cup (right)."


def test_describe_scene_never_reports_a_stale_view():
    snap = summarise([det("person")], 640, 480, 10.0, 40)
    assert "unavailable" in describe_scene(snap, 13.0, 2.0)
    assert "not produced a picture" in describe_scene(None, 0, 2.0)
    empty = summarise([], 640, 480, 10.0, 40)
    assert describe_scene(empty, 10.1, 2.0) == "The camera sees no recognisable objects."


def test_plural():
    assert (plural("person", 2), plural("bus", 2), plural("cup", 3), plural("cup", 1)) == \
        ("people", "buses", "cups", "cup")


def test_parse_source():
    assert parse_source("0") == 0 and parse_source(1) == 1 and parse_source("clip.mp4") == "clip.mp4"


# ------------------------------------------------------------------ change detection
def test_first_scene_is_baseline_not_event():
    cd = ChangeDetector(debounce_s=1.0, min_interval_s=0)
    assert cd.update({"person": 1}, 0.0) is None
    assert cd.update({"person": 1}, 5.0) is None


def test_flicker_shorter_than_debounce_is_ignored():
    cd = ChangeDetector(debounce_s=1.0, min_interval_s=0)
    cd.update({"person": 1}, 0.0)
    assert cd.update({"person": 1, "cup": 1}, 1.0) is None   # cup appears...
    assert cd.update({"person": 1}, 1.4) is None              # ...and vanishes: no event
    assert cd.update({"person": 1, "cup": 1}, 2.0) is None    # appears again: debounce restarts
    assert cd.update({"person": 1, "cup": 1}, 2.6) is None


def test_lasting_change_fires_once_with_first_seen_time():
    cd = ChangeDetector(debounce_s=1.0, min_interval_s=0)
    cd.update({"person": 1}, 0.0)
    cd.update({"person": 2}, 3.0)
    ev = cd.update({"person": 2}, 4.1)
    assert ev is not None and ev.before == {"person": 1} and ev.after == {"person": 2}
    assert ev.first_seen == 3.0 and ev.confirmed == 4.1
    assert ev.describe() == "1 more person (2 now)"
    assert cd.update({"person": 2}, 5.0) is None


def test_cooldown_delays_but_does_not_lose_a_change():
    cd = ChangeDetector(debounce_s=0.5, min_interval_s=8.0)
    cd.update({}, 0.0)
    cd.update({"cup": 1}, 1.0)
    assert cd.update({"cup": 1}, 2.0) is not None              # first event at t=2
    cd.update({"cup": 2}, 3.0)
    assert cd.update({"cup": 2}, 4.0) is None                  # held, but inside cooldown
    ev = cd.update({"cup": 2}, 10.5)
    assert ev is not None and ev.describe() == "1 more cup (2 now)"


# ------------------------------------------------------------------ camera source
class FakeCap:
    def __init__(self, frames, fps=0):
        self.frames, self.fps = list(frames), fps

    def isOpened(self):
        return True

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def get(self, prop):
        return self.fps

    def release(self):
        pass


def frame(v=0):
    return np.full((48, 64, 3), v, np.uint8)


def test_video_file_source_plays_and_ends():
    src = FrameSource("clip.mp4", opener=lambda s: FakeCap([frame(i) for i in range(5)], fps=100)).start()
    for _ in range(100):
        if src.ended:
            break
        time.sleep(0.02)
    seq, f, _ = src.latest()
    assert src.ended and seq == 5 and f[0, 0, 0] == 4


def test_webcam_source_reconnects_after_unplug():
    opens = []

    def opener(s):
        opens.append(1)
        return FakeCap([frame()] * 3)

    src = FrameSource(0, reconnect_s=0.05, opener=opener).start()
    time.sleep(0.4)
    src.stop()
    assert len(opens) >= 2 and not src.ended


# ------------------------------------------------------------------ watcher
class ScriptedSource:
    """Hands out frames whose pixel value says which detections the fake detector returns."""

    def __init__(self, script, period=0.02):
        self.script, self.period = script, period        # list of scene keys, one per frame
        self.ended, self._t0 = False, None
        self.is_file = True

    def start(self):
        self._t0 = time.perf_counter()
        return self

    def stop(self):
        pass

    def latest(self):
        i = int((time.perf_counter() - self._t0) / self.period)
        if i >= len(self.script):
            self.ended = True
            i = len(self.script) - 1
        f = np.full((480, 640, 3), self.script[i], np.uint8)
        return i, f, self._t0 + i * self.period


class FakeDetector:
    scenes = {0: [], 1: [det("person")], 2: [det("person"), det("person", x=50)], 9: "boom"}

    def detect(self, f):
        out = self.scenes[int(f[0, 0, 0])]
        if out == "boom":
            raise RuntimeError("bad frame")
        return out


def vcfg(**kw):
    c = VisionConfig(debounce_s=0.1, min_event_interval_s=0, stale_after_s=0.5, max_fps=0)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_watcher_emits_change_events_and_survives_bad_frames():
    script = [1] * 10 + [9] * 3 + [2] * 15            # 1 person, three corrupt frames, then 2 people
    w = VisionWatcher(vcfg(), ScriptedSource(script), FakeDetector(), verbose=False).start()
    ev = w.events.get(timeout=3)
    w.stop()
    assert ev.kind == "change" and ev.before == {"person": 1} and ev.after == {"person": 2}
    assert w.errors >= 1
    assert w.snapshot().counts == {"person": 2}


def test_watcher_reports_camera_lost_and_restored():
    class Flaky(ScriptedSource):
        def latest(self):
            i, f, t = super().latest()
            if 8 <= i < 40:                                 # frames stop arriving for a while
                return 7, f, self._t0 + 7 * self.period
            return i, f, t

    w = VisionWatcher(vcfg(stale_after_s=0.2), Flaky([1] * 60), FakeDetector(), verbose=False).start()
    kinds = [w.events.get(timeout=3).kind, w.events.get(timeout=3).kind]
    w.stop()
    assert kinds == ["camera_lost", "camera_restored"]


def test_slow_camera_start_is_not_announced():
    class SlowStart(ScriptedSource):
        def latest(self):
            if time.perf_counter() - self._t0 < 0.3:       # no picture for the first 0.3 s
                return -1, None, 0.0
            return super().latest()

    w = VisionWatcher(vcfg(stale_after_s=0.1), SlowStart([1] * 40), FakeDetector(), verbose=False).start()
    time.sleep(0.7)
    w.stop()
    assert w.events.empty() and w.snapshot().counts == {"person": 1}


# ------------------------------------------------------------------ watch mode end to end
def make_assistant(reply="Someone else just joined you.", commentary="llm"):
    cfg = Config()
    cfg.vision.commentary = commentary
    llm = FakeLLM(tokens(reply) + [(0, Done(6, 0.1))])
    return cfg, Assistant(cfg, None, llm, FakeTTS(), None, FakeSpeaker(), verbose=False), llm


def test_watch_mode_speaks_on_change_and_logs_latency(tmp_path):
    cfg, assistant, llm = make_assistant()
    w = VisionWatcher(vcfg(), ScriptedSource([1] * 10 + [2] * 20), FakeDetector(), verbose=False).start()
    logger = VisionLatencyLogger(tmp_path / "v.csv", "fake", 480)
    assert run_watch(cfg, w, assistant, logger) == 1
    assert llm.last_prompt == "Change: 1 more person (2 now)"          # the change only, with the new count
    rows = list(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))
    assert rows[0]["reply"] == "Someone else just joined you."
    assert float(rows[0]["e2e_ms"]) >= float(rows[0]["confirm_ms"]) > 0


def test_queued_changes_are_coalesced(tmp_path):
    cfg, assistant, llm = make_assistant()
    w = VisionWatcher(vcfg(), ScriptedSource([0]), FakeDetector(), verbose=False)
    w.source.ended = True
    w.events.put(SceneEvent("change", {}, {"person": 1}, 1.0, 1.1))
    w.events.put(SceneEvent("change", {"person": 1}, {"person": 2}, 2.0, 2.1))
    run_watch(cfg, w, assistant, VisionLatencyLogger(tmp_path / "v.csv", "fake", 480), max_events=1)
    assert "2 people appeared (2 now)" in llm.last_prompt          # one comment covering both changes


def test_template_comment_is_spoken_without_the_model(tmp_path):
    cfg, assistant, llm = make_assistant(commentary="template")
    w = VisionWatcher(vcfg(), ScriptedSource([1] * 10 + [2] * 20), FakeDetector(), verbose=False).start()
    logger = VisionLatencyLogger(tmp_path / "v.csv", "fake", 480)
    assert run_watch(cfg, w, assistant, logger) == 1
    assert not hasattr(llm, "last_prompt")                       # the model was never asked
    assert assistant.tts.spoken == ["Another person appeared; two now."]
    row = list(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))[0]
    assert row["reply"] == "Another person appeared; two now." and "template" in row["events"]
    assert row["llm_ttft_ms"] == "" and float(row["e2e_ms"]) >= float(row["confirm_ms"]) > 0


def test_departures_are_shown_not_spoken(tmp_path):
    from voice_assistant.watch import spoken_part

    assert spoken_part("The person left.") == ""
    assert spoken_part("Two cups left; one now.") == ""
    assert spoken_part("A cup appeared. The book left.") == "A cup appeared."
    assert spoken_part("Another person appeared; two now.") == "Another person appeared; two now."

    cfg, assistant, llm = make_assistant(commentary="template")
    shown = []
    import threading

    def on_text(text, timer):                                       # like the iPad: confirms a moment later
        shown.append(text)
        if text:
            threading.Timer(0.1, lambda: timer.mark("text_shown")).start()

    assistant.on_text = on_text
    w = VisionWatcher(vcfg(absence_hold_s=0), ScriptedSource([2] * 10 + [1] * 20), FakeDetector(), verbose=False).start()
    logger = VisionLatencyLogger(tmp_path / "v.csv", "fake", 480)
    assert run_watch(cfg, w, assistant, logger) == 1
    assert assistant.tts.spoken == []                               # nothing said...
    assert "A person left; one now." in shown                       # ...but it is on screen
    row = list(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))[0]
    assert "text_only" in row["events"] and row["e2e_ms"] == "" and row["e2e_text_ms"] != ""


def test_template_comments_match_the_examples():
    from voice_assistant.watch import comment_text

    def say(before, after):
        return comment_text(SceneEvent("change", before, after, 0, 0))

    assert say({}, {"cup": 1}) == "A cup appeared."
    assert say({"cup": 2}, {}) == "Two cups left; none now."
    assert say({"person": 1}, {}) == "The person left."
    assert say({"cup": 1}, {"cup": 2}) == "Another cup appeared; two now."
    assert say({"cup": 3}, {"cup": 1}) == "Two cups left; one now."
    assert say({}, {"apple": 1, "umbrella": 2}) == "An apple and two umbrellas appeared."
    assert say({"bottle": 1, "dining table": 1, "cup": 2}, {"bottle": 1, "chair": 1}) == (
        "A chair appeared. Two cups and the dining table left.")


def test_template_comments_only_name_detected_objects():
    """Every object word in a template comment is one the detector reported before or after."""
    import itertools

    from voice_assistant.grounding import GroundingCheck
    from voice_assistant.watch import comment_text

    names = ["person", "cup", "cell phone", "dining table", "umbrella"]
    for b, a in itertools.product(range(4), repeat=2):
        for name in names:
            before = {name: b} if b else {}
            after = {name: a, "laptop": 1} if a else {"laptop": 1}
            text = comment_text(SceneEvent("change", before, after, 0, 0))
            for sentence in text.split(". "):
                assert not GroundingCheck(counts=after, also_allowed=set(before)).problems(sentence), text


def test_camera_lost_is_announced_without_the_llm(tmp_path):
    cfg, assistant, llm = make_assistant()
    w = VisionWatcher(vcfg(), ScriptedSource([0]), FakeDetector(), verbose=False)
    w.events.put(SceneEvent("camera_lost", {}, {}, 1.0, 1.0))
    run_watch(cfg, w, assistant, VisionLatencyLogger(tmp_path / "v.csv", "fake", 480), max_events=1)
    assert assistant.tts.spoken == ["The camera feed has stopped."]
    assert not hasattr(llm, "last_prompt")


def test_commentary_model_has_no_memory():
    c = commentary_llm_config(Config())
    assert c.max_history_turns == 0 and "camera" in c.system_prompt


def test_commentary_prompt_is_the_change_only():
    ev = SceneEvent("change", {"cup": 2, "laptop": 1}, {"cup": 1, "laptop": 1}, 0, 1)
    p = commentary_prompt(ev, "The camera currently sees: 1 cup (left); 1 laptop (centre).")
    assert p == "Change: 1 fewer cup (1 now)"          # unchanged objects (the laptop) are left out


# ------------------------------------------------------------------ questions with the camera on
def test_questions_get_the_current_view_as_context():
    cfg, assistant, llm = make_assistant("I can see two people.")
    w = VisionWatcher(vcfg(), ScriptedSource([2] * 50), FakeDetector(), verbose=False).start()
    for _ in range(100):
        if w.snapshot():
            break
        time.sleep(0.01)
    assistant.context_provider = lambda: vision_context(w)
    from voice_assistant.latency import TurnTimer

    t = TurnTimer(turn=1)
    t.mark("speech_end")
    assistant.respond("What do you see?", t)
    w.stop()
    assert llm.last_prompt == "What do you see?"
    assert llm.last_context == "Camera (object detector): The camera currently sees: 2 people (left, centre)."


def test_camera_questions_get_their_own_prompt_and_general_questions_stay_plain():
    from voice_assistant.llm import OllamaChat
    from voice_assistant.vision import camera_context_text, with_camera_rules

    cfg = Config()
    llm_cfg = with_camera_rules(cfg.llm, cfg.vision)
    # The usual prompt and temperature are untouched; the camera prompt extends the usual one.
    assert llm_cfg.system_prompt == cfg.llm.system_prompt and llm_cfg.temperature == 0.3
    assert llm_cfg.camera_system_prompt.startswith(cfg.llm.system_prompt.strip())
    assert "starts with 'I can see'" in llm_cfg.camera_system_prompt and llm_cfg.camera_temperature == 0

    chat = OllamaChat.__new__(OllamaChat)
    chat.cfg, chat.history = llm_cfg, []
    camera = chat._messages("What can you see?", context=camera_context_text("The camera currently sees: 1 cup (left)."))
    general = chat._messages("What is the capital of France?")
    assert "I can see" in camera[0]["content"] and "camera" not in general[0]["content"].lower()
    assert chat.options(camera=True)["temperature"] == 0 and chat.options()["temperature"] == 0.3


def test_general_question_with_the_camera_on_gets_no_camera_view():
    cfg, assistant, llm = make_assistant(reply="Paris is the capital of France.")

    class Provider:
        calls = 0

        def __call__(self):
            Provider.calls += 1
            return "Camera (object detector): The camera currently sees: 1 cup (left)."

    assistant.context_provider = Provider()
    from voice_assistant.latency import TurnTimer

    t = TurnTimer(turn=1)
    t.mark("speech_end")
    assert assistant.respond("What is the capital of France?", t) == "Paris is the capital of France."
    assert llm.last_context is None and Provider.calls == 0 and t.events == []


def test_context_is_not_stored_in_conversation_history():
    pytest.importorskip("ollama")
    from voice_assistant.llm import OllamaChat

    chat = OllamaChat(Config().llm)
    chat.remember("What do you see?", "Two people.")
    msgs = chat._messages("And now?", context="The camera currently sees: 1 cup (left).")
    # The view goes in the last user turn, after the history, so the prompt start stays cacheable.
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[-1]["content"].startswith("The camera currently sees: 1 cup (left).")
    assert msgs[-1]["content"].endswith("Question: And now?")
    assert all("1 cup" not in m["content"] for m in chat.history)


# ------------------------------------------------------------------ real YOLO26 (optional)
WEIGHTS = os.environ.get("VA_YOLO_WEIGHTS", "yolo26n.pt")


@pytest.mark.skipif(not os.path.exists(WEIGHTS), reason="YOLO26 weights not present (set VA_YOLO_WEIGHTS)")
def test_real_yolo_detects_people_in_sample_photo():
    pytest.importorskip("ultralytics")
    import cv2
    import ultralytics

    from voice_assistant.vision import YoloDetector

    img = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "zidane.jpg"))
    dets = YoloDetector(VisionConfig(model=WEIGHTS)).detect(img)
    snap = summarise(dets, img.shape[1], img.shape[0], time.perf_counter(), 0)
    assert snap.counts.get("person", 0) >= 2


