"""0.4.0: recognising the people in the home (faces.py), with fake face models.

The fake engine finds one face in any non-black image, and its "fingerprint" is a unit vector picked
by the image's pixel value, so a test can say "pixel value 1 is Dad, 2 is Mum".
"""
import csv
import time

import numpy as np
import pytest

from voice_assistant.faces import (FaceGallery, FaceRecognizer, clean_name, enrol_image, redact,
                                   set_known_names)
from voice_assistant.grounding import GroundingCheck
from voice_assistant.latency import LatencyLogger, TurnTimer
from voice_assistant.vision import (Detection, SceneEvent, SceneSnapshot, VisionWatcher, describe_scene,
                                    known_names)
from voice_assistant.watch import VisionLatencyLogger, comment_text


def unit(k: int) -> np.ndarray:
    v = np.zeros(128, np.float32)
    v[k] = 1.0
    return v


class FakeEngine:
    def __init__(self):
        self.calls = 0

    def faces(self, img):
        if img.size == 0 or img.max() == 0:
            return np.zeros((0, 15), np.float32)
        return np.array([[0, 0, 50, 50] + [0] * 10 + [0.99]], np.float32)

    def fingerprint(self, img, row):
        self.calls += 1
        return unit(int(img.max()))


@pytest.fixture(autouse=True)
def _no_names_after():
    yield
    set_known_names([])


def gallery(tmp_path, **people):
    g = FaceGallery(tmp_path / "gallery.npz", match_threshold=0.42, margin=0.05)
    for name, k in people.items():
        g.add(name, unit(k))
    return g


# ----------------------------------------------------------------------------- gallery
def test_gallery_identifies_saves_and_deletes(tmp_path):
    g = gallery(tmp_path, Dad=1, Mum=2)
    assert g.identify(unit(1)).name == "Dad" and g.identify(unit(2)).name == "Mum"
    assert g.identify(unit(3)).name is None                         # a stranger stays unknown
    again = FaceGallery(tmp_path / "gallery.npz")                   # saved to disk
    assert again.people() == {"Dad": 1, "Mum": 1}
    assert again.delete("dad") == 1 and again.people() == {"Mum": 1}


def test_a_close_call_between_two_people_stays_unknown(tmp_path):
    g = gallery(tmp_path, Dad=1, Son=2)
    between = (unit(1) + unit(2) * 0.97)
    between /= np.linalg.norm(between)
    assert g.identify(between).name is None                         # wrong names are worse than none


def test_enrol_image_skips_photos_without_a_face(tmp_path):
    g, e = gallery(tmp_path), FakeEngine()
    assert not enrol_image(e, g, "Dad", np.zeros((50, 50, 3), np.uint8))["used"]
    assert enrol_image(e, g, "Dad", np.full((50, 50, 3), 1, np.uint8))["used"]
    assert g.people() == {"Dad": 1}
    assert clean_name("  dad<script> ") == "Dadscript" and clean_name("") == ""


# ----------------------------------------------------------------------------- live recognition
def test_recognizer_names_tracks_and_rechecks_sparingly(tmp_path):
    engine = FakeEngine()
    rec = FaceRecognizer(engine, gallery(tmp_path, Dad=1, Mum=2), recheck_known_s=10, recheck_unknown_s=2,
                         max_per_frame=2)
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, :320] = 1                                              # Dad on the left
    frame[:, 320:] = 2                                              # Mum on the right
    people = [Detection("person", 0.9, (50, 50, 250, 400), 7), Detection("person", 0.9, (400, 50, 600, 400), 8)]
    assert rec.update(frame, people, now=0.0) == {7: "Dad", 8: "Mum"}
    calls = engine.calls
    rec.update(frame, people, now=5.0)                              # named: not checked again for 10 s
    assert engine.calls == calls
    rec.update(frame, people, now=11.0)
    assert engine.calls == calls + 2
    assert rec.update(frame, people[:1], now=12.0) == {7: "Dad"}   # Mum's track is gone


def test_recognizer_does_nothing_until_someone_is_enrolled(tmp_path):
    engine = FakeEngine()
    rec = FaceRecognizer(engine, gallery(tmp_path))
    assert rec.update(np.ones((10, 10, 3), np.uint8), [Detection("person", 0.9, (0, 0, 9, 9), 1)]) == {}
    assert engine.calls == 0


def test_watcher_puts_names_on_scene_changes(tmp_path):
    from test_vision import ScriptedSource, vcfg

    class OnePerson:
        def detect(self, f):
            return [Detection("person", 0.9, (100, 100, 300, 400), 5)] if f[0, 0, 0] else []

    rec = FaceRecognizer(FakeEngine(), gallery(tmp_path, Dad=1))
    w = VisionWatcher(vcfg(absence_hold_s=0, repeat_window_s=0), ScriptedSource([0] * 10 + [1] * 20 + [0] * 20), OnePerson(),
                      verbose=False, faces=rec).start()
    came = w.events.get(timeout=3)
    went = w.events.get(timeout=3)
    w.stop()
    assert came.names_after == ("Dad",) and comment_text(came) == "Dad appeared."
    assert went.names_before == ("Dad",) and comment_text(went) == "Dad left."


# ----------------------------------------------------------------------------- words
def snap_with(*who):
    objs = [{"name": "person", "id": i, "position": "centre", "size": "medium", "who": w}
            for i, w in enumerate(who)]
    return SceneSnapshot(counts={"person": len(who)}, objects=objs, frame_time=time.perf_counter(), infer_ms=1)


def test_scene_text_names_recognised_people():
    s = snap_with("Dad", None)
    assert known_names(s) == ("Dad",)
    assert describe_scene(s, time.perf_counter(), 2.0) == (
        "The camera currently sees: 2 people: Dad and 1 person not recognised (centre).")
    assert describe_scene(snap_with(None), time.perf_counter(), 2.0) == "The camera currently sees: 1 person (centre)."


@pytest.mark.parametrize("before,after,nb,na,text", [
    ({}, {"person": 2}, (), ("Dad",), "Dad and another person appeared."),
    ({}, {"person": 2, "cup": 1}, (), ("Dad", "Mum"), "Dad, Mum and a cup appeared."),
    ({"person": 1}, {"person": 2}, ("Dad",), ("Dad", "Mum"), "Mum appeared; two people now."),
    ({"person": 3}, {"person": 1}, ("Dad", "Mum"), ("Mum",), "Dad and another person left; one person now."),
    ({"person": 2}, {}, ("Dad", "Mum"), (), "Dad and Mum left."),
    ({}, {"person": 1}, (), (), "A person appeared."),
])
def test_comments_name_recognised_people(before, after, nb, na, text):
    e = SceneEvent("change", before, after, 0, 0)
    e.names_before, e.names_after = nb, na
    assert comment_text(e) == text


def test_check_rejects_a_name_that_is_not_recognised_in_view():
    c = GroundingCheck(counts={"person": 1}, names_present={"Dad"}, names_known={"Dad", "Mum"})
    assert not c.problems("I can see Dad.")
    assert c.problems("I can see Mum.") == ["'Mum' (not recognised in view)"]
    assert "recognised: Dad" in c.allowed_text()


# ----------------------------------------------------------------------------- privacy in logs
def test_logs_say_known_person_instead_of_names(tmp_path):
    set_known_names(["Dad", "Mum"])
    assert redact("Dad and Mum appeared.") == "known person and known person appeared."
    assert redact("Daddy long legs") == "Daddy long legs"            # whole words only
    log = LatencyLogger(tmp_path / "l.csv", "s", "l", "t")
    t = TurnTimer(turn=1)
    t.transcript, t.reply = "Is Mum here?", "I can see Mum."
    log.write(t)
    row = next(csv.DictReader((tmp_path / "l.csv").open(encoding="utf-8")))
    assert row["transcript"] == "Is known person here?" and row["reply"] == "I can see known person."
    vlog = VisionLatencyLogger(tmp_path / "v.csv", "fake", 480)
    t2 = TurnTimer(turn=2)
    t2.reply = "Dad appeared."
    vlog.write(SceneEvent("change", {}, {"person": 1}, 0, 0), t2, 4.0)
    assert next(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))["reply"] == "known person appeared."


def test_names_can_be_logged_if_chosen():
    set_known_names(["Dad"], log_names=True)
    assert redact("Dad appeared.") == "Dad appeared."


# ----------------------------------------------------------------------------- names in announcements (0.4.1)
class PersonWhenLit:
    """A tracked person whenever the frame isn't black. Pixel value 1 = Dad's face, 5 = a face nobody enrolled."""

    def detect(self, f):
        return [Detection("person", 0.9, (100, 100, 300, 400), 5)] if f[0, 0, 0] else []


def run_events(tmp_path, script, wait_s, n):
    from test_vision import ScriptedSource, vcfg

    rec = FaceRecognizer(FakeEngine(), gallery(tmp_path, Dad=1), recheck_unknown_s=0, announce_wait_s=wait_s)
    w = VisionWatcher(vcfg(absence_hold_s=0, repeat_window_s=0), ScriptedSource(script), PersonWhenLit(),
                      verbose=False, faces=rec).start()
    events = [w.events.get(timeout=3) for _ in range(n)]
    w.stop()
    return events


def test_announcement_waits_briefly_for_the_name(tmp_path):
    # The face is turned away for the first 0.4 s, then recognised: one announcement, with the name.
    (ev,) = run_events(tmp_path, [0] * 10 + [5] * 20 + [1] * 60, wait_s=2.0, n=1)
    assert ev.kind == "change" and comment_text(ev) == "Dad appeared."


def test_a_name_that_comes_later_is_announced_once(tmp_path):
    ev1, ev2 = run_events(tmp_path, [0] * 10 + [5] * 30 + [1] * 60, wait_s=0, n=2)
    assert comment_text(ev1) == "A person appeared."
    assert ev2.kind == "recognised" and comment_text(ev2) == "Dad is here."


def test_merged_changes_keep_their_names():
    from voice_assistant.watch import merge_events

    a = SceneEvent("change", {}, {"person": 1}, 0, 1, names_after=())
    b = SceneEvent("recognised", {"person": 1}, {"person": 1}, 2, 2, names_after=("Dad",))
    assert comment_text(merge_events(a, b)) == "Dad appeared."
    c = SceneEvent("change", {"person": 1}, {"person": 1, "cup": 1}, 3, 4, names_before=("Dad",), names_after=("Dad",))
    merged = merge_events(merge_events(a, b), c)
    assert merged.names_after == ("Dad",) and comment_text(merged) == "Dad and a cup appeared."


def test_log_hides_names_in_the_change_column_too(tmp_path):
    set_known_names(["Dad"])
    vlog = VisionLatencyLogger(tmp_path / "v.csv", "fake", 480)
    t = TurnTimer(turn=1)
    t.reply = "Dad is here."
    vlog.write(SceneEvent("recognised", {"person": 1}, {"person": 1}, 0, 0, names_after=("Dad",)), t, 4.0)
    row = next(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))
    assert row["change"] == "known person is here." and row["reply"] == "known person is here."
