"""A still object must not produce comments. Reproduces the 2026-12-08 19:14-19:22 log, where an
unchanged cell phone was reported gone and back every 10-20 s because its detection flickered."""
import time


from test_vision import ScriptedSource, vcfg
from voice_assistant.grounding import GroundingCheck
from voice_assistant.vision import (AbsenceHold, ChangeDetector, Detection, SceneEvent, VisionWatcher,
                                    summarise)


def phone(conf, tid=7):
    return Detection("cell phone", conf, (300, 200, 340, 260), tid)


# ------------------------------------------------------------------ the three layers
def test_hysteresis_keeps_a_tracked_object_counted():
    first = summarise([phone(0.55)], 640, 480, 0, 0, min_conf=0.5, keep_conf=0.3)
    ids = {o["id"] for o in first.objects}
    dip = summarise([phone(0.38)], 640, 480, 0, 0, min_conf=0.5, keep_conf=0.3, present_ids=ids)
    assert dip.counts == {"cell phone": 1}                           # same phone, confidence dipped
    new = summarise([phone(0.38, tid=9)], 640, 480, 0, 0, min_conf=0.5, keep_conf=0.3, present_ids=ids)
    assert new.counts == {}                                          # a new object still needs 0.5


def test_absence_hold_ignores_short_dropouts():
    hold = AbsenceHold(hold_s=4.0)

    def snap(t, n):
        return summarise([phone(0.6)] * n, 640, 480, t, 0)

    assert hold.update(snap(0.0, 1)).counts == {"cell phone": 1}
    assert hold.update(snap(2.0, 0)).counts == {"cell phone": 1}     # missing 2 s: still there
    assert hold.update(snap(3.9, 0)).counts == {"cell phone": 1}
    assert hold.update(snap(4.5, 0)).counts == {}                    # missing 4.5 s: gone
    assert hold.update(snap(4.6, 1)).counts == {"cell phone": 1}     # back: shown at once


def test_reversing_the_last_change_is_not_spoken():
    cd = ChangeDetector(debounce_s=1.0, min_interval_s=0, repeat_window_s=30)
    cd.update({"cell phone": 1}, 0)
    cd.update({}, 10)
    assert cd.update({}, 11.1) is not None                           # gone: spoken
    cd.update({"cell phone": 1}, 20)
    assert cd.update({"cell phone": 1}, 21.1) is None                # back within 30 s: flicker
    cd.update({}, 30)
    assert cd.update({}, 31.1) is None                               # and gone again: still flicker
    assert cd.suppressed == 2
    cd.update({"cell phone": 1, "cup": 1}, 70)
    assert cd.update({"cell phone": 1, "cup": 1}, 71.1) is not None  # a real new change is spoken


def test_change_wording_is_unambiguous():
    assert SceneEvent("change", {}, {"cell phone": 1}, 0, 0).describe() == "1 cell phone appeared (1 now)"
    assert SceneEvent("change", {"cell phone": 1}, {}, 0, 0).describe() == "1 cell phone no longer in view (0 now)"
    assert SceneEvent("change", {"cup": 1}, {"cup": 3}, 0, 0).describe() == "2 more cups (3 now)"


def test_contradictory_comment_from_the_log_is_caught():
    check = GroundingCheck(counts={}, also_allowed={"cell phone"})
    assert check.problems("The camera sees no recognisable objects; there is one cell phone now.")
    assert check.problems("The cell phone is no longer in view.") == []


# ------------------------------------------------------------------ replay of the logged situation
class FlickeringPhone:
    """A phone that never moves: confidence wanders around 0.5 and it vanishes for short spells."""

    def __init__(self):
        self.t0 = None

    def detect(self, frame):
        t = time.perf_counter() - (self.t0 or time.perf_counter())
        if self.t0 is None:
            self.t0 = time.perf_counter()
        if t > 0.5 and (t % 0.6) < 0.25:                    # gone for 0.25 s every 0.6 s
            return []
        conf = 0.6 if t < 0.5 else (0.45 if int(t * 5) % 2 else 0.55)   # drifts across 0.5
        return [phone(conf)]


def run(cfg, seconds=3.0):
    w = VisionWatcher(cfg, ScriptedSource([1] * 2000, period=0.005), FlickeringPhone(), verbose=False).start()
    time.sleep(seconds)
    w.stop()
    events = []
    while not w.events.empty():
        events.append(w.events.get().describe())
    return events


def test_still_flickering_phone_produces_no_comments():
    cfg = vcfg(min_conf=0.5, keep_conf=0.3, absence_hold_s=0.4, repeat_window_s=3, debounce_s=0.1)
    assert run(cfg) == []


def test_old_settings_would_have_chattered():
    cfg = vcfg(min_conf=0.5, keep_conf=0.5, absence_hold_s=0, repeat_window_s=0, debounce_s=0.1)
    assert len(run(cfg)) >= 3                                        # the bug, reproduced
