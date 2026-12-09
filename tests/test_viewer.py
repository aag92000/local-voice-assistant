"""0.3.7: the camera window on the PC (boxes, class names, counted vs not counted)."""
import numpy as np
import pytest

from voice_assistant.vision import Detection, summarise
from voice_assistant.viewer import GREEN, GREY, CameraWindow, draw_frame

cv2 = pytest.importorskip("cv2")


def test_boxes_are_drawn_green_when_counted_and_grey_when_not():
    frame = np.zeros((480, 640, 3), np.uint8)
    person = Detection("person", 0.9, (100, 100, 300, 400), 1)
    faint_cup = Detection("cup", 0.35, (400, 300, 500, 420), 2)       # below min_conf, new object
    snap = summarise([person, faint_cup], 640, 480, 0.0, 90.0, min_conf=0.5, keep_conf=0.3)
    assert [o["name"] for o in snap.objects] == ["person"]
    img = draw_frame(frame, [person, faint_cup], snap.objects,
                     {"counts": snap.counts, "yolo_ms": 90, "fps": 4.0})
    assert img.shape == frame.shape and frame.sum() == 0           # the original frame is untouched
    assert tuple(int(v) for v in img[250, 100]) == GREEN            # left edge of the person's box
    assert tuple(int(v) for v in img[360, 400]) == GREY             # left edge of the uncounted cup
    assert img[5:30, 5:200].any()                                   # information bar text


class FakeCv2:
    WND_PROP_VISIBLE = 4

    def __init__(self, key=-1, visible=1.0, fail=False):
        self.key, self.visible, self.fail = key, visible, fail
        self.shown = self.destroyed = 0

    def imshow(self, title, img):
        if self.fail:
            raise RuntimeError("The function is not implemented")
        self.shown += 1

    def waitKey(self, ms):                                         # noqa: N802 - OpenCV's name
        return self.key

    def getWindowProperty(self, title, prop):                      # noqa: N802
        return self.visible

    def destroyWindow(self, title):                                # noqa: N802
        self.destroyed += 1


def test_q_hides_the_window_and_detection_carries_on():
    fake = FakeCv2(key=ord("q"))
    w = CameraWindow(verbose=False, cv2_module=fake)
    w.show(np.zeros((10, 10, 3), np.uint8))
    assert not w.enabled and fake.destroyed == 1
    w.show(np.zeros((10, 10, 3), np.uint8))                         # nothing more is drawn
    assert fake.shown == 1


def test_closing_the_window_stops_it_reopening():
    fake = FakeCv2()
    w = CameraWindow(verbose=False, cv2_module=fake)
    w.show(np.zeros((10, 10, 3), np.uint8))
    fake.visible = 0                                                # the user clicked the X
    w.show(np.zeros((10, 10, 3), np.uint8))
    assert not w.enabled and fake.shown == 1


def test_opencv_without_window_support_is_reported_once(capsys):
    w = CameraWindow(verbose=True, cv2_module=FakeCv2(fail=True))
    w.show(np.zeros((10, 10, 3), np.uint8))
    w.show(np.zeros((10, 10, 3), np.uint8))
    out = capsys.readouterr().out
    assert not w.enabled and out.count("Could not open the camera window") == 1
    assert "pip uninstall -y opencv-python-headless" in out
