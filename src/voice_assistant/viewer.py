"""Camera window on the PC: the latest frame with the detector's boxes and class names.

Green boxes are objects the assistant counts; thin grey boxes are detections below the confidence
needed to be counted, so the window shows exactly what the assistant "believes" is in view.
A bar at the top gives the counts, YOLO time and frame rate. Press q (or Esc) in the window, or
close it, to hide it; detection and the assistant carry on.

All OpenCV window calls happen on the vision thread, which is the rule OpenCV needs on Windows.
"""
from __future__ import annotations

from typing import Optional, Sequence

TITLE = "Voice assistant - camera"
GREEN = (60, 200, 60)
GREY = (160, 160, 160)
WHITE = (255, 255, 255)
AMBER = (0, 190, 255)


def _counts_text(counts: dict) -> str:
    from .vision import plural

    if not counts:
        return "Counted: nothing"
    return "Counted: " + ", ".join(f"{n} {plural(name, n)}" for name, n in sorted(counts.items()))


def draw_frame(frame, detections: Sequence, counted: Sequence[dict], info: Optional[dict] = None):
    """A copy of `frame` with boxes, labels and an information bar. `counted` are the snapshot's
    objects (each with a "box"); any other detection is drawn grey as not counted."""
    import cv2

    img = frame.copy()
    h, w = img.shape[:2]
    scale = max(0.4, min(1.0, w / 1000))
    thick = 2 if w >= 480 else 1
    counted_boxes = {tuple(round(v, 1) for v in o["box"]): o.get("who") for o in counted if o.get("box") is not None}

    def label(text, x, y, colour):
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        y = max(y, th + base + 2)
        x = max(0, min(x, w - tw - 4))                    # keep the label inside the frame
        cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 4, y), colour, -1)
        cv2.putText(img, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)

    # Not-counted first, so counted boxes are drawn on top.
    ordered = sorted(detections, key=lambda d: tuple(round(v, 1) for v in d.box) in counted_boxes)
    for d in ordered:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        is_counted = tuple(round(v, 1) for v in d.box) in counted_boxes
        colour = GREEN if is_counted else GREY
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thick if is_counted else 1)
        text = f"{d.name} {d.conf:.2f}"
        if d.track_id is not None:
            text += f" #{d.track_id}"
        who = counted_boxes.get(tuple(round(v, 1) for v in d.box)) if is_counted else None
        if who:
            text += f"  {who}"                             # recognised person (faces.py)
        label(text, x1, y1, colour)

    info = info or {}
    lines = [_counts_text(info.get("counts", {}))]
    if info.get("names"):
        lines[0] += "  (recognised: " + ", ".join(info["names"]) + ")"
    detail = []
    if info.get("yolo_ms") is not None:
        detail.append(f"YOLO {info['yolo_ms']:.0f} ms")
    if info.get("fps"):
        detail.append(f"{info['fps']:.1f} fps")
    if info.get("slowed"):
        detail.append("slowed while answering")
    if detail:
        lines.append(" | ".join(detail))
    (_, th), base = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    bar_h = len(lines) * (th + base + 6) + 4
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    for i, line in enumerate(lines):
        y = (i + 1) * (th + base + 6)
        cv2.putText(img, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, AMBER if i else WHITE, 1, cv2.LINE_AA)
    hint = "green: counted   grey: below threshold   q: hide"
    (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, 1)
    cv2.putText(img, hint, (w - hw - 6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, WHITE, 1, cv2.LINE_AA)
    return img


class CameraWindow:
    """One OpenCV window, updated from the vision thread."""

    def __init__(self, verbose: bool = True, cv2_module=None):
        self.enabled = True
        self.opened = False
        self.verbose = verbose
        self._cv2 = cv2_module

    def _lib(self):
        if self._cv2 is None:
            import cv2

            self._cv2 = cv2
        return self._cv2

    def show(self, img) -> None:
        if not self.enabled:
            return
        try:
            cv2 = self._lib()
            if self.opened and cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                self.close("closed")              # the user closed it with the window's X
                return
            cv2.imshow(TITLE, img)
            self.opened = True
            self._keys(cv2.waitKey(1))
        except Exception as exc:  # noqa: BLE001 - a display problem must not stop detection
            self.enabled = False
            if self.verbose:
                print("\n[vision] Could not open the camera window "
                      f"({exc.__class__.__name__}). This OpenCV has no window support. To fix it, run:\n"
                      "   python -m pip uninstall -y opencv-python-headless\n"
                      "   python -m pip install --force-reinstall opencv-python\n"
                      "Detection carries on without the window.")

    def pump(self) -> None:
        """Keep the window responsive while no new frame arrives (Windows marks a window that
        stops handling events as 'Not Responding')."""
        if self.enabled and self.opened:
            try:
                self._keys(self._lib().waitKey(1))
            except Exception:  # noqa: BLE001
                pass

    def _keys(self, key: int) -> None:
        if key in (ord("q"), ord("Q"), 27):
            self.close("hidden")

    def close(self, how: str = "hidden") -> None:
        self.enabled = False
        try:
            self._lib().destroyWindow(TITLE)
        except Exception:  # noqa: BLE001
            pass
        if self.verbose:
            print(f"\n[vision] Camera window {how}; detection carries on. "
                  "Restart with the window setting on to see it again.")
