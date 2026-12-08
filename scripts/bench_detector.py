"""Measure YOLO speed on this PC, to choose `vision.imgsz` and `vision.model` in config.yaml.

    python scripts/bench_detector.py                      # webcam 0
    python scripts/bench_detector.py --source clip.mp4    # a video file
    python scripts/bench_detector.py --models yolo26n.pt yolo26s.pt --sizes 320 480 640

Prints median and 95th-percentile inference time and the frame rate each setting allows.
"""
import argparse
import os
import statistics
import time

import cv2
from ultralytics import YOLO


def grab_frames(source, n):
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    frames = []
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f"No frames from source {source!r}")
    return frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0")
    p.add_argument("--models", nargs="+", default=["yolo26n.pt"])
    p.add_argument("--sizes", nargs="+", type=int, default=[320, 480, 640])
    p.add_argument("--device", default="cpu")
    p.add_argument("--frames", type=int, default=40)
    args = p.parse_args()

    frames = grab_frames(args.source, args.frames)
    print(f"{len(frames)} frames from {args.source}, device {args.device}\n")
    print(f"{'model':<14}{'imgsz':>6}{'median ms':>11}{'p95 ms':>9}{'max fps':>9}{'objects':>9}")
    for model_name in args.models:
        model = YOLO(model_name)
        for size in args.sizes:
            model.predict(frames[0], imgsz=size, device=args.device, verbose=False)    # warm-up
            times, found = [], []
            for f in frames:
                t = time.perf_counter()
                r = model.predict(f, imgsz=size, device=args.device, verbose=False, conf=0.5)[0]
                times.append((time.perf_counter() - t) * 1000)
                found.append(len(r.boxes))
            times.sort()
            med, p95 = statistics.median(times), times[int(0.95 * (len(times) - 1))]
            print(f"{os.path.basename(model_name):<14}{size:>6}{med:>11.0f}{p95:>9.0f}{1000 / med:>9.1f}"
                  f"{statistics.mean(found):>9.1f}")
    print("\nPick the largest imgsz whose fps comfortably exceeds vision.max_fps; "
          "'objects' shows how much smaller sizes miss.")


if __name__ == "__main__":
    main()
