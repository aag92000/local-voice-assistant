"""Manage the people the camera recognises, from the PC.

    python scripts/faces.py list
    python scripts/faces.py delete Dad
    python scripts/faces.py add Dad C:\\Users\\agish\\Pictures\\dad
    python scripts/faces.py delete-all

People are usually added from the iPad page (the People button). Only face fingerprints are stored,
in faces/gallery.npz (see config.yaml, faces:); deleting a person removes all of theirs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_assistant.config import load_config  # noqa: E402
from voice_assistant.faces import FaceEngine, FaceGallery, clean_name, enrol_image  # noqa: E402

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    d = sub.add_parser("delete")
    d.add_argument("name")
    sub.add_parser("delete-all")
    a = sub.add_parser("add", help="add every photo in a folder to one person")
    a.add_argument("name")
    a.add_argument("folder")
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = p.parse_args(argv)

    cfg = load_config(args.config).faces
    gallery = FaceGallery(ROOT / cfg.gallery, cfg.match_threshold, cfg.margin)
    if args.cmd == "list":
        people = gallery.people()
        print("Nobody enrolled." if not people else "\n".join(f"{n}: {k} photos" for n, k in people.items()))
    elif args.cmd == "delete":
        removed = gallery.delete(args.name)
        print(f"Removed {removed} fingerprints for {args.name}." if removed else f"Nobody called {args.name}.")
    elif args.cmd == "delete-all":
        for name in list(gallery.people()):
            gallery.delete(name)
        print("All face data deleted.")
    elif args.cmd == "add":
        import cv2

        name = clean_name(args.name)
        engine = FaceEngine(ROOT / cfg.models_dir, cfg.min_face_px)
        photos = sorted(f for f in Path(args.folder).iterdir() if f.suffix.lower() in PHOTO_TYPES)
        used = 0
        for f in photos:
            img = cv2.imread(str(f))
            result = enrol_image(engine, gallery, name, img) if img is not None else {"used": False,
                                                                                     "reason": "unreadable"}
            used += result["used"]
            print(f"  {f.name}: {result['reason']}")
        print(f"{name}: {used} of {len(photos)} photos used.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
