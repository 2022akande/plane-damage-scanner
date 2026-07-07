"""Demo footage generator (Milestone M6).

Builds two short clips for the scripted demo (TDD §11 M6, §2 item 4):
  * a *clean* clip (no composited damage) — the model should produce few/no
    false positives;
  * a *positive* clip with synthetic "damage" composited onto select frames —
    the model should light up.

Uses OpenCV to write real .mp4 files, so run it on a machine with
``opencv-python`` installed (the target demo box). Output goes to
``demo_footage/`` by default.

    python tools/make_demo_footage.py --frames 60 --out demo_footage
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _require_cv2():
    try:
        import cv2  # type: ignore
        return cv2
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "opencv-python is required to write demo videos "
            "(pip install opencv-python)"
        ) from exc


def _fuselage_frame(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    """A flat metallic-grey panel with faint rivet lines (a clean negative)."""
    base = np.full((h, w, 3), 190, dtype=np.uint8)
    base += rng.integers(-8, 8, size=(h, w, 3), dtype=np.int16).astype(np.uint8)
    return base


def _draw_rivets(cv2, img: np.ndarray) -> None:
    h, w = img.shape[:2]
    for y in range(40, h, 60):
        for x in range(40, w, 50):
            cv2.circle(img, (x, y), 2, (150, 150, 150), -1)


def _composite_damage(cv2, img: np.ndarray, rng: np.random.Generator) -> None:
    """Crude synthetic dent/scratch so the demo has visible positives."""
    h, w = img.shape[:2]
    kind = rng.integers(0, 2)
    if kind == 0:  # scratch: dark thin line
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (p1[0] + int(rng.integers(-80, 80)), p1[1] + int(rng.integers(-20, 20)))
        cv2.line(img, p1, p2, (60, 60, 60), 2)
    else:           # dent: dark blotch with a highlight rim
        c = (int(rng.integers(60, w - 60)), int(rng.integers(60, h - 60)))
        r = int(rng.integers(12, 30))
        cv2.circle(img, c, r, (120, 120, 120), -1)
        cv2.circle(img, c, r, (220, 220, 220), 1)


def make_clip(path: Path, frames: int, damaged: bool, fps: int = 10,
              size=(480, 640), seed: int = 0) -> None:
    cv2 = _require_cv2()
    h, w = size
    rng = np.random.default_rng(seed)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for i in range(frames):
        frame = _fuselage_frame(w, h, rng)
        _draw_rivets(cv2, frame)
        if damaged and i % 5 == 0:        # damage visible on every 5th frame
            _composite_damage(cv2, frame, rng)
        writer.write(frame)
    writer.release()
    print(f"wrote {path} ({frames} frames, damaged={damaged})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo_footage")
    ap.add_argument("--frames", type=int, default=60)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    make_clip(out / "clean_walkaround.mp4", args.frames, damaged=False, seed=1)
    make_clip(out / "damaged_walkaround.mp4", args.frames, damaged=True, seed=2)
    print("\nNext: python -m scanner scan --source "
          f"{out / 'damaged_walkaround.mp4'} --config configs/demo.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
