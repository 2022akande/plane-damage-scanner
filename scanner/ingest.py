"""Ingestion & framing (TDD §4.1.1).

An OpenCV ``VideoCapture`` abstraction over file / image-folder / RTSP-webcam,
emitting :class:`~scanner.types.Frame` objects tagged with source id + timestamp,
sampled down to the configured scan rate (F2).

OpenCV is imported lazily so the rest of the package (and the test suite) work
without it. A :class:`SyntheticSource` is provided for tests/demos with no cv2.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from .config import IngestConfig
from .types import Frame

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


class FrameSource:
    """Base interface: iterate sampled frames."""

    source_id: str = "source"

    def frames(self) -> Iterator[Frame]:  # pragma: no cover - interface
        raise NotImplementedError


def open_source(source: str, cfg: IngestConfig) -> FrameSource:
    """Factory: pick a source implementation from a path/URL string (F1)."""
    s = str(source)
    lower = s.lower()
    if lower.startswith(("rtsp://", "http://", "https://")) or s.isdigit():
        return VideoSource(s, cfg, source_id=_stem(s))
    p = Path(s)
    if p.is_dir():
        return ImageFolderSource(p, cfg)
    if p.suffix.lower() in _VIDEO_EXTS:
        return VideoSource(s, cfg, source_id=p.stem)
    if p.suffix.lower() in _IMAGE_EXTS:
        return ImageFolderSource(p.parent, cfg, single=p)
    raise ValueError(f"unrecognised source: {source!r}")


def _stem(s: str) -> str:
    return "stream" if not s.isdigit() else f"cam{s}"


class ImageFolderSource(FrameSource):
    """A folder of stills (or one image). Timestamps synthesized at sample_fps."""

    def __init__(self, folder: Path, cfg: IngestConfig, single: Optional[Path] = None):
        self.folder = Path(folder)
        self.cfg = cfg
        self.source_id = self.folder.name or "images"
        if single is not None:
            self._paths = [single]
            self.source_id = single.stem
        else:
            self._paths = sorted(
                p for p in self.folder.iterdir()
                if p.suffix.lower() in _IMAGE_EXTS
            )

    def frames(self) -> Iterator[Frame]:
        cv2 = _import_cv2()
        dt = 1.0 / self.cfg.sample_fps
        for i, p in enumerate(self._paths):
            if self.cfg.max_frames is not None and i >= self.cfg.max_frames:
                break
            img = cv2.imread(str(p))
            if img is None:
                continue
            yield Frame(self.source_id, i, i * dt, img)


class VideoSource(FrameSource):
    """A video file or RTSP/webcam stream, sampled down to sample_fps (F2)."""

    def __init__(self, target: str, cfg: IngestConfig, source_id: str = "video"):
        self.target = target
        self.cfg = cfg
        self.source_id = source_id

    def frames(self) -> Iterator[Frame]:
        cv2 = _import_cv2()
        cap = cv2.VideoCapture(int(self.target) if str(self.target).isdigit()
                               else self.target)
        if not cap.isOpened():
            raise RuntimeError(f"could not open video source: {self.target}")
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if native_fps <= 0:
            native_fps = 30.0
        # Keep 1 of every `stride` decoded frames to approximate sample_fps.
        stride = max(1, int(round(native_fps / self.cfg.sample_fps)))
        emitted = 0
        decoded = 0
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                if decoded % stride == 0:
                    ts = decoded / native_fps
                    yield Frame(self.source_id, emitted, ts, img)
                    emitted += 1
                    if (self.cfg.max_frames is not None
                            and emitted >= self.cfg.max_frames):
                        break
                decoded += 1
        finally:
            cap.release()


class SyntheticSource(FrameSource):
    """Dependency-free deterministic source for tests / demos (no cv2).

    Generates ``count`` frames of textured noise so detectors and the pipeline
    can run end-to-end without any real footage.
    """

    def __init__(self, count: int = 10, size: tuple[int, int] = (480, 640),
                 cfg: Optional[IngestConfig] = None, source_id: str = "synthetic",
                 seed: int = 0):
        self.count = count
        self.size = size
        self.cfg = cfg or IngestConfig()
        self.source_id = source_id
        self.seed = seed

    def frames(self) -> Iterator[Frame]:
        h, w = self.size
        dt = 1.0 / self.cfg.sample_fps
        rng = np.random.default_rng(self.seed)
        n = self.count
        if self.cfg.max_frames is not None:
            n = min(n, self.cfg.max_frames)
        for i in range(n):
            base = rng.integers(60, 180, size=(h, w, 3), dtype=np.uint8)
            yield Frame(self.source_id, i, i * dt, base)


def _import_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "OpenCV (cv2) is required to decode video/images. "
            "Install with `pip install opencv-python`, or use SyntheticSource."
        ) from exc
    return cv2


def estimate_total_frames(source: str) -> Optional[int]:
    """Best-effort frame count for progress bars; None if unknown."""
    p = Path(source)
    if p.is_dir():
        return sum(1 for q in p.iterdir() if q.suffix.lower() in _IMAGE_EXTS)
    try:
        cv2 = _import_cv2()
        cap = cv2.VideoCapture(source)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n if n > 0 else None
    except Exception:
        return None
    return None
