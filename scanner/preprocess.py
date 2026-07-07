"""Preprocessing (TDD §4.1.2): letterbox resize to model input + normalization,
optional CLAHE contrast enhancement.

Letterboxing is implemented in pure NumPy (with an OpenCV fast path when
available) so preprocessing — and the geometry math the detector relies on to
map boxes back to original pixels — is testable without cv2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import PreprocessConfig
from .types import BBox


@dataclass(frozen=True)
class LetterboxMeta:
    """Geometry needed to map model-space boxes back to original pixels."""

    scale: float        # original -> resized scale factor
    pad_x: float        # left padding added (model-space px)
    pad_y: float        # top padding added (model-space px)
    orig_w: int
    orig_h: int

    def to_original(self, box: BBox) -> BBox:
        """Map an xyxy box from letterboxed model space to original pixels."""
        x1, y1, x2, y2 = box
        x1 = (x1 - self.pad_x) / self.scale
        y1 = (y1 - self.pad_y) / self.scale
        x2 = (x2 - self.pad_x) / self.scale
        y2 = (y2 - self.pad_y) / self.scale
        # clamp to frame
        x1 = float(np.clip(x1, 0, self.orig_w))
        y1 = float(np.clip(y1, 0, self.orig_h))
        x2 = float(np.clip(x2, 0, self.orig_w))
        y2 = float(np.clip(y2, 0, self.orig_h))
        return (x1, y1, x2, y2)


def letterbox(image: np.ndarray, imgsz: int = 640,
              pad_value: int = 114) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize preserving aspect ratio, pad to a square ``imgsz`` canvas."""
    h, w = image.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = _resize(image, new_w, new_h)

    canvas = np.full((imgsz, imgsz, image.shape[2]), pad_value, dtype=image.dtype)
    pad_x = (imgsz - new_w) // 2
    pad_y = (imgsz - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, LetterboxMeta(scale=scale, pad_x=pad_x, pad_y=pad_y,
                                 orig_w=w, orig_h=h)


def _resize(image: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    try:
        import cv2  # type: ignore
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        # NumPy nearest-neighbour fallback — adequate for tests / no-cv2 demos.
        h, w = image.shape[:2]
        ys = (np.linspace(0, h - 1, new_h)).astype(np.int64)
        xs = (np.linspace(0, w - 1, new_w)).astype(np.int64)
        return image[ys][:, xs]


def apply_clahe(image: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """CLAHE on the luminance channel for poorly-lit footage. No-op without cv2."""
    if not cfg.clahe:
        return image
    try:
        import cv2  # type: ignore
    except ImportError:  # pragma: no cover - environment dependent
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit,
                            tileGridSize=(cfg.clahe_grid, cfg.clahe_grid))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def normalize(canvas: np.ndarray) -> np.ndarray:
    """BGR uint8 HWC -> RGB float32 CHW in [0,1] (model-ready tensor layout)."""
    rgb = canvas[..., ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))
