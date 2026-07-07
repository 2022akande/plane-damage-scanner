"""Dependency-free mock detector.

Produces *deterministic* detections from a frame's content so the pipeline,
dedup, severity, store, report and UI can all run and be tested without
Ultralytics/torch/cv2. It is intentionally simple but behaves like a real
detector at the contract level: it respects the configured class list and
confidence threshold, and emits boxes in original-frame pixels.

The determinism is keyed off ``source_id`` + ``frame_index`` so the same input
always yields the same findings — which is exactly what the demo regression
test (TDD §5.2) relies on.
"""

from __future__ import annotations

import hashlib

import numpy as np

from ..config import ModelConfig
from ..types import Detection, Frame


class MockDetector:
    name = "mock-detector"
    version = "0.3.0"

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.classes = list(cfg.classes)
        self.conf_threshold = cfg.conf_threshold

    def _rng(self, frame: Frame) -> np.random.Generator:
        key = f"{frame.source_id}:{frame.index}".encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        return np.random.default_rng(seed)

    def detect(self, frame: Frame) -> list[Detection]:
        rng = self._rng(frame)
        # ~50% of frames carry 1-2 "defects"; the rest are clean negatives.
        n = int(rng.integers(0, 3))
        dets: list[Detection] = []
        h, w = frame.height, frame.width
        for _ in range(n):
            conf = float(rng.uniform(0.25, 0.95))
            if conf < self.conf_threshold:
                continue
            cls = self.classes[int(rng.integers(0, len(self.classes)))]
            bw = float(rng.uniform(0.04, 0.25)) * w
            bh = float(rng.uniform(0.04, 0.25)) * h
            x1 = float(rng.uniform(0, w - bw))
            y1 = float(rng.uniform(0, h - bh))
            dets.append(Detection(
                cls=cls,
                confidence=conf,
                bbox=(x1, y1, x1 + bw, y1 + bh),
                frame_index=frame.index,
                timestamp=frame.timestamp,
            ))
        return dets
