"""Detector adapters (TDD §4.1.3, §5).

The detector is swappable behind :class:`~scanner.detect.base.Detector`. The
real path is :class:`~scanner.detect.yolo.YoloDetector` (Ultralytics); the
:class:`~scanner.detect.mock.MockDetector` keeps the whole pipeline runnable
and testable with zero ML dependencies.
"""

from .base import Detector
from .mock import MockDetector

__all__ = ["Detector", "MockDetector", "build_detector"]


def build_detector(model_cfg) -> Detector:
    """Pick a detector from config: real YOLO if weights resolve, else mock.

    Falling back to the mock (rather than crashing) means M1 plumbing always
    runs; the report stamps which model actually produced the findings.
    """
    from pathlib import Path

    weights = model_cfg.weights
    if weights and Path(weights).is_file():
        try:
            from .yolo import YoloDetector
            return YoloDetector(model_cfg)
        except Exception as exc:  # ultralytics/torch missing or load failure
            import warnings
            warnings.warn(
                f"falling back to MockDetector: could not load YOLO ({exc})"
            )
    return MockDetector(model_cfg)
