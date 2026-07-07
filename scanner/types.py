"""Stage-boundary data contracts (TDD §4.2).

These are the *only* types that cross stage boundaries. No framework objects
(Ultralytics results, cv2 mats wrapped in vendor types, etc.) leak past the
component that produces them — keeping the detector swappable.

`bbox` is always ``(x1, y1, x2, y2)`` in absolute pixel coordinates of the
original (pre-letterbox) frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional, Tuple

import numpy as np

BBox = Tuple[float, float, float, float]  # x1, y1, x2, y2 in original-frame pixels


@dataclass
class Frame:
    """One sampled frame emitted by ingestion."""

    source_id: str          # which feed this came from
    index: int              # monotonic sampled-frame index (0-based)
    timestamp: float        # seconds into the source
    image: np.ndarray       # HxWx3, BGR uint8 (OpenCV convention)

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


@dataclass
class Detection:
    """A single per-frame detection, post-NMS, in original-frame pixels."""

    cls: str
    confidence: float
    bbox: BBox
    frame_index: int
    timestamp: float

    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class Finding:
    """A deduplicated finding: one real defect seen across one or more frames."""

    id: str
    cls: str
    severity: str = "low"            # low | medium | high
    confidence: float = 0.0          # best confidence across merged detections
    first_seen_ts: float = 0.0
    last_seen_ts: float = 0.0
    bbox: BBox = (0.0, 0.0, 0.0, 0.0)  # bbox of the best-confidence detection
    evidence_crop: Optional[str] = None
    review_status: str = "unreviewed"  # unreviewed | reviewed | false_positive
    detection_count: int = 1
    # internal bookkeeping for dedup; not part of the report contract
    _best_frame_index: int = field(default=-1, repr=False)
    _best_image: Any = field(default=None, repr=False, compare=False)

    def to_report_dict(self) -> dict[str, Any]:
        """Serialize to the findings JSON contract (TDD §6.2)."""
        x1, y1, x2, y2 = self.bbox
        return {
            "id": self.id,
            "class": self.cls,
            "severity": self.severity,
            "confidence": round(self.confidence, 4),
            "first_seen_ts": round(self.first_seen_ts, 3),
            "last_seen_ts": round(self.last_seen_ts, 3),
            "bbox_xyxy": [round(v, 1) for v in (x1, y1, x2, y2)],
            "evidence_crop": self.evidence_crop,
            "review_status": self.review_status,
            "detection_count": self.detection_count,
        }


def iou(a: BBox, b: BBox) -> float:
    """Intersection-over-union of two xyxy boxes. Shared by NMS and dedup."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
