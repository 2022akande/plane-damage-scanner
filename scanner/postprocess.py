"""Post-processing (TDD §4.1.4): NMS, cross-frame deduplication, severity.

- ``nms``: greedy per-class non-max suppression (a safety net; real detectors
  usually NMS internally, the mock does not).
- ``Deduper``: streaming IoU-based merge of detections across consecutive
  frames into stable *findings* (F4, decision D5 — no full tracker). At the
  2 fps scan rate on a slowly-panning camera, positional IoU matching suffices.
- ``severity_for``: the crude, demo-honest heuristic (F5).
"""

from __future__ import annotations

import math

from .config import PostprocessConfig, SeverityConfig
from .types import BBox, Detection, Finding, iou


def nms(dets: list[Detection], iou_threshold: float) -> list[Detection]:
    """Greedy per-class NMS, highest confidence first."""
    keep: list[Detection] = []
    by_cls: dict[str, list[Detection]] = {}
    for d in dets:
        by_cls.setdefault(d.cls, []).append(d)
    for cls_dets in by_cls.values():
        ordered = sorted(cls_dets, key=lambda d: d.confidence, reverse=True)
        survivors: list[Detection] = []
        for d in ordered:
            if all(iou(d.bbox, s.bbox) <= iou_threshold for s in survivors):
                survivors.append(d)
        keep.extend(survivors)
    return keep


def severity_for(cls: str, bbox: BBox, confidence: float, frame_area: float,
                 cfg: SeverityConfig) -> str:
    """severity = f(class_weight * sqrt(area_ratio) * confidence) (F5).

    ``sqrt`` of the area ratio compresses the huge dynamic range of bbox sizes
    so a big scratch doesn't automatically outrank a small crack.
    """
    x1, y1, x2, y2 = bbox
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_ratio = (area / frame_area) if frame_area > 0 else 0.0
    weight = cfg.class_weights.get(cls, 0.5)
    score = weight * math.sqrt(area_ratio) * confidence
    if score >= cfg.thresholds["high"]:
        return "high"
    if score >= cfg.thresholds["medium"]:
        return "medium"
    return "low"


class _Track:
    """A finding under construction across frames.

    Optionally snapshots the *image* of the best-confidence frame so evidence
    crops survive even if the source frame has since been pruned from memory.
    """

    __slots__ = ("cls", "best", "best_image", "first_ts", "last_ts",
                 "last_frame", "count")

    def __init__(self, det: Detection, image=None):
        self.cls = det.cls
        self.best = det
        self.best_image = image
        self.first_ts = det.timestamp
        self.last_ts = det.timestamp
        self.last_frame = det.frame_index
        self.count = 1

    def update(self, det: Detection, image=None) -> None:
        self.last_ts = det.timestamp
        self.last_frame = det.frame_index
        self.count += 1
        if det.confidence > self.best.confidence:
            self.best = det
            self.best_image = image


class Deduper:
    """Streaming cross-frame dedup (F4).

    Feed per-frame detections in frame order via :meth:`add`; call
    :meth:`finalize` once to emit one :class:`Finding` per merged track.
    """

    def __init__(self, cfg: PostprocessConfig):
        self.cfg = cfg
        self._active: list[_Track] = []
        self._closed: list[_Track] = []

    def add(self, frame_index: int, dets: list[Detection], image=None) -> None:
        # Retire tracks unseen for longer than the allowed gap.
        gap = self.cfg.dedup_max_gap_frames
        still_active: list[_Track] = []
        for t in self._active:
            if frame_index - t.last_frame > gap:
                self._closed.append(t)
            else:
                still_active.append(t)
        self._active = still_active

        for det in dets:
            best_t, best_iou = None, 0.0
            for t in self._active:
                if t.cls != det.cls or t.last_frame == frame_index:
                    continue
                i = iou(t.best.bbox, det.bbox)
                if i > best_iou:
                    best_t, best_iou = t, i
            if best_t is not None and best_iou >= self.cfg.dedup_iou:
                best_t.update(det, image)
            else:
                self._active.append(_Track(det, image))

    def finalize(self, frame_area: float, id_prefix: str = "f") -> list[Finding]:
        tracks = self._closed + self._active
        tracks.sort(key=lambda t: (t.first_ts, -t.best.confidence))
        findings: list[Finding] = []
        for i, t in enumerate(tracks):
            sev = severity_for(t.cls, t.best.bbox, t.best.confidence,
                               frame_area, self.cfg.severity)
            finding = Finding(
                id=f"{id_prefix}-{i:04d}",
                cls=t.cls,
                severity=sev,
                confidence=t.best.confidence,
                first_seen_ts=t.first_ts,
                last_seen_ts=t.last_ts,
                bbox=t.best.bbox,
                detection_count=t.count,
                _best_frame_index=t.best.frame_index,
            )
            finding._best_image = t.best_image
            findings.append(finding)
        return findings
