"""Ultralytics YOLO detector (TDD §5.1).

Real inference path. Imports Ultralytics lazily so the package stays importable
without torch installed. Ultralytics performs its own letterbox + NMS, so this
adapter passes the original BGR frame straight through and only translates the
results into the :class:`~scanner.types.Detection` contract.
"""

from __future__ import annotations

from ..config import ModelConfig
from ..types import Detection, Frame


class YoloDetector:
    def __init__(self, cfg: ModelConfig):
        from ultralytics import YOLO  # lazy: pulls in torch

        self.cfg = cfg
        self.name = cfg.name
        self.version = cfg.version
        self._model = YOLO(cfg.weights)
        self._device = None if cfg.device == "auto" else cfg.device
        # Prefer the model's own class names; fall back to config order.
        names = getattr(self._model, "names", None)
        self.classes = [names[i] for i in sorted(names)] if names else list(cfg.classes)

    def detect(self, frame: Frame) -> list[Detection]:
        results = self._model.predict(
            frame.image,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf_threshold,
            iou=self.cfg.iou_threshold,
            device=self._device,
            verbose=False,
        )
        dets: list[Detection] = []
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                continue
            names = r.names
            for xyxy, conf, cls_id in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
            ):
                x1, y1, x2, y2 = xyxy
                dets.append(Detection(
                    cls=names[int(cls_id)],
                    confidence=float(conf),
                    bbox=(x1, y1, x2, y2),
                    frame_index=frame.index,
                    timestamp=frame.timestamp,
                ))
        return dets
