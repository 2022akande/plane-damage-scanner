"""Detector interface.

A detector takes a :class:`~scanner.types.Frame` and returns per-frame
:class:`~scanner.types.Detection` objects in *original-frame* pixel coordinates,
already filtered by confidence and NMS. Everything downstream depends only on
this contract.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import Detection, Frame


@runtime_checkable
class Detector(Protocol):
    name: str
    version: str

    def detect(self, frame: Frame) -> list[Detection]:
        ...
