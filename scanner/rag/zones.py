"""Coarse bbox → aircraft-zone mapping (TDD §4.1.8).

The query for a finding is enriched with a *zone* hint (e.g. "aft fuselage
lower / belly") so retrieval can prefer zone-relevant procedures. This is a
deliberately crude 3×3 grid over the frame — the demo has no 3D hull model
(TDD non-goal §1.2), so the zone is an explainable positional heuristic, not a
true localization onto the airframe.

The horizontal axis is read as fore→aft, the vertical axis as crown→belly.
"""

from __future__ import annotations

from ..types import BBox

# (col, row) -> human zone label. col 0=forward, 2=aft; row 0=crown, 2=lower.
_ZONE_GRID: dict[tuple[int, int], str] = {
    (0, 0): "forward fuselage crown",
    (1, 0): "mid fuselage crown",
    (2, 0): "aft fuselage crown / empennage",
    (0, 1): "forward fuselage side",
    (1, 1): "mid fuselage side / wing root",
    (2, 1): "aft fuselage side",
    (0, 2): "forward fuselage lower / nose belly",
    (1, 2): "mid fuselage lower / belly",
    (2, 2): "aft fuselage lower / tail belly",
}


def _band(value: float) -> int:
    """Map a normalized coordinate in [0, 1] to a 0/1/2 grid band."""
    if value < 1 / 3:
        return 0
    if value < 2 / 3:
        return 1
    return 2


def zone_for_bbox(bbox: BBox, frame_width: float, frame_height: float) -> str:
    """Return a coarse zone label for a bbox in original-frame pixels.

    Falls back to ``"unspecified zone"`` if frame dimensions are unknown
    (e.g. when regenerating guidance from stored findings without the frame).
    """
    if frame_width <= 0 or frame_height <= 0:
        return "unspecified zone"
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0 / frame_width
    cy = (y1 + y2) / 2.0 / frame_height
    cx = min(max(cx, 0.0), 0.999999)
    cy = min(max(cy, 0.0), 0.999999)
    return _ZONE_GRID[(_band(cx), _band(cy))]
