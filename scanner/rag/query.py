"""Query construction (TDD §4.1.8, Component 8).

Turns a structured :class:`~scanner.types.Finding` into the natural-language
query that drives retrieval, e.g.:

    "Repair procedure for a high-severity dent on aircraft fuselage skin
     located at aft fuselage lower / tail belly"

Class names are humanized (``missing_rivet`` → "missing rivet") and an optional
zone hint (see :mod:`scanner.rag.zones`) is appended when available.
"""

from __future__ import annotations

from typing import Optional

from ..types import Finding


def humanize_class(cls: str) -> str:
    return cls.replace("_", " ").strip()


def build_query(finding: Finding, zone: Optional[str] = None) -> str:
    cls = humanize_class(finding.cls)
    sev = finding.severity or "unspecified"
    q = (f"Repair procedure for a {sev}-severity {cls} on aircraft fuselage "
         f"skin")
    if zone and zone not in ("unspecified zone", ""):
        q += f" located at {zone}"
    return q
