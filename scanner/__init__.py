"""Aircraft external damage scanner — offline demo pipeline.

See docs/TDD.md for the full design. The package is organised around a small set
of plain dataclasses (`scanner.types`) that cross every stage boundary, so the
detector stays swappable without touching ingestion, post-processing or the UI
(TDD §4.2).
"""

__version__ = "0.3.0"
