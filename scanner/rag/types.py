"""RAG stage-boundary data contracts (TDD §4.1.8, Component 8).

Mirrors the discipline of :mod:`scanner.types`: plain dataclasses are the only
things that cross the retrieval/generation boundaries, so the embedder, vector
store, and LLM are all swappable without touching the engine or the UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Chunk:
    """One retrievable unit of the maintenance corpus."""

    id: str
    text: str
    source: str               # file the chunk came from
    section: str = ""         # nearest heading, for citation
    ordinal: int = 0          # position within the source

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "section": self.section,
            "ordinal": self.ordinal,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(
            id=d["id"],
            text=d["text"],
            source=d.get("source", ""),
            section=d.get("section", ""),
            ordinal=int(d.get("ordinal", 0)),
        )


@dataclass
class RetrievedChunk:
    """A chunk paired with its similarity score for a given query."""

    chunk: Chunk
    score: float

    def citation(self) -> str:
        src = self.chunk.source
        return f"{src} — {self.chunk.section}" if self.chunk.section else src


@dataclass
class MaintenanceGuidance:
    """RAG output linked to one finding (TDD §6.3 guidance contract).

    Serialized to JSON and stored against ``finding_id`` in SQLite, then shown
    in the Review UI's "Maintenance Guidance" panel.
    """

    finding_id: str
    query: str
    repair_summary: str = ""
    part_numbers: list[str] = field(default_factory=list)
    torque_specs: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    zone: Optional[str] = None
    generator: str = "extractive"   # which generator produced the summary
    disclaimer: str = "DEMO — NOT FOR MAINTENANCE DECISIONS"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the guidance JSON contract (TDD §6.3)."""
        return {
            "finding_id": self.finding_id,
            "query": self.query,
            "zone": self.zone,
            "generator": self.generator,
            "repair_summary": self.repair_summary,
            "part_numbers": self.part_numbers,
            "torque_specs": self.torque_specs,
            "references": self.references,
            "retrieved": [
                {
                    "source": r.chunk.source,
                    "section": r.chunk.section,
                    "score": round(r.score, 4),
                    "text": r.chunk.text,
                }
                for r in self.retrieved
            ],
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MaintenanceGuidance":
        retrieved = [
            RetrievedChunk(
                chunk=Chunk(
                    id=f"{d.get('finding_id', '')}:{i}",
                    text=r.get("text", ""),
                    source=r.get("source", ""),
                    section=r.get("section", ""),
                ),
                score=float(r.get("score", 0.0)),
            )
            for i, r in enumerate(d.get("retrieved", []))
        ]
        return cls(
            finding_id=d["finding_id"],
            query=d.get("query", ""),
            repair_summary=d.get("repair_summary", ""),
            part_numbers=list(d.get("part_numbers", [])),
            torque_specs=list(d.get("torque_specs", [])),
            references=list(d.get("references", [])),
            retrieved=retrieved,
            zone=d.get("zone"),
            generator=d.get("generator", "extractive"),
            disclaimer=d.get("disclaimer", "DEMO — NOT FOR MAINTENANCE DECISIONS"),
        )
