"""Answer generators (TDD §4.1.8, Component 8).

Behind one :class:`Generator` protocol:

* :class:`ExtractiveGenerator` — the **default, fully offline, deterministic**
  path. It does not hallucinate: it pulls a repair summary, part numbers, and
  torque specs *directly out of the retrieved chunks* with regexes. This keeps
  the demo honest (TDD §10 — nobody should treat output as airworthiness data)
  and runs with zero extra dependencies on the N1 offline machine.
* :class:`OllamaGenerator` — the optional local-LLM path. Calls a local Ollama
  server (e.g. ``llama3.2:3b`` / ``mistral:7b``) over HTTP, still 100% offline
  (no cloud, satisfying N1), to phrase a fluent summary grounded in the same
  retrieved chunks. Falls back to extraction if Ollama is unreachable.

Both consume the same retrieved chunks and emit the same
:class:`~scanner.rag.types.MaintenanceGuidance` shape.
"""

from __future__ import annotations

import re
from typing import List, Optional, Protocol, runtime_checkable

from ..types import Finding
from .types import MaintenanceGuidance, RetrievedChunk

# Illustrative part-number shapes: "PN 51-1042", "NAS1097AD4", "DBL-2024-T3-040",
# "PR-1440", "EP-420", "CR3213-4". A token with >=2 uppercase letters/digits and
# at least one digit, optionally hyphenated.
_PN_EXPLICIT_RE = re.compile(r"\bP/?N\s+([A-Z0-9][A-Z0-9./-]{2,})", re.I)
_PN_CODE_RE = re.compile(r"\b([A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9]+){1,}|[A-Z]{3,}\d{2,}[A-Z0-9]*)\b")
# Torque: "20–25 in-lb", "18-22 in-lb", "20 in-lb", "4.5 N·m".
_TORQUE_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:[–-]\s*\d+(?:\.\d+)?\s*)?(?:in-?lb|ft-?lb|n[·.]?m))",
    re.I,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@runtime_checkable
class Generator(Protocol):
    name: str

    def generate(self, finding: Finding, query: str,
                 retrieved: List[RetrievedChunk],
                 zone: Optional[str]) -> MaintenanceGuidance:
        ...


def _dedup_keep_order(items: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for it in items:
        key = it.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(it.strip())
    return out


def extract_part_numbers(text: str) -> List[str]:
    pns = [m.group(1) for m in _PN_EXPLICIT_RE.finditer(text)]
    pns += [m.group(1) for m in _PN_CODE_RE.finditer(text)]
    # Drop pure words that slipped through (need at least one digit).
    pns = [p for p in pns if any(ch.isdigit() for ch in p)]
    return _dedup_keep_order(pns)


def extract_torque_specs(text: str) -> List[str]:
    specs: List[str] = []
    for sent in _SENT_SPLIT_RE.split(text):
        if _TORQUE_RE.search(sent) and ("torque" in sent.lower()
                                        or "in-lb" in sent.lower()
                                        or "ft-lb" in sent.lower()):
            for m in _TORQUE_RE.finditer(sent):
                specs.append(re.sub(r"\s+", " ", m.group(1)).strip())
    return _dedup_keep_order(specs)


def _summarize_extractive(query: str, retrieved: List[RetrievedChunk],
                          max_sentences: int = 3) -> str:
    """Pick the sentences from the top chunks most relevant to the query."""
    if not retrieved:
        return ("No matching procedure was found in the maintenance corpus. "
                "Refer to the applicable SRM.")
    q_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored: List[tuple[float, int, str]] = []
    for rank, rc in enumerate(retrieved[:3]):
        for sent in _SENT_SPLIT_RE.split(rc.chunk.text):
            s = sent.strip()
            if len(s) < 20:
                continue
            terms = set(re.findall(r"[a-z0-9]+", s.lower()))
            overlap = len(q_terms & terms)
            # Prefer overlap, then higher-ranked chunk, then earlier sentence.
            scored.append((overlap + rc.score, -rank, s))
    if not scored:
        return retrieved[0].chunk.text[:400].strip()
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    picked = [s for _, _, s in scored[:max_sentences]]
    return " ".join(picked)


class ExtractiveGenerator:
    name = "extractive"

    def generate(self, finding: Finding, query: str,
                 retrieved: List[RetrievedChunk],
                 zone: Optional[str]) -> MaintenanceGuidance:
        joined = "\n".join(rc.chunk.text for rc in retrieved)
        return MaintenanceGuidance(
            finding_id=finding.id,
            query=query,
            zone=zone,
            generator=self.name,
            repair_summary=_summarize_extractive(query, retrieved),
            part_numbers=extract_part_numbers(joined),
            torque_specs=extract_torque_specs(joined),
            references=_dedup_keep_order([rc.citation() for rc in retrieved]),
            retrieved=retrieved,
        )


_OLLAMA_PROMPT = """You are an aircraft maintenance assistant. Using ONLY the \
reference excerpts below, write a concise repair summary for the finding. Do not \
invent part numbers or torque values that are not in the excerpts. If the \
excerpts do not cover it, say so.

FINDING: {query}

REFERENCE EXCERPTS:
{context}

Respond in 2-4 sentences describing the repair approach."""


class OllamaGenerator:
    """Local-LLM generation via an Ollama HTTP server. Optional, still offline."""

    def __init__(self, model: str = "llama3.2:3b",
                 host: str = "http://localhost:11434", timeout: float = 30.0):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def _call(self, prompt: str) -> str:
        import requests  # optional dep (in requirements; ships with most envs)

        resp = requests.post(
            f"{self.host}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return (resp.json().get("response") or "").strip()

    def generate(self, finding: Finding, query: str,
                 retrieved: List[RetrievedChunk],
                 zone: Optional[str]) -> MaintenanceGuidance:
        joined = "\n".join(rc.chunk.text for rc in retrieved)
        context = "\n\n".join(
            f"[{rc.citation()}]\n{rc.chunk.text}" for rc in retrieved)
        prompt = _OLLAMA_PROMPT.format(query=query, context=context)
        summary = self._call(prompt)   # raises on failure → engine falls back
        # Part numbers and torque specs are still extracted, not generated, so
        # they cannot be hallucinated even when an LLM writes the prose.
        return MaintenanceGuidance(
            finding_id=finding.id,
            query=query,
            zone=zone,
            generator=self.name,
            repair_summary=summary or _summarize_extractive(query, retrieved),
            part_numbers=extract_part_numbers(joined),
            torque_specs=extract_torque_specs(joined),
            references=_dedup_keep_order([rc.citation() for rc in retrieved]),
            retrieved=retrieved,
        )
