"""Corpus loading + chunking (TDD §4.1.8, Component 8).

Reads the maintenance knowledge base from a directory of ``.md`` / ``.txt``
(and, if ``pypdf`` is installed, ``.pdf``) files, splits each file into
heading-anchored sections, then applies the recursive character splitter within
each section. Carrying the nearest heading as ``Chunk.section`` keeps citations
meaningful ("srm_metallic_skin.md — 51-10-00 Dents in Pressurized Fuselage
Skin") and respects the structured layout of real manuals.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from .chunk import RecursiveCharacterTextSplitter
from .types import Chunk

_TEXT_EXTS = {".md", ".txt", ".markdown"}
# Markdown ATX heading, or a numbered/section heading like "51-10-00 Title"
# or "Chapter 4 — ...". Used to break a document into citable sections.
_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+.+"
    r"|(?:\d+[-.]){1,}\d+\s+\S.*"
    r"|Chapter\s+\d+.*)$"
)


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # optional dep
    except ImportError:
        import warnings
        warnings.warn(f"skipping {path.name}: pypdf not installed for PDF ingest")
        return ""
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _split_sections(text: str) -> List[tuple[str, str]]:
    """Return (heading, body) pairs. Text before the first heading is "preamble"."""
    sections: List[tuple[str, str]] = []
    heading = "preamble"
    buf: List[str] = []
    for line in text.splitlines():
        if _HEADING_RE.match(line.strip()) and line.strip():
            if buf:
                sections.append((heading, "\n".join(buf).strip()))
                buf = []
            heading = re.sub(r"^#{1,6}\s+", "", line.strip())
        else:
            buf.append(line)
    if buf:
        sections.append((heading, "\n".join(buf).strip()))
    return [(h, b) for h, b in sections if b]


def load_chunks(corpus_dir: str | Path, chunk_size: int = 800,
                chunk_overlap: int = 120) -> List[Chunk]:
    """Load and chunk every supported file under ``corpus_dir``."""
    root = Path(corpus_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus dir not found: {root}")

    splitter = RecursiveCharacterTextSplitter(chunk_size, chunk_overlap)
    chunks: List[Chunk] = []
    files = sorted(p for p in root.rglob("*")
                   if p.is_file() and p.suffix.lower() in _TEXT_EXTS | {".pdf"}
                   and p.name.lower() != "readme.md")
    for path in files:
        if path.suffix.lower() == ".pdf":
            text = _read_pdf(path)
        else:
            text = _read_text_file(path)
        if not text.strip():
            continue
        ordinal = 0
        for heading, body in _split_sections(text):
            for piece in splitter.split(body):
                chunks.append(Chunk(
                    id=f"{path.name}:{ordinal:04d}",
                    text=piece,
                    source=path.name,
                    section=heading,
                    ordinal=ordinal,
                ))
                ordinal += 1
    return chunks
