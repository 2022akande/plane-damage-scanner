"""Recursive character text splitter (TDD §4.1.8, Component 8).

A dependency-free implementation of the LangChain-style
``RecursiveCharacterTextSplitter``: split on the largest natural boundary that
keeps pieces under ``chunk_size``, falling back to finer separators, and carry a
character ``chunk_overlap`` between adjacent chunks so a procedure that straddles
a boundary is still retrievable whole. Aircraft manuals have highly structured
paragraphs, so paragraph/sentence boundaries are tried before raw character cuts.
"""

from __future__ import annotations

from typing import List

# Tried in order, coarsest first. "" is the final fallback (hard char split).
_DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


class RecursiveCharacterTextSplitter:
    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        separators: tuple[str, ...] = _DEFAULT_SEPARATORS,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def split(self, text: str) -> List[str]:
        splits = self._split_recursive(text, self.separators)
        return self._merge(splits)

    # -- internals -----------------------------------------------------------

    def _split_recursive(self, text: str, separators: tuple[str, ...]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text] if text else []

        sep = separators[0]
        rest = separators[1:] or ("",)

        if sep == "":
            # Hard cut into chunk_size pieces — last resort.
            return [text[i:i + self.chunk_size]
                    for i in range(0, len(text), self.chunk_size)]

        pieces = _split_keepsep(text, sep)
        out: List[str] = []
        for piece in pieces:
            if len(piece) <= self.chunk_size:
                if piece:
                    out.append(piece)
            else:
                out.extend(self._split_recursive(piece, rest))
        return out

    def _merge(self, splits: List[str]) -> List[str]:
        """Greedily pack small splits up to chunk_size, with char overlap."""
        chunks: List[str] = []
        current = ""
        for s in splits:
            if not current:
                current = s
            elif len(current) + len(s) <= self.chunk_size:
                current += s
            else:
                chunks.append(current.strip())
                tail = current[-self.chunk_overlap:] if self.chunk_overlap else ""
                current = (tail + s) if len(tail) + len(s) <= self.chunk_size else s
        if current.strip():
            chunks.append(current.strip())
        return [c for c in chunks if c]


def _split_keepsep(text: str, sep: str) -> List[str]:
    """Split on ``sep`` but keep the separator attached to the left piece."""
    parts = text.split(sep)
    out: List[str] = []
    for i, p in enumerate(parts):
        if i < len(parts) - 1:
            out.append(p + sep)
        elif p:
            out.append(p)
    return out
