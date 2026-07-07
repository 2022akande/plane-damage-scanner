"""Text embedders (TDD §4.1.8, Component 8).

Two interchangeable implementations behind one :class:`Embedder` protocol:

* :class:`HashingEmbedder` — the **default, dependency-free, fully offline**
  path. A hashed bag-of-words (the "hashing trick") with sublinear term
  frequency and L2 normalization. It captures lexical overlap, which is enough
  for a demo corpus of structured maintenance text, and it is *deterministic* —
  the same text always yields the same vector, exactly what the regression
  philosophy (TDD §5.2) needs. No model download, no torch, runs on the N1
  offline machine instantly.
* :class:`SentenceTransformerEmbedder` — the optional accelerator. If
  ``sentence-transformers`` is installed it gives true semantic embeddings;
  selected via config ``rag.embedder: sentence-transformers``.

Both return ``float32`` arrays shaped ``(n, dim)`` with unit-norm rows, so
cosine similarity is a plain dot product downstream.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase alnum tokens, keeping part-number-ish runs (``2024-t3``)."""
    return _TOKEN_RE.findall(text.lower())


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class HashingEmbedder:
    """Deterministic hashed bag-of-words embedding. Offline, no deps."""

    name = "hashing-bow"

    def __init__(self, dim: int = 512):
        if dim < 8:
            raise ValueError("embedding dim too small")
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        h = hashlib.md5(token.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "big") % self.dim
        sign = 1.0 if (h[4] & 1) else -1.0   # signed hashing reduces collisions
        return idx, sign

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[str, int] = {}
            for tok in tokenize(text):
                counts[tok] = counts.get(tok, 0) + 1
            for tok, c in counts.items():
                idx, sign = self._bucket(tok)
                out[row, idx] += sign * (1.0 + math.log(c))   # sublinear tf
        return _l2_normalize(out)


class SentenceTransformerEmbedder:
    """Optional semantic embedder (requires ``sentence-transformers``)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dep

        self._model = SentenceTransformer(model_name)
        self.name = f"st:{model_name}"
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self._model.encode(list(texts), convert_to_numpy=True,
                                  normalize_embeddings=True)
        return vecs.astype(np.float32)


def build_embedder(kind: str, dim: int, st_model: str) -> Embedder:
    """Pick an embedder from config, falling back to hashing if deps absent."""
    if kind == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(st_model)
        except Exception as exc:  # not installed / model unavailable
            import warnings
            warnings.warn(
                f"falling back to HashingEmbedder: sentence-transformers "
                f"unavailable ({exc})"
            )
    return HashingEmbedder(dim=dim)
