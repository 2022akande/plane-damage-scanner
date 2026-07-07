"""Vector store (TDD §4.1.8, Component 8).

Persists chunk vectors + metadata to disk and answers top-k cosine queries.

* :class:`NumpyVectorStore` — the **default, dependency-free** path. Vectors are
  unit-norm, so cosine similarity is a single matrix-vector product. At demo
  corpus scale (hundreds–thousands of chunks) brute force is microseconds and
  needs nothing beyond numpy, satisfying the offline N1 rule with zero install.
* :class:`FaissVectorStore` — optional accelerator for larger corpora; selected
  via config ``rag.vector_store: faiss``. Same on-disk format (an ``.npz`` of
  vectors + a JSON sidecar of chunks) so you can switch back and forth.

On-disk layout for an index at ``path/index``:
    path/index.npz   — float32 array "vectors" (n, dim)
    path/index.json  — {"embedder", "dim", "chunks": [...]}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from .types import Chunk, RetrievedChunk


class NumpyVectorStore:
    name = "numpy"

    def __init__(self, dim: int, embedder_name: str = ""):
        self.dim = dim
        self.embedder_name = embedder_name
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._chunks: List[Chunk] = []

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, vectors: np.ndarray, chunks: List[Chunk]) -> None:
        if vectors.shape[0] != len(chunks):
            raise ValueError("vectors and chunks length mismatch")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)])
        self._chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, top_k: int = 4) -> List[RetrievedChunk]:
        if len(self._chunks) == 0:
            return []
        q = query_vec.reshape(-1).astype(np.float32)
        scores = self._vectors @ q                      # cosine (unit-norm rows)
        k = min(top_k, len(self._chunks))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [RetrievedChunk(self._chunks[i], float(scores[i])) for i in idx]

    # -- persistence ---------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), vectors=self._vectors)
        meta = {
            "embedder": self.embedder_name,
            "dim": self.dim,
            "store": self.name,
            "chunks": [c.to_dict() for c in self._chunks],
        }
        path.with_suffix(".json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NumpyVectorStore":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        store = cls(dim=int(meta["dim"]), embedder_name=meta.get("embedder", ""))
        with np.load(path.with_suffix(".npz")) as data:
            store._vectors = data["vectors"].astype(np.float32)
        store._chunks = [Chunk.from_dict(c) for c in meta["chunks"]]
        return store

    @staticmethod
    def exists(path: str | Path) -> bool:
        path = Path(path)
        return path.with_suffix(".npz").is_file() and \
            path.with_suffix(".json").is_file()


class FaissVectorStore(NumpyVectorStore):
    """FAISS-backed search with the same on-disk format. Optional dependency."""

    name = "faiss"

    def __init__(self, dim: int, embedder_name: str = ""):
        super().__init__(dim, embedder_name)
        import faiss  # optional dep
        self._faiss = faiss
        self._index = faiss.IndexFlatIP(dim)   # inner product on unit vectors

    def add(self, vectors: np.ndarray, chunks: List[Chunk]) -> None:
        super().add(vectors, chunks)
        self._index.add(np.ascontiguousarray(vectors.astype(np.float32)))

    def search(self, query_vec: np.ndarray, top_k: int = 4) -> List[RetrievedChunk]:
        if len(self._chunks) == 0:
            return []
        q = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))
        k = min(top_k, len(self._chunks))
        scores, idx = self._index.search(q, k)
        return [RetrievedChunk(self._chunks[i], float(s))
                for s, i in zip(scores[0], idx[0]) if i >= 0]

    @classmethod
    def load(cls, path: str | Path) -> "FaissVectorStore":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        store = cls(dim=int(meta["dim"]), embedder_name=meta.get("embedder", ""))
        with np.load(path.with_suffix(".npz")) as data:
            vecs = data["vectors"].astype(np.float32)
        store._chunks = [Chunk.from_dict(c) for c in meta["chunks"]]
        store._vectors = vecs
        if len(vecs):
            store._index.add(np.ascontiguousarray(vecs))
        return store


def build_store(kind: str, dim: int, embedder_name: str = ""):
    """Pick a vector store from config, falling back to numpy if FAISS absent."""
    if kind == "faiss":
        try:
            return FaissVectorStore(dim, embedder_name)
        except Exception as exc:
            import warnings
            warnings.warn(f"falling back to NumpyVectorStore: faiss unavailable ({exc})")
    return NumpyVectorStore(dim, embedder_name)


def load_store(kind: str, path: str | Path):
    """Load a persisted store, preferring FAISS only if available."""
    if kind == "faiss":
        try:
            return FaissVectorStore.load(path)
        except Exception as exc:
            import warnings
            warnings.warn(f"loading NumpyVectorStore instead of faiss ({exc})")
    return NumpyVectorStore.load(path)
