"""Maintenance RAG Engine (TDD §4.1.8, Component 8).

Ties the RAG components together behind one object:

    finding ──▶ build_query ──▶ retrieve (vector store) ──▶ generate (LLM) ──▶
    MaintenanceGuidance ──▶ store + UI

Construction is via :func:`build_engine`, which mirrors the project's
graceful-degradation philosophy (cf. ``build_detector``): if RAG is disabled in
config, or the index has not been built yet, it returns ``None`` and the
pipeline simply skips guidance — the core scan never breaks because of RAG.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

from ..config import RagConfig
from ..types import Finding
from . import zones
from .corpus import load_chunks
from .embed import Embedder, build_embedder
from .llm import ExtractiveGenerator, Generator, OllamaGenerator
from .query import build_query
from .types import MaintenanceGuidance
from .vectorstore import NumpyVectorStore, build_store, load_store


class MaintenanceRAGEngine:
    def __init__(self, cfg: RagConfig, embedder: Embedder, store,
                 generator: Generator):
        self.cfg = cfg
        self.embedder = embedder
        self.store = store
        self.generator = generator

    # -- retrieval / generation ---------------------------------------------

    def retrieve(self, query: str):
        qv = self.embedder.embed([query])[0]
        return self.store.search(qv, top_k=self.cfg.top_k)

    def guidance_for_finding(
        self, finding: Finding, frame_width: float = 0.0,
        frame_height: float = 0.0,
    ) -> MaintenanceGuidance:
        zone = None
        if self.cfg.use_zone_hint:
            zone = zones.zone_for_bbox(finding.bbox, frame_width, frame_height)
        query = build_query(finding, zone)
        retrieved = self.retrieve(query)
        try:
            guidance = self.generator.generate(finding, query, retrieved, zone)
        except Exception as exc:   # e.g. Ollama unreachable mid-run
            warnings.warn(f"generator '{self.generator.name}' failed ({exc}); "
                          f"using extractive fallback")
            guidance = ExtractiveGenerator().generate(
                finding, query, retrieved, zone)
        guidance.disclaimer = self.cfg.disclaimer
        return guidance

    def should_run(self, finding: Finding) -> bool:
        """Trigger policy: which findings get guidance (TDD §4.1.8 trigger)."""
        return finding.severity in self.cfg.trigger_severities


# -- construction -----------------------------------------------------------

def _build_generator(cfg: RagConfig) -> Generator:
    if cfg.generator in ("ollama", "auto"):
        try:
            gen = OllamaGenerator(cfg.ollama_model, cfg.ollama_host,
                                  cfg.ollama_timeout)
            if cfg.generator == "ollama":
                return gen
            # auto: probe once; fall back to extractive if server is absent.
            import requests
            requests.get(f"{gen.host}/api/tags", timeout=2.0).raise_for_status()
            return gen
        except Exception:
            if cfg.generator == "ollama":
                warnings.warn("ollama requested but unreachable; using extractive")
            return ExtractiveGenerator()
    return ExtractiveGenerator()


def build_index(cfg: RagConfig) -> int:
    """Ingest the corpus and persist the vector index. Returns chunk count."""
    chunks = load_chunks(cfg.corpus_dir, cfg.chunk_size, cfg.chunk_overlap)
    if not chunks:
        raise RuntimeError(f"no chunks produced from corpus dir {cfg.corpus_dir}")
    embedder = build_embedder(cfg.embedder, cfg.embedding_dim, cfg.st_model)
    store = build_store(cfg.vector_store, embedder.dim, embedder.name)
    vectors = embedder.embed([c.text for c in chunks])
    store.add(vectors, chunks)
    store.save(cfg.index_path)
    return len(chunks)


def build_engine(cfg: RagConfig) -> Optional[MaintenanceRAGEngine]:
    """Construct an engine, or return None if disabled / index missing."""
    if not cfg.enabled:
        return None
    if not NumpyVectorStore.exists(cfg.index_path):
        warnings.warn(
            f"RAG enabled but no index at {cfg.index_path}; run "
            f"`python -m scanner rag-ingest`. Skipping guidance.")
        return None
    embedder = build_embedder(cfg.embedder, cfg.embedding_dim, cfg.st_model)
    store = load_store(cfg.vector_store, cfg.index_path)
    if store.dim != embedder.dim:
        warnings.warn(
            f"index dim {store.dim} != embedder dim {embedder.dim}; "
            f"rebuild the index. Skipping guidance.")
        return None
    generator = _build_generator(cfg)
    return MaintenanceRAGEngine(cfg, embedder, store, generator)
