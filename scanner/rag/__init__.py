"""Maintenance RAG Engine (TDD §4.1.8, Component 8).

Retrieval-augmented guidance for findings: when a finding is saved (e.g. a
high-severity dent), the engine builds a textual query, retrieves matching
chunks from an offline vector index of maintenance manuals, and generates a
repair summary with part numbers and torque specs — stored against the finding
and shown in the Review UI.

Everything runs offline (TDD N1): the default embedder is a deterministic
hashed bag-of-words, the default vector store is brute-force numpy, and the
default generator extracts (does not hallucinate) from the retrieved text.
FAISS, sentence-transformers, and a local Ollama LLM are optional accelerators
selected via config.
"""

from .engine import MaintenanceRAGEngine, build_engine, build_index
from .types import Chunk, MaintenanceGuidance, RetrievedChunk

__all__ = [
    "MaintenanceRAGEngine",
    "build_engine",
    "build_index",
    "Chunk",
    "RetrievedChunk",
    "MaintenanceGuidance",
]
