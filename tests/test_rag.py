"""Tests for the Maintenance RAG Engine (TDD §4.1.8, Component 8).

All offline: hashing embedder + numpy store + extractive generator, so the
suite needs no faiss / sentence-transformers / Ollama and stays deterministic
(same spirit as the demo regression set, TDD §5.2).
"""

from __future__ import annotations

import numpy as np
import pytest

from scanner.config import RagConfig
from scanner.rag.chunk import RecursiveCharacterTextSplitter
from scanner.rag.corpus import load_chunks
from scanner.rag.embed import HashingEmbedder, build_embedder, tokenize
from scanner.rag.engine import build_engine, build_index
from scanner.rag.llm import (ExtractiveGenerator, extract_part_numbers,
                             extract_torque_specs)
from scanner.rag.query import build_query
from scanner.rag.vectorstore import NumpyVectorStore, build_store
from scanner.rag.zones import zone_for_bbox
from scanner.rag.types import Chunk, MaintenanceGuidance, RetrievedChunk
from scanner.types import Finding

CORPUS_DIR = "data/maintenance_corpus"


# -- chunking ---------------------------------------------------------------

def test_splitter_respects_chunk_size():
    text = ("Para one sentence. " * 30) + "\n\n" + ("Para two sentence. " * 30)
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
    chunks = splitter.split(text)
    assert len(chunks) > 1
    # allow a little slack for the overlap tail
    assert all(len(c) <= 200 + 30 for c in chunks)


def test_splitter_overlap_must_be_smaller():
    with pytest.raises(ValueError):
        RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=100)


def test_splitter_short_text_single_chunk():
    chunks = RecursiveCharacterTextSplitter(800, 100).split("short text")
    assert chunks == ["short text"]


# -- zones ------------------------------------------------------------------

def test_zone_grid_corners():
    w, h = 640.0, 480.0
    assert zone_for_bbox((0, 0, 20, 20), w, h) == "forward fuselage crown"
    assert zone_for_bbox((620, 460, 640, 480), w, h) == "aft fuselage lower / tail belly"
    assert "mid fuselage" in zone_for_bbox((300, 220, 340, 260), w, h)


def test_zone_unknown_dims():
    assert zone_for_bbox((0, 0, 10, 10), 0, 0) == "unspecified zone"


# -- query construction -----------------------------------------------------

def test_build_query_humanizes_and_adds_zone():
    f = Finding(id="f-1", cls="missing_rivet", severity="high")
    q = build_query(f, zone="wing root")
    assert "high-severity" in q
    assert "missing rivet" in q
    assert "wing root" in q


def test_build_query_without_zone():
    f = Finding(id="f-1", cls="dent", severity="medium")
    q = build_query(f, zone="unspecified zone")
    assert "located at" not in q


# -- embedder ---------------------------------------------------------------

def test_tokenize_keeps_part_numbers():
    toks = tokenize("Install NAS1097AD4 and 2024-T3 sheet.")
    assert "nas1097ad4" in toks
    assert "2024-t3" in toks


def test_hashing_embedder_unit_norm_and_deterministic():
    emb = HashingEmbedder(dim=256)
    a = emb.embed(["dent repair on fuselage skin"])
    b = emb.embed(["dent repair on fuselage skin"])
    assert a.shape == (1, 256)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), [1.0], atol=1e-5)


def test_hashing_embedder_similarity_orders_by_overlap():
    emb = HashingEmbedder(dim=512)
    q = emb.embed(["high severity dent on fuselage skin"])[0]
    near = emb.embed(["dent on the fuselage skin repair"])[0]
    far = emb.embed(["lightning strike bonding jumper resistance"])[0]
    assert float(near @ q) > float(far @ q)


def test_build_embedder_falls_back_to_hashing():
    emb = build_embedder("sentence-transformers", dim=128, st_model="nope-not-real")
    # sentence-transformers not installed in CI -> hashing fallback
    assert isinstance(emb, HashingEmbedder)


# -- vector store -----------------------------------------------------------

def _toy_chunks():
    return [
        Chunk(id="c0", text="dent repair flush patch rivet", source="a.md", section="S1"),
        Chunk(id="c1", text="corrosion alodine primer topcoat", source="b.md", section="S2"),
        Chunk(id="c2", text="crack stop-drill doubler fastener", source="c.md", section="S3"),
    ]


def test_numpy_store_search_and_persist(tmp_path):
    emb = HashingEmbedder(dim=256)
    chunks = _toy_chunks()
    store = NumpyVectorStore(dim=256, embedder_name=emb.name)
    store.add(emb.embed([c.text for c in chunks]), chunks)

    res = store.search(emb.embed(["crack doubler repair"])[0], top_k=2)
    assert res[0].chunk.id == "c2"
    assert len(res) == 2

    path = tmp_path / "idx" / "index"
    store.save(path)
    assert NumpyVectorStore.exists(path)
    loaded = NumpyVectorStore.load(path)
    assert len(loaded) == 3
    res2 = loaded.search(emb.embed(["crack doubler repair"])[0], top_k=1)
    assert res2[0].chunk.id == "c2"


def test_build_store_falls_back_to_numpy():
    store = build_store("faiss", dim=64)
    # faiss not installed -> numpy fallback
    assert isinstance(store, NumpyVectorStore)


def test_store_dim_mismatch_raises():
    store = NumpyVectorStore(dim=8)
    with pytest.raises(ValueError):
        store.add(np.zeros((1, 4), dtype=np.float32), [_toy_chunks()[0]])


# -- extraction (offline generator) -----------------------------------------

def test_extract_part_numbers():
    text = "Install NAS1097AD4 wet, doubler DBL-2024-T3-040 (PN 51-1042), PR-1440."
    pns = extract_part_numbers(text)
    assert "NAS1097AD4" in pns
    assert "DBL-2024-T3-040" in pns
    assert any("51-1042" in p for p in pns)


def test_extract_torque_specs():
    text = ("Torque the bonding stud nut to 20–25 in-lb. "
            "Panel screws torque 18-22 in-lb. The sky is blue.")
    specs = extract_torque_specs(text)
    assert any("20" in s and "25" in s for s in specs)
    assert any("18" in s for s in specs)


def test_extractive_generator_shape():
    chunks = _toy_chunks()
    retrieved = [RetrievedChunk(chunks[0], 0.9), RetrievedChunk(chunks[2], 0.4)]
    f = Finding(id="f-1", cls="dent", severity="high")
    g = ExtractiveGenerator().generate(f, "dent repair", retrieved, zone="wing root")
    assert isinstance(g, MaintenanceGuidance)
    assert g.finding_id == "f-1"
    assert g.generator == "extractive"
    assert g.repair_summary
    assert g.zone == "wing root"
    # round-trips through the JSON contract
    d = g.to_dict()
    g2 = MaintenanceGuidance.from_dict(d)
    assert g2.finding_id == "f-1"
    assert g2.part_numbers == g.part_numbers


# -- end-to-end engine over the real bundled corpus -------------------------

@pytest.fixture
def rag_cfg(tmp_path) -> RagConfig:
    return RagConfig(
        enabled=True,
        corpus_dir=CORPUS_DIR,
        index_path=str(tmp_path / "rag_index" / "index"),
        trigger_severities=["high"],
        embedder="hashing",
        embedding_dim=512,
        vector_store="numpy",
        generator="extractive",
        top_k=4,
    )


def test_load_chunks_from_corpus():
    chunks = load_chunks(CORPUS_DIR, chunk_size=800, chunk_overlap=120)
    assert len(chunks) > 5
    assert all(c.source.endswith(".md") for c in chunks)
    assert any("dent" in c.text.lower() for c in chunks)
    # README is excluded from the index
    assert all(c.source.lower() != "readme.md" for c in chunks)


def test_build_index_and_engine_dent(rag_cfg):
    n = build_index(rag_cfg)
    assert n > 0

    engine = build_engine(rag_cfg)
    assert engine is not None

    f = Finding(id="f-0001", cls="dent", severity="high",
                bbox=(100, 100, 160, 160))
    assert engine.should_run(f)
    g = engine.guidance_for_finding(f, frame_width=640, frame_height=480)
    assert g.repair_summary
    blob = " ".join(r.chunk.text.lower() for r in g.retrieved)
    assert "dent" in blob          # retrieved the right material
    assert g.references


def test_engine_trigger_policy(rag_cfg):
    build_index(rag_cfg)
    engine = build_engine(rag_cfg)
    assert engine.should_run(Finding(id="x", cls="dent", severity="high"))
    assert not engine.should_run(Finding(id="x", cls="dent", severity="low"))


def test_build_engine_disabled_returns_none(rag_cfg):
    rag_cfg = rag_cfg.model_copy(update={"enabled": False})
    assert build_engine(rag_cfg) is None


def test_build_engine_missing_index_returns_none(rag_cfg):
    # index never built at this path
    assert build_engine(rag_cfg) is None
