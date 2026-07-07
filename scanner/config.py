"""Typed, validated configuration (TDD F8, §8 — YAML + pydantic).

A single YAML file drives the whole pipeline. Loading goes through
``AppConfig.load`` which validates and surfaces clear errors before any work
starts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ModelConfig(BaseModel):
    name: str = "yolo11s-defect"
    version: str = "0.0.0"
    weights: Optional[str] = None
    device: str = "auto"
    imgsz: int = 640
    conf_threshold: float = Field(0.35, ge=0.0, le=1.0)
    iou_threshold: float = Field(0.45, ge=0.0, le=1.0)
    classes: list[str] = Field(default_factory=list)

    @field_validator("classes")
    @classmethod
    def _non_empty_unique(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("model.classes must list at least one class")
        if len(set(v)) != len(v):
            raise ValueError("model.classes must be unique")
        return v


class IngestConfig(BaseModel):
    sample_fps: float = Field(2.0, gt=0.0)
    max_frames: Optional[int] = Field(None, ge=1)
    queue_size: int = Field(64, ge=1)


class PreprocessConfig(BaseModel):
    clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_grid: int = Field(8, ge=1)


class SeverityConfig(BaseModel):
    class_weights: dict[str, float] = Field(default_factory=dict)
    thresholds: dict[str, float] = Field(
        default_factory=lambda: {"medium": 0.15, "high": 0.35}
    )

    @model_validator(mode="after")
    def _check_thresholds(self) -> "SeverityConfig":
        if "medium" not in self.thresholds or "high" not in self.thresholds:
            raise ValueError("severity.thresholds needs 'medium' and 'high'")
        if self.thresholds["high"] < self.thresholds["medium"]:
            raise ValueError("severity.thresholds: high must be >= medium")
        return self


class PostprocessConfig(BaseModel):
    dedup_iou: float = Field(0.5, ge=0.0, le=1.0)
    dedup_max_gap_frames: int = Field(5, ge=0)
    severity: SeverityConfig = Field(default_factory=SeverityConfig)


class ReportConfig(BaseModel):
    out_dir: str = "reports"
    evidence_dir: str = "evidence"
    disclaimer: str = "DEMO — NOT FOR MAINTENANCE DECISIONS"


class StoreConfig(BaseModel):
    db_path: str = "scans.db"


class RagConfig(BaseModel):
    """Maintenance RAG Engine (TDD §4.1.8, Component 8).

    Off by default so the core scan is unchanged unless explicitly enabled.
    All defaults run fully offline (N1) with zero extra dependencies; the
    sentence-transformers / FAISS / Ollama options are opt-in accelerators.
    """

    enabled: bool = False
    corpus_dir: str = "data/maintenance_corpus"
    index_path: str = "rag_index/index"
    # Which severities trigger guidance retrieval when a finding is saved.
    trigger_severities: list[str] = Field(default_factory=lambda: ["high"])
    use_zone_hint: bool = True

    # Chunking (RecursiveCharacterTextSplitter).
    chunk_size: int = Field(800, ge=64)
    chunk_overlap: int = Field(120, ge=0)

    # Embedder: "hashing" (offline default) | "sentence-transformers".
    embedder: str = "hashing"
    embedding_dim: int = Field(512, ge=8)
    st_model: str = "all-MiniLM-L6-v2"

    # Vector store: "numpy" (offline default) | "faiss".
    vector_store: str = "numpy"
    top_k: int = Field(4, ge=1)

    # Generator: "extractive" (offline default) | "ollama" | "auto".
    generator: str = "extractive"
    ollama_model: str = "llama3.2:3b"
    ollama_host: str = "http://localhost:11434"
    ollama_timeout: float = Field(30.0, gt=0.0)

    disclaimer: str = "DEMO — NOT FOR MAINTENANCE DECISIONS"

    @field_validator("embedder")
    @classmethod
    def _known_embedder(cls, v: str) -> str:
        if v not in {"hashing", "sentence-transformers"}:
            raise ValueError("rag.embedder must be 'hashing' or "
                             "'sentence-transformers'")
        return v

    @field_validator("vector_store")
    @classmethod
    def _known_store(cls, v: str) -> str:
        if v not in {"numpy", "faiss"}:
            raise ValueError("rag.vector_store must be 'numpy' or 'faiss'")
        return v

    @field_validator("generator")
    @classmethod
    def _known_generator(cls, v: str) -> str:
        if v not in {"extractive", "ollama", "auto"}:
            raise ValueError("rag.generator must be 'extractive', 'ollama', "
                             "or 'auto'")
        return v

    @field_validator("trigger_severities")
    @classmethod
    def _valid_severities(cls, v: list[str]) -> list[str]:
        allowed = {"low", "medium", "high"}
        bad = set(v) - allowed
        if bad:
            raise ValueError(f"rag.trigger_severities unknown: {sorted(bad)}")
        return v

    @model_validator(mode="after")
    def _overlap_lt_size(self) -> "RagConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("rag.chunk_overlap must be < rag.chunk_size")
        return self


class AppConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    rag: RagConfig = Field(default_factory=RagConfig)

    @model_validator(mode="after")
    def _severity_classes_known(self) -> "AppConfig":
        unknown = set(self.postprocess.severity.class_weights) - set(self.model.classes)
        if unknown:
            raise ValueError(
                f"severity.class_weights references unknown classes: {sorted(unknown)}"
            )
        return self

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"config not found: {p}")
        with p.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.model_validate(raw)
