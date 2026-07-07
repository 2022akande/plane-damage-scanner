"""Findings store (TDD §4.1.5): SQLite + evidence files on disk. Zero-ops.

Two tables: ``sessions`` and ``findings``. Evidence crops/frames live on disk;
the DB holds their paths. The UI's "mark reviewed / false positive" toggle
writes ``review_status`` back here (doubles as label-correction data).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from .types import Finding

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    source       TEXT NOT NULL,
    model_name   TEXT,
    model_version TEXT,
    conf_threshold REAL,
    created_at   TEXT NOT NULL,
    frame_count  INTEGER DEFAULT 0,
    finding_count INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS findings (
    session_id    TEXT NOT NULL REFERENCES sessions(session_id),
    finding_id    TEXT NOT NULL,
    class         TEXT NOT NULL,
    severity      TEXT NOT NULL,
    confidence    REAL NOT NULL,
    first_seen_ts REAL,
    last_seen_ts  REAL,
    bbox_xyxy     TEXT,
    evidence_crop TEXT,
    review_status TEXT DEFAULT 'unreviewed',
    detection_count INTEGER DEFAULT 1,
    PRIMARY KEY (session_id, finding_id)
);
CREATE INDEX IF NOT EXISTS idx_findings_session ON findings(session_id);
CREATE TABLE IF NOT EXISTS guidance (
    session_id  TEXT NOT NULL,
    finding_id  TEXT NOT NULL,
    generator   TEXT,
    guidance_json TEXT NOT NULL,
    created_at  TEXT,
    PRIMARY KEY (session_id, finding_id)
);
"""


class FindingsStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def create_session(self, session_id: str, source: str, model_name: str,
                        model_version: str, conf_threshold: float,
                        created_at: str) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO sessions "
                "(session_id, source, model_name, model_version, conf_threshold, "
                " created_at) VALUES (?,?,?,?,?,?)",
                (session_id, source, model_name, model_version, conf_threshold,
                 created_at),
            )

    def save_findings(self, session_id: str, findings: list[Finding],
                      frame_count: int) -> None:
        with self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO findings "
                "(session_id, finding_id, class, severity, confidence, "
                " first_seen_ts, last_seen_ts, bbox_xyxy, evidence_crop, "
                " review_status, detection_count) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [(session_id, f.id, f.cls, f.severity, f.confidence,
                  f.first_seen_ts, f.last_seen_ts, json.dumps(list(f.bbox)),
                  f.evidence_crop, f.review_status, f.detection_count)
                 for f in findings],
            )
            c.execute(
                "UPDATE sessions SET frame_count=?, finding_count=? "
                "WHERE session_id=?",
                (frame_count, len(findings), session_id),
            )

    def get_findings(self, session_id: str) -> list[Finding]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM findings WHERE session_id=? ORDER BY first_seen_ts",
                (session_id,),
            ).fetchall()
        return [self._row_to_finding(r) for r in rows]

    def list_sessions(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM sessions ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    def save_guidance(self, session_id: str, finding_id: str,
                      guidance: dict, created_at: str = "") -> None:
        """Persist RAG guidance (a JSON-able dict) against a finding.

        Kept decoupled from :mod:`scanner.rag` — the store only sees a dict, so
        it has no dependency on the RAG package (or numpy) at import time.
        """
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO guidance "
                "(session_id, finding_id, generator, guidance_json, created_at) "
                "VALUES (?,?,?,?,?)",
                (session_id, finding_id, guidance.get("generator"),
                 json.dumps(guidance), created_at),
            )

    def get_guidance(self, session_id: str, finding_id: str) -> Optional[dict]:
        with self._conn() as c:
            row = c.execute(
                "SELECT guidance_json FROM guidance "
                "WHERE session_id=? AND finding_id=?",
                (session_id, finding_id),
            ).fetchone()
        return json.loads(row["guidance_json"]) if row else None

    def get_all_guidance(self, session_id: str) -> dict[str, dict]:
        """Map finding_id -> guidance dict for a whole session (UI bulk load)."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT finding_id, guidance_json FROM guidance "
                "WHERE session_id=?",
                (session_id,),
            ).fetchall()
        return {r["finding_id"]: json.loads(r["guidance_json"]) for r in rows}

    def set_review_status(self, session_id: str, finding_id: str,
                          status: str) -> None:
        if status not in {"unreviewed", "reviewed", "false_positive"}:
            raise ValueError(f"invalid review status: {status}")
        with self._conn() as c:
            c.execute(
                "UPDATE findings SET review_status=? "
                "WHERE session_id=? AND finding_id=?",
                (status, session_id, finding_id),
            )

    @staticmethod
    def _row_to_finding(r: sqlite3.Row) -> Finding:
        bbox = tuple(json.loads(r["bbox_xyxy"])) if r["bbox_xyxy"] else (0, 0, 0, 0)
        return Finding(
            id=r["finding_id"],
            cls=r["class"],
            severity=r["severity"],
            confidence=r["confidence"],
            first_seen_ts=r["first_seen_ts"],
            last_seen_ts=r["last_seen_ts"],
            bbox=bbox,  # type: ignore[arg-type]
            evidence_crop=r["evidence_crop"],
            review_status=r["review_status"],
            detection_count=r["detection_count"],
        )
