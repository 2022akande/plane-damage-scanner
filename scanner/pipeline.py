"""Pipeline orchestration (TDD §4): ingest → preprocess → detect → post-process
→ store → report.

Ties the components together behind one :func:`run_scan` call. Evidence crops
are written with OpenCV when available; without it, findings are still produced
(crops are simply skipped) so the pipeline runs in any environment.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .config import AppConfig
from .detect import build_detector
from .detect.base import Detector as DetectorProto
from .ingest import FrameSource, open_source
from .postprocess import Deduper, nms
from .preprocess import apply_clahe
from .report import export
from .store import FindingsStore
from .types import Finding

ProgressCb = Callable[[int, Optional[int]], None]


@dataclass
class ScanResult:
    session_id: str
    source: str
    frame_count: int
    findings: list[Finding]
    reports: dict[str, Path]
    model_name: str
    model_version: str
    guidance_count: int = 0


def make_session_id(source: str, now: Optional[_dt.datetime] = None) -> str:
    now = now or _dt.datetime.now()
    stamp = now.strftime("%Y-%m-%dT%H-%M-%S")
    tag = Path(str(source)).stem or "scan"
    return f"{stamp}_{tag}"


def run_scan(
    source: str,
    cfg: AppConfig,
    detector: Optional[DetectorProto] = None,
    frame_source: Optional[FrameSource] = None,
    store: Optional[FindingsStore] = None,
    report_out: Optional[str] = None,
    progress: Optional[ProgressCb] = None,
    now: Optional[_dt.datetime] = None,
) -> ScanResult:
    """Run a full scan session and emit findings + reports.

    ``detector``/``frame_source``/``store`` are injectable for testing; when
    omitted they are built from ``cfg`` (and ``source``).
    """
    if report_out is not None:
        cfg = cfg.model_copy(deep=True)
        cfg.report.out_dir = report_out

    detector = detector or build_detector(cfg.model)
    src = frame_source or open_source(source, cfg.ingest)
    store = store or FindingsStore(cfg.store.db_path)

    session_id = make_session_id(source, now)
    created_at = (now or _dt.datetime.now()).isoformat(timespec="seconds")
    store.create_session(session_id, str(source), detector.name,
                         detector.version, cfg.model.conf_threshold, created_at)

    deduper = Deduper(cfg.postprocess)
    evidence_dir = Path(cfg.report.out_dir) / cfg.report.evidence_dir / session_id

    frame_area = 0.0
    frame_w = 0.0
    frame_h = 0.0
    frame_count = 0
    for frame in src.frames():
        frame_count += 1
        frame_area = float(frame.width * frame.height)
        frame_w, frame_h = float(frame.width), float(frame.height)
        if cfg.preprocess.clahe:
            frame.image = apply_clahe(frame.image, cfg.preprocess)
        dets = detector.detect(frame)
        dets = nms(dets, cfg.model.iou_threshold)
        # Hand the frame image to the deduper so the best-confidence snapshot is
        # retained for evidence cropping without holding the whole video in RAM.
        deduper.add(frame.index, dets, image=frame.image)
        if progress is not None:
            progress(frame_count, None)

    findings = deduper.finalize(frame_area, id_prefix="f")

    # Save evidence crops from each finding's best-frame snapshot (if cv2 present).
    _write_evidence(findings, evidence_dir)
    for f in findings:
        if f.evidence_crop:
            # store path relative to the report dir so HTML thumbnails resolve
            f.evidence_crop = str(
                Path(cfg.report.evidence_dir) / session_id / Path(f.evidence_crop).name
            ).replace("\\", "/")

    store.save_findings(session_id, findings, frame_count)

    # Maintenance RAG guidance (TDD §4.1.8, Component 8). Off unless enabled in
    # config; never blocks the core scan — failures degrade to "no guidance".
    guidance_count = _run_rag(cfg, store, session_id, findings, frame_w, frame_h)

    reports = export(session_id, str(source), cfg, detector.name,
                     detector.version, findings)

    return ScanResult(
        session_id=session_id, source=str(source), frame_count=frame_count,
        findings=findings, reports=reports, model_name=detector.name,
        model_version=detector.version, guidance_count=guidance_count,
    )


def _run_rag(cfg: AppConfig, store: FindingsStore, session_id: str,
             findings: list[Finding], frame_w: float, frame_h: float) -> int:
    """Retrieve + store maintenance guidance for triggered findings.

    Imported lazily so the RAG package (and its numpy-heavy chain) is only
    touched when ``rag.enabled``. Any failure is swallowed: guidance is an
    augmentation, never a gate on the scan.
    """
    if not cfg.rag.enabled:
        return 0
    try:
        import datetime as _d

        from .rag import build_engine

        engine = build_engine(cfg.rag)
        if engine is None:
            return 0
        created = _d.datetime.now().isoformat(timespec="seconds")
        n = 0
        for f in findings:
            if not engine.should_run(f):
                continue
            guidance = engine.guidance_for_finding(f, frame_w, frame_h)
            store.save_guidance(session_id, f.id, guidance.to_dict(), created)
            n += 1
        return n
    except Exception as exc:  # pragma: no cover - defensive
        import warnings
        warnings.warn(f"RAG guidance skipped ({exc})")
        return 0


def _write_evidence(findings: list[Finding], evidence_dir: Path) -> None:
    try:
        import cv2  # type: ignore
    except ImportError:
        return
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for f in findings:
        image = f._best_image
        if image is None:
            continue
        x1, y1, x2, y2 = (int(v) for v in f.bbox)
        crop = image[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if crop.size == 0:
            continue
        path = evidence_dir / f"{f.id}.jpg"
        cv2.imwrite(str(path), crop)
        f.evidence_crop = str(path)
