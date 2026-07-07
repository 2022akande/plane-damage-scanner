import json

from scanner.ingest import SyntheticSource
from scanner.pipeline import run_scan, make_session_id
from scanner.store import FindingsStore


def test_pipeline_end_to_end_synthetic(cfg, tmp_path):
    cfg = cfg.model_copy(deep=True)
    cfg.report.out_dir = str(tmp_path / "reports")
    cfg.store.db_path = str(tmp_path / "scans.db")

    src = SyntheticSource(count=15, cfg=cfg.ingest, seed=1)
    store = FindingsStore(cfg.store.db_path)
    result = run_scan("synthetic", cfg, frame_source=src, store=store)

    assert result.frame_count == 15
    assert result.reports["json"].is_file()
    assert result.reports["html"].is_file()

    # findings persisted and retrievable
    persisted = store.get_findings(result.session_id)
    assert len(persisted) == len(result.findings)

    # JSON report is valid and self-consistent
    data = json.loads(result.reports["json"].read_text(encoding="utf-8"))
    assert data["summary"]["total"] == len(result.findings)


def test_pipeline_respects_max_frames(cfg, tmp_path):
    cfg = cfg.model_copy(deep=True)
    cfg.report.out_dir = str(tmp_path / "reports")
    cfg.store.db_path = str(tmp_path / "scans.db")
    cfg.ingest.max_frames = 5

    src = SyntheticSource(count=100, cfg=cfg.ingest, seed=1)
    result = run_scan("synthetic", cfg, frame_source=src)
    assert result.frame_count == 5


def test_session_id_format():
    import datetime as dt
    sid = make_session_id("tail_cam.mp4", now=dt.datetime(2026, 6, 12, 14, 3, 22))
    assert sid == "2026-06-12T14-03-22_tail_cam"


def test_pipeline_runs_rag_guidance(cfg, tmp_path):
    """With RAG enabled, high-severity findings get stored guidance (§4.1.8)."""
    from scanner.rag import build_index

    cfg = cfg.model_copy(deep=True)
    cfg.report.out_dir = str(tmp_path / "reports")
    cfg.store.db_path = str(tmp_path / "scans.db")
    cfg.rag.enabled = True
    cfg.rag.index_path = str(tmp_path / "rag_index" / "index")
    # widen the trigger so the synthetic run reliably produces guidance
    cfg.rag.trigger_severities = ["low", "medium", "high"]
    build_index(cfg.rag)

    src = SyntheticSource(count=40, cfg=cfg.ingest, seed=3)
    store = FindingsStore(cfg.store.db_path)
    result = run_scan("synthetic", cfg, frame_source=src, store=store)

    if result.findings:
        assert result.guidance_count == len(result.findings)
        g = store.get_guidance(result.session_id, result.findings[0].id)
        assert g is not None
        assert g["query"]
        assert g["references"]
