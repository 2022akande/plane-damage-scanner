"""Demo regression set (TDD §5.2).

A fixed input run through the whole findings pipeline, asserted against a
committed golden snapshot, so a model/threshold/dedup change cannot silently
break the demo. With the deterministic MockDetector the snapshot is exact; when
a real YOLO model is wired in, swap the source for the ~50 labelled demo frames
and relax the assertion to count/recall bounds.
"""

import datetime as dt
import json
from pathlib import Path

from scanner.ingest import SyntheticSource
from scanner.pipeline import run_scan

_GOLDEN = Path(__file__).parent / "fixtures" / "regression_expected.json"


def _run(cfg, tmp_path, seed, count, now=None):
    cfg = cfg.model_copy(deep=True)
    cfg.report.out_dir = str(tmp_path / "reports")
    cfg.store.db_path = str(tmp_path / "scans.db")
    src = SyntheticSource(count=count, cfg=cfg.ingest, seed=seed)
    return run_scan("regression", cfg, frame_source=src, now=now)


def test_regression_matches_golden(cfg, tmp_path):
    golden = json.loads(_GOLDEN.read_text(encoding="utf-8"))
    result = _run(cfg, tmp_path, golden["seed"], golden["count"])

    assert result.frame_count == golden["frame_count"]
    actual = [
        {"id": f.id, "class": f.cls, "severity": f.severity,
         "confidence": round(f.confidence, 4),
         "detection_count": f.detection_count}
        for f in result.findings
    ]
    assert actual == golden["findings"], (
        "demo findings drifted from the golden snapshot — if intentional, "
        "regenerate tests/fixtures/regression_expected.json"
    )


def test_pipeline_is_deterministic(cfg, tmp_path):
    # Pin `now` so the time-derived session id (and thus the evidence_crop
    # path inside to_report_dict) is identical across the two runs — otherwise
    # two runs straddling a wall-clock second differ only by that timestamp.
    now = dt.datetime(2026, 6, 12, 14, 3, 22)
    a = _run(cfg, tmp_path / "a", 7, 30, now=now)
    b = _run(cfg, tmp_path / "b", 7, 30, now=now)
    assert [f.to_report_dict() for f in a.findings] == \
        [f.to_report_dict() for f in b.findings]
