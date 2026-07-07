import json

from scanner.report import build_report_dict, export
from scanner.types import Finding


def _findings():
    return [
        Finding(id="f-0001", cls="dent", severity="medium", confidence=0.81,
                first_seen_ts=12.5, last_seen_ts=14.0, bbox=(412, 220, 470, 268),
                evidence_crop="evidence/sess/f-0001.jpg"),
        Finding(id="f-0002", cls="crack", severity="high", confidence=0.92,
                first_seen_ts=1.0, last_seen_ts=1.0, bbox=(10, 10, 50, 60)),
    ]


def test_report_dict_matches_contract(cfg):
    rep = build_report_dict("sess", "tail_cam.mp4", cfg, "yolo11s-defect",
                            "0.3.0", _findings())
    assert rep["session_id"] == "sess"
    assert rep["model"]["conf_threshold"] == cfg.model.conf_threshold
    assert rep["disclaimer"] == cfg.report.disclaimer
    assert rep["summary"]["total"] == 2
    assert rep["summary"]["by_severity"]["high"] == 1
    f0 = rep["findings"][0]
    assert set(f0) >= {"id", "class", "severity", "confidence", "first_seen_ts",
                       "last_seen_ts", "bbox_xyxy", "evidence_crop", "review_status"}


def test_export_writes_json_and_html(cfg, tmp_path):
    cfg = cfg.model_copy(deep=True)
    cfg.report.out_dir = str(tmp_path)
    paths = export("sess", "tail_cam.mp4", cfg, "yolo11s-defect", "0.3.0",
                   _findings())
    assert paths["json"].is_file() and paths["html"].is_file()

    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["findings"][1]["class"] == "crack"

    html = paths["html"].read_text(encoding="utf-8")
    assert cfg.report.disclaimer in html         # mandatory DEMO watermark
    assert "f-0001" in html
