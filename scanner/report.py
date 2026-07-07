"""Report exporter (TDD §4.1.7, §6.2): JSON (machine) + HTML (human) per session.

The JSON follows the findings contract in TDD §6.2 exactly. The HTML is a
self-contained Jinja2-rendered page with thumbnails and the mandatory DEMO
disclaimer (risk mitigation §10).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import AppConfig
from .types import Finding

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def build_report_dict(session_id: str, source: str, cfg: AppConfig,
                      model_name: str, model_version: str,
                      findings: list[Finding]) -> dict:
    """Assemble the findings JSON object (contract §6.2)."""
    return {
        "session_id": session_id,
        "source": source,
        "disclaimer": cfg.report.disclaimer,
        "model": {
            "name": model_name,
            "version": model_version,
            "conf_threshold": cfg.model.conf_threshold,
        },
        "summary": _summary(findings),
        "findings": [f.to_report_dict() for f in findings],
    }


def _summary(findings: list[Finding]) -> dict:
    by_class: dict[str, int] = {}
    by_severity: dict[str, int] = {"low": 0, "medium": 0, "high": 0}
    for f in findings:
        by_class[f.cls] = by_class.get(f.cls, 0) + 1
        by_severity[f.severity] = by_severity.get(f.severity, 0) + 1
    return {"total": len(findings), "by_class": by_class, "by_severity": by_severity}


def write_json(report: dict, out_dir: str | Path, session_id: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{session_id}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def write_html(report: dict, out_dir: str | Path, session_id: str,
               evidence_base: Optional[str] = None) -> Path:
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("report.html.j2")
    html = template.render(report=report, evidence_base=evidence_base or "")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{session_id}.html"
    path.write_text(html, encoding="utf-8")
    return path


def export(session_id: str, source: str, cfg: AppConfig, model_name: str,
           model_version: str, findings: list[Finding]) -> dict[str, Path]:
    """Write both JSON and HTML; return their paths."""
    report = build_report_dict(session_id, source, cfg, model_name,
                               model_version, findings)
    json_path = write_json(report, cfg.report.out_dir, session_id)
    html_path = write_html(report, cfg.report.out_dir, session_id,
                           evidence_base=cfg.report.evidence_dir)
    return {"json": json_path, "html": html_path}
