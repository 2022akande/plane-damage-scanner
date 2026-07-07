"""Streamlit review UI (TDD §4.1.6, decision D3).

Lists scan sessions from the SQLite store, shows a filterable finding gallery,
and lets a reviewer toggle each finding's status (unreviewed / reviewed /
false positive) — written back to SQLite (doubles as label-correction data).

Run via ``python -m scanner ui`` (which shells out to ``streamlit run``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import streamlit as st

from scanner.config import AppConfig
from scanner.store import FindingsStore

_SEV_COLOR = {"high": "#c0392b", "medium": "#e67e22", "low": "#7f8c8d"}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/demo.yaml")
    args, _ = p.parse_known_args()
    return args


def main() -> None:
    args = _parse_args()
    cfg = AppConfig.load(args.config)
    store = FindingsStore(cfg.store.db_path)

    st.set_page_config(page_title="Damage Scanner — Review", layout="wide")
    st.markdown(
        f"<div style='background:#b9241c;color:#fff;text-align:center;"
        f"font-weight:700;padding:6px;border-radius:6px'>"
        f"{cfg.report.disclaimer}</div>",
        unsafe_allow_html=True,
    )
    st.title("Aircraft External Damage — Review")

    sessions = store.list_sessions()
    if not sessions:
        st.info("No scan sessions yet. Run `python -m scanner scan --source <...>`.")
        return

    labels = {f"{s['session_id']}  ({s['finding_count']} findings)": s["session_id"]
              for s in sessions}
    chosen = st.sidebar.selectbox("Scan session", list(labels))
    session_id = labels[chosen]
    meta = store.get_session(session_id) or {}

    st.sidebar.markdown("### Filters")
    findings = store.get_findings(session_id)
    guidance = store.get_all_guidance(session_id)
    classes = sorted({f.cls for f in findings})
    sel_classes = st.sidebar.multiselect("Class", classes, default=classes)
    sel_sev = st.sidebar.multiselect("Severity", ["high", "medium", "low"],
                                     default=["high", "medium", "low"])
    min_conf = st.sidebar.slider("Min confidence", 0.0, 1.0,
                                 float(meta.get("conf_threshold") or 0.0), 0.01)
    hide_fp = st.sidebar.checkbox("Hide false positives", value=False)

    st.caption(
        f"Source `{meta.get('source')}` · model "
        f"`{meta.get('model_name')} v{meta.get('model_version')}` · "
        f"{meta.get('frame_count')} frames"
    )

    shown = [f for f in findings
             if f.cls in sel_classes and f.severity in sel_sev
             and f.confidence >= min_conf
             and not (hide_fp and f.review_status == "false_positive")]

    st.write(f"**{len(shown)}** of {len(findings)} findings shown")

    cols = st.columns(3)
    report_root = Path(cfg.report.out_dir)
    for i, f in enumerate(shown):
        with cols[i % 3]:
            color = _SEV_COLOR.get(f.severity, "#7f8c8d")
            st.markdown(
                f"**{f.id}** &nbsp; "
                f"<span style='background:{color};color:#fff;padding:1px 8px;"
                f"border-radius:999px;font-size:.8rem'>{f.severity}</span>",
                unsafe_allow_html=True,
            )
            if f.evidence_crop:
                crop = report_root / f.evidence_crop
                if crop.is_file():
                    st.image(str(crop), use_container_width=True)
            st.write(f"{f.cls} · conf {f.confidence:.2f} · "
                     f"{f.first_seen_ts:.1f}–{f.last_seen_ts:.1f}s")
            status = st.radio(
                "Review", ["unreviewed", "reviewed", "false_positive"],
                index=["unreviewed", "reviewed", "false_positive"].index(
                    f.review_status),
                key=f"{session_id}:{f.id}", horizontal=True,
                label_visibility="collapsed",
            )
            if status != f.review_status:
                store.set_review_status(session_id, f.id, status)
                st.toast(f"{f.id} → {status}")
            _render_guidance(guidance.get(f.id))


def _render_guidance(g: dict | None) -> None:
    """Collapsible '📖 Maintenance Guidance' panel for one finding (F6)."""
    if not g:
        return
    with st.expander("📖 Maintenance Guidance"):
        zone = g.get("zone")
        gen = g.get("generator", "extractive")
        st.caption(f"zone: {zone or 'n/a'} · generator: `{gen}`")
        if g.get("repair_summary"):
            st.markdown(g["repair_summary"])
        if g.get("part_numbers"):
            st.markdown("**Parts / materials:** "
                        + ", ".join(f"`{p}`" for p in g["part_numbers"]))
        if g.get("torque_specs"):
            st.markdown("**Torque specs:** "
                        + ", ".join(f"`{t}`" for t in g["torque_specs"]))
        refs = g.get("references") or []
        if refs:
            st.markdown("**Sources:**")
            for r in refs:
                st.markdown(f"- {r}")
        st.caption(g.get("disclaimer", "DEMO — NOT FOR MAINTENANCE DECISIONS"))


if __name__ == "__main__":
    main()
