from scanner.store import FindingsStore
from scanner.types import Finding


def _store(tmp_path):
    return FindingsStore(tmp_path / "scans.db")


def test_session_and_findings_roundtrip(tmp_path):
    s = _store(tmp_path)
    s.create_session("sess-1", "vid.mp4", "mock", "0.3.0", 0.35, "2026-06-12T14-00-00")
    findings = [
        Finding(id="f-0001", cls="dent", severity="medium", confidence=0.8,
                first_seen_ts=1.0, last_seen_ts=2.0, bbox=(1, 2, 3, 4)),
        Finding(id="f-0002", cls="crack", severity="high", confidence=0.9,
                first_seen_ts=3.0, last_seen_ts=3.0, bbox=(5, 6, 7, 8)),
    ]
    s.save_findings("sess-1", findings, frame_count=42)

    got = s.get_findings("sess-1")
    assert [f.id for f in got] == ["f-0001", "f-0002"]
    assert got[0].bbox == (1, 2, 3, 4)

    meta = s.get_session("sess-1")
    assert meta["frame_count"] == 42
    assert meta["finding_count"] == 2


def test_review_status_update(tmp_path):
    s = _store(tmp_path)
    s.create_session("sess-1", "vid.mp4", "mock", "0.3.0", 0.35, "t")
    s.save_findings("sess-1", [Finding(id="f-0001", cls="dent")], 1)
    s.set_review_status("sess-1", "f-0001", "false_positive")
    assert s.get_findings("sess-1")[0].review_status == "false_positive"


def test_invalid_review_status_rejected(tmp_path):
    s = _store(tmp_path)
    s.create_session("sess-1", "vid.mp4", "mock", "0.3.0", 0.35, "t")
    s.save_findings("sess-1", [Finding(id="f-0001", cls="dent")], 1)
    try:
        s.set_review_status("sess-1", "f-0001", "bogus")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_guidance_roundtrip(tmp_path):
    s = _store(tmp_path)
    s.create_session("sess-1", "vid.mp4", "mock", "0.3.0", 0.35, "t")
    s.save_findings("sess-1", [Finding(id="f-0001", cls="dent")], 1)

    guidance = {
        "finding_id": "f-0001",
        "generator": "extractive",
        "repair_summary": "Flush patch repair.",
        "part_numbers": ["NAS1097AD4"],
        "torque_specs": ["20-25 in-lb"],
        "references": ["srm_metallic_skin.md — 51-10-00"],
    }
    s.save_guidance("sess-1", "f-0001", guidance, "2026-06-29T10-00-00")

    got = s.get_guidance("sess-1", "f-0001")
    assert got["repair_summary"] == "Flush patch repair."
    assert got["part_numbers"] == ["NAS1097AD4"]

    allg = s.get_all_guidance("sess-1")
    assert "f-0001" in allg
    assert s.get_guidance("sess-1", "missing") is None
