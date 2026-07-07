from scanner.config import PostprocessConfig, SeverityConfig
from scanner.postprocess import Deduper, nms, severity_for
from scanner.types import Detection


def _det(cls, conf, bbox, fi=0, ts=0.0):
    return Detection(cls, conf, bbox, fi, ts)


def test_nms_suppresses_overlapping_same_class():
    dets = [
        _det("dent", 0.9, (0, 0, 10, 10)),
        _det("dent", 0.8, (1, 1, 11, 11)),   # high IoU with the first
    ]
    kept = nms(dets, iou_threshold=0.45)
    assert len(kept) == 1
    assert kept[0].confidence == 0.9


def test_nms_keeps_different_classes():
    dets = [
        _det("dent", 0.9, (0, 0, 10, 10)),
        _det("crack", 0.8, (0, 0, 10, 10)),  # same box, different class
    ]
    assert len(nms(dets, 0.45)) == 2


def test_severity_buckets():
    cfg = SeverityConfig(class_weights={"crack": 1.0, "scratch": 0.3},
                         thresholds={"medium": 0.15, "high": 0.35})
    frame_area = 1000.0 * 1000.0
    # big high-weight defect, high conf -> high
    big = severity_for("crack", (0, 0, 800, 800), 0.95, frame_area, cfg)
    assert big == "high"
    # tiny low-weight defect, low conf -> low
    tiny = severity_for("scratch", (0, 0, 20, 20), 0.3, frame_area, cfg)
    assert tiny == "low"


def test_dedup_merges_across_frames():
    cfg = PostprocessConfig(dedup_iou=0.5, dedup_max_gap_frames=5)
    d = Deduper(cfg)
    # same defect drifting slightly across 3 consecutive frames
    d.add(0, [_det("dent", 0.6, (100, 100, 140, 140), 0, 0.0)])
    d.add(1, [_det("dent", 0.85, (102, 101, 142, 141), 1, 0.5)])
    d.add(2, [_det("dent", 0.7, (104, 102, 144, 142), 2, 1.0)])
    findings = d.finalize(frame_area=640 * 480)
    assert len(findings) == 1
    f = findings[0]
    assert f.detection_count == 3
    assert f.confidence == 0.85               # best-confidence kept
    assert f.first_seen_ts == 0.0 and f.last_seen_ts == 1.0


def test_dedup_separates_distant_boxes():
    cfg = PostprocessConfig(dedup_iou=0.5, dedup_max_gap_frames=5)
    d = Deduper(cfg)
    d.add(0, [_det("dent", 0.6, (0, 0, 40, 40), 0, 0.0)])
    d.add(1, [_det("dent", 0.6, (500, 400, 540, 440), 1, 0.5)])
    findings = d.finalize(frame_area=640 * 480)
    assert len(findings) == 2


def test_dedup_gap_closes_track():
    cfg = PostprocessConfig(dedup_iou=0.5, dedup_max_gap_frames=2)
    d = Deduper(cfg)
    d.add(0, [_det("dent", 0.6, (100, 100, 140, 140), 0, 0.0)])
    # reappears after a gap longer than allowed -> two separate findings
    d.add(10, [_det("dent", 0.6, (100, 100, 140, 140), 10, 5.0)])
    findings = d.finalize(frame_area=640 * 480)
    assert len(findings) == 2
