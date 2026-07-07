from scanner.types import Detection, Finding, iou


def test_iou_identical():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_disjoint():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_half_overlap():
    # two 10x10 boxes overlapping in a 10x5 strip -> inter 50, union 150
    assert iou((0, 0, 10, 10), (0, 5, 10, 15)) == 50 / 150


def test_detection_area():
    d = Detection("dent", 0.9, (0, 0, 4, 5), 0, 0.0)
    assert d.area() == 20


def test_finding_report_dict_contract():
    f = Finding(id="f-0001", cls="dent", severity="medium", confidence=0.812345,
                first_seen_ts=12.5, last_seen_ts=14.0, bbox=(412, 220, 470, 268))
    d = f.to_report_dict()
    assert d["id"] == "f-0001"
    assert d["class"] == "dent"          # contract uses "class", not "cls"
    assert d["bbox_xyxy"] == [412.0, 220.0, 470.0, 268.0]
    assert d["confidence"] == 0.8123
    assert d["review_status"] == "unreviewed"
