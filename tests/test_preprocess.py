import numpy as np

from scanner.preprocess import letterbox, normalize


def test_letterbox_output_is_square_and_padded():
    img = np.full((300, 600, 3), 50, dtype=np.uint8)  # 2:1 landscape
    canvas, meta = letterbox(img, imgsz=640)
    assert canvas.shape == (640, 640, 3)
    # scale fits the wide dimension; vertical padding added
    assert meta.scale == 640 / 600
    assert meta.pad_y > 0 and meta.pad_x == 0


def test_letterbox_box_maps_back_to_original_pixels():
    img = np.zeros((400, 800, 3), dtype=np.uint8)
    canvas, meta = letterbox(img, imgsz=640)
    # a full-frame box in model space should map back to ~full original frame
    orig = meta.to_original((meta.pad_x, meta.pad_y,
                             640 - meta.pad_x, 640 - meta.pad_y))
    x1, y1, x2, y2 = orig
    assert abs(x1) < 1 and abs(y1) < 1
    assert abs(x2 - 800) < 2 and abs(y2 - 400) < 2


def test_normalize_layout_and_range():
    img = np.full((640, 640, 3), 255, dtype=np.uint8)
    t = normalize(img)
    assert t.shape == (3, 640, 640)        # CHW
    assert t.dtype == np.float32
    assert 0.0 <= t.min() and t.max() <= 1.0
