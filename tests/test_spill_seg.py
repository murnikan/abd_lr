"""Разлив моделью сегментации: маски, фильтр «только пол», отрисовка."""
from __future__ import annotations

import numpy as np
import pytest

from src.inference.drawing import draw_fire_smoke
from src.inference.types import Detection
from src.pipeline import spill_on_floor


def det(name: str, y1: int, y2: int, mask=None) -> Detection:
    return Detection(class_id=0, class_name=name, confidence=0.9, x1=10, y1=y1, x2=50, y2=y2, mask=mask)


def test_spill_on_floor_drops_only_high_spill():
    items = [det("oil", 0, 20), det("oil", 80, 100), det("fire", 0, 20)]
    kept = spill_on_floor(items, frame_h=100, floor_from=0.4, spill_cls="oil")
    assert [(d.class_name, d.y1) for d in kept] == [("oil", 80), ("fire", 0)]


def test_draw_mask_fills_contour():
    frame = np.zeros((100, 100, 3), np.uint8)
    mask = [[20, 20], [80, 20], [80, 80], [20, 80]]
    draw_fire_smoke(frame, [det("oil", 20, 80, mask)], "fire", "smoke", "oil")
    assert frame[50, 50].any()          # внутри контура закрашено
    assert not frame[5, 5].any()        # снаружи - нет


def test_seg_detector_returns_masks():
    from src.config import PROJECT_ROOT, load_config
    from src.pipeline import build
    config = load_config()
    if not (PROJECT_ROOT / config["spill"]["model"]).is_file():
        pytest.skip("нет models/spill_seg.pt")
    config["spill"].update(enabled=True, method="seg")
    c = build(config)
    assert c.spill_detector is not None and c.spill_monitor is not None
    if c.merged:   # класс spill объединённой модели не должен попадать в общий поток объектов
        names = c.detector.names
        assert c.detector.classes and all(str(names[i]).lower() != "spill" for i in c.detector.classes)
    frame = np.full((480, 640, 3), 128, np.uint8)
    for d in c.spill_detector.predict(frame):
        assert d.mask is None or len(d.mask) >= 3
