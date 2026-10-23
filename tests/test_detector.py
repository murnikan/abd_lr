"""Тесты детектора. Тест с настоящей моделью пропускается, если весов нет."""
import numpy as np
import pytest

from src.config import load_config
from src.inference.detector import Detector, DetectorError, resolve_model_path
from src.inference.drawing import draw_detections
from src.inference.types import Detection


def make_detection() -> Detection:
    return Detection(class_id=0, class_name="person", confidence=0.87,
                     x1=10, y1=20, x2=50, y2=120)


def test_detection_to_dict():
    data = make_detection().to_dict()
    assert data["class_name"] == "person"
    assert data["x2"] == 50


def test_draw_detections_changes_frame():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    draw_detections(frame, [make_detection()])
    assert frame.any()  # на чёрном кадре появилась рамка


def test_missing_weights_raises():
    with pytest.raises(DetectorError):
        Detector("models/no_such_model.pt")


def test_broken_weights_raises(tmp_path):
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"this is not a model")
    with pytest.raises(DetectorError):
        Detector(broken)


def test_real_model_returns_list():
    model_path = resolve_model_path(load_config()["inference"]["model"])
    if not model_path.is_file():
        pytest.skip("веса не скачаны")
    detector = Detector(model_path, device="cpu")
    result = detector.predict(np.zeros((480, 640, 3), dtype=np.uint8))
    assert isinstance(result, list)
    assert all(isinstance(d, Detection) for d in result)


def test_unknown_class_id_raises():
    model_path = resolve_model_path(load_config()["inference"]["model"])
    if not model_path.is_file():
        pytest.skip("веса не скачаны")
    with pytest.raises(DetectorError):
        Detector(model_path, device="cpu", classes=[0, 999])
