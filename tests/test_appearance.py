"""Тесты возврата номера трека по гистограмме (без модели: кадр и рамки задаются вручную)."""
import numpy as np

from src.inference.types import Detection
from src.tracking.appearance import AppearanceMemory, box_histogram, make_appearance, similarity
from src.tracking.hysteresis import TrackHysteresis

THRESHOLD = 0.4
RED, BLUE = (0, 0, 220), (220, 60, 0)   # BGR


def frame_with(*people: tuple[int, tuple[int, int, int]]) -> np.ndarray:
    """Серый кадр, на нём прямоугольники-люди: (левый край x, цвет одежды)."""
    frame = np.full((400, 800, 3), 120, dtype=np.uint8)
    for x, color in people:
        frame[100:300, x:x + 60] = color
    return frame


def person(x: int, track_id: int, conf: float = 0.8) -> Detection:
    return Detection(class_id=0, class_name="person", confidence=conf,
                     x1=x, y1=100, x2=x + 60, y2=300, track_id=track_id)


def new_hysteresis() -> TrackHysteresis:
    return TrackHysteresis(appearance=AppearanceMemory(min_similarity=0.6, max_distance=1.5,
                                                       max_lost_frames=10))


def test_histogram_similarity():
    frame = frame_with((100, RED), (400, BLUE))
    red, blue = box_histogram(frame, person(100, 1)), box_histogram(frame, person(400, 2))
    assert similarity(red, red) > 0.99
    assert similarity(red, blue) < 0.3
    assert box_histogram(frame, Detection(0, "person", 0.9, 10, 10, 11, 11)) is None


def test_lost_track_gets_old_number_back():
    """Человек в красном пропал на 3 кадра, трекер завёл новый трек 7 - номер остался 1."""
    h = new_hysteresis()
    frame = frame_with((100, RED))
    assert h.filter([person(100, 3)], THRESHOLD, frame)[0].track_id == 1
    for _ in range(3):
        h.filter([], THRESHOLD, frame_with())
    back = h.filter([person(110, 7)], THRESHOLD, frame_with((110, RED)))
    assert back[0].track_id == 1 and h.reused == 1


def test_different_clothes_get_new_number():
    h = new_hysteresis()
    h.filter([person(100, 3)], THRESHOLD, frame_with((100, RED)))
    h.filter([], THRESHOLD, frame_with())
    assert h.filter([person(100, 7)], THRESHOLD, frame_with((100, BLUE)))[0].track_id == 2


def test_far_away_or_long_lost_gets_new_number():
    h = new_hysteresis()
    h.filter([person(100, 3)], THRESHOLD, frame_with((100, RED)))
    h.filter([], THRESHOLD, frame_with())
    # та же одежда, но далеко от места, где трек пропал
    assert h.filter([person(600, 7)], THRESHOLD, frame_with((600, RED)))[0].track_id == 2

    h = new_hysteresis()
    h.filter([person(100, 3)], THRESHOLD, frame_with((100, RED)))
    for _ in range(12):                     # дольше max_lost_frames
        h.filter([], THRESHOLD, frame_with())
    assert h.filter([person(100, 7)], THRESHOLD, frame_with((100, RED)))[0].track_id == 2


def test_visible_track_number_is_not_taken():
    """Двое в красном рядом: номер того, кто виден на кадре, второму не отдаётся."""
    h = new_hysteresis()
    h.filter([person(100, 3)], THRESHOLD, frame_with((100, RED)))
    both = h.filter([person(100, 3), person(170, 7)], THRESHOLD, frame_with((100, RED), (170, RED)))
    assert [d.track_id for d in both] == [1, 2]


def test_old_tracker_id_does_not_duplicate_number():
    """Номер 1 вернулся треку 7; если трекер снова выдаст трек 3, у него будет не 1."""
    h = new_hysteresis()
    h.filter([person(100, 3)], THRESHOLD, frame_with((100, RED)))
    h.filter([], THRESHOLD, frame_with())
    h.filter([person(100, 7)], THRESHOLD, frame_with((100, RED)))
    both = h.filter([person(100, 7), person(400, 3)], THRESHOLD, frame_with((100, RED), (400, BLUE)))
    assert [d.track_id for d in both] == [1, 2]


def test_without_frame_works_as_before():
    h = new_hysteresis()
    assert h.filter([person(100, 3)], THRESHOLD)[0].track_id == 1
    h.filter([], THRESHOLD)
    assert h.filter([person(100, 7)], THRESHOLD)[0].track_id == 2


def test_make_appearance():
    assert make_appearance(None) is None
    assert make_appearance({"enabled": False}) is None
    m = make_appearance({"enabled": True, "min_similarity": 0.7, "max_distance": 2, "max_lost_frames": 40})
    assert m.min_similarity == 0.7 and m.max_lost_frames == 40
    # при обработке каждого 3-го кадра память в обработанных кадрах втрое короче
    cfg = {"enabled": True, "min_similarity": 0.6, "max_distance": 1.5, "max_lost_frames": 50}
    assert make_appearance(cfg, frame_step=3).max_lost_frames == 17
