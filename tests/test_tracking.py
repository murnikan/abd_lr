"""Тесты гистерезиса tracking (без модели: детекции задаются вручную)."""
from src.inference.detector import resolve_tracker
from src.inference.types import Detection
from src.tracking.hysteresis import TrackHysteresis

THRESHOLD = 0.4


def person(conf: float, track_id: int | None = 1) -> Detection:
    return Detection(class_id=0, class_name="person", confidence=conf,
                     x1=100, y1=100, x2=150, y2=300, track_id=track_id)


def test_weak_object_never_shown():
    """Тумба: уверенность всё время ниже порога - объект не появляется."""
    h = TrackHysteresis()
    for conf in (0.31, 0.38, 0.35, 0.37):
        assert h.filter([person(conf, track_id=12)], THRESHOLD) == []


def test_confirmed_track_kept_on_low_confidence():
    """Человек подтверждён на 0.8, потом частично закрыт столбом (0.15) - рамка остаётся."""
    h = TrackHysteresis()
    assert len(h.filter([person(0.8)], THRESHOLD)) == 1
    kept = h.filter([person(0.15)], THRESHOLD)
    assert len(kept) == 1 and kept[0].confidence == 0.15


def test_detection_without_track_uses_threshold():
    h = TrackHysteresis()
    assert h.filter([person(0.3, track_id=None)], THRESHOLD) == []
    assert len(h.filter([person(0.5, track_id=None)], THRESHOLD)) == 1


def test_forgotten_track_needs_new_confirmation():
    h = TrackHysteresis(forget_after_frames=3)
    h.filter([person(0.8)], THRESHOLD)
    for _ in range(4):                      # трек пропал дольше чем на 3 кадра
        h.filter([], THRESHOLD)
    assert h.filter([person(0.2)], THRESHOLD) == []


def test_threshold_change_applies():
    """Порог меняется через API: 0.5 - уже подтверждение при 0.4, 0.6 - нет."""
    h = TrackHysteresis()
    assert h.filter([person(0.5, track_id=1)], 0.6) == []
    assert len(h.filter([person(0.5, track_id=2)], 0.4)) == 1


def test_resolve_tracker():
    assert resolve_tracker("bytetrack.yaml") == "bytetrack.yaml"   # встроенный ultralytics
    assert resolve_tracker("configs/bytetrack.yaml").endswith("bytetrack.yaml")
    assert "configs" in resolve_tracker("configs/bytetrack.yaml")


def test_display_ids_are_sequential():
    """Номера трекера 57 и 93 (между ними - однокадровые кандидаты) показываются как 1 и 2."""
    h = TrackHysteresis()
    first = h.filter([person(0.8, track_id=57)], THRESHOLD)
    second = h.filter([person(0.8, track_id=57), person(0.7, track_id=93)], THRESHOLD)
    assert first[0].track_id == 1
    assert [d.track_id for d in second] == [1, 2]
