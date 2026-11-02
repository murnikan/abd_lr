"""Тесты линии подсчёта: пересечение в обе стороны, дрожание, обход края, загрузка."""
import pytest

from src.analytics.line_monitor import LineMonitor
from src.events.event_engine import EVENT_TYPES
from src.inference.types import Detection
from src.zones.geometry import segments_intersect, side_of_line
from src.zones.zones import Line, load_lines

W, H = 1000, 1000
# горизонтальная линия посередине кадра, нарисована слева направо: in - снизу вверх
LINE = Line(name="gate", points=[[0.2, 0.5], [0.8, 0.5]], classes=["person"])


def person_at(x: int, y_bottom: int, track_id: int | None = 1) -> Detection:
    """Человек, у которого нижняя центральная точка в (x, y_bottom)."""
    return Detection(class_id=0, class_name="person", confidence=0.9,
                     x1=x - 20, y1=y_bottom - 100, x2=x + 20, y2=y_bottom, track_id=track_id)


def walk(monitor: LineMonitor, path: list[tuple[int, int]], track_id: int | None = 1) -> list:
    events = []
    for t, (x, y) in enumerate(path):
        events += monitor.update([person_at(x, y, track_id)], W, H, now=float(t))
    return events


def test_side_and_intersection():
    a, b = (200, 500), (800, 500)
    assert side_of_line((500, 700), a, b) == 1      # ниже линии - справа от a->b
    assert side_of_line((500, 300), a, b) == -1
    assert side_of_line((500, 500), a, b) == 0
    assert segments_intersect((500, 700), (500, 300), a, b)
    assert not segments_intersect((900, 700), (900, 300), a, b)   # мимо конца отрезка


def test_cross_up_is_in_and_back_is_out():
    m = LineMonitor([LINE], confirm_frames=3)
    up = walk(m, [(500, 700), (500, 600), (500, 400), (500, 350), (500, 300)])
    assert [e.direction for e in up] == ["in"]
    down = walk(m, [(500, 400), (500, 600), (500, 650), (500, 700)])
    assert [e.direction for e in down] == ["out"]
    assert m.counts["gate"] == {"in": 1, "out": 1}
    assert up[0].event_type in EVENT_TYPES


def test_line_flashes_after_crossing():
    """Пересечение на 4-м кадре (t=4): линия подсвечена 0.5 с, потом нет."""
    m = LineMonitor([LINE], confirm_frames=3)
    assert m.flashing(now=0.0, seconds=0.5) == set()
    walk(m, [(500, 700), (500, 600), (500, 400), (500, 350), (500, 300)])
    assert m.flashing(now=4.3, seconds=0.5) == {"gate"}
    assert m.flashing(now=5.0, seconds=0.5) == set()


def test_jitter_on_line_is_not_counted():
    """Рамка дрожит у линии: по одному кадру на другой стороне - пересечения нет."""
    m = LineMonitor([LINE], confirm_frames=3)
    events = walk(m, [(500, 520), (500, 490), (500, 515), (500, 495), (500, 510), (500, 490), (500, 520)])
    assert events == []


def test_passing_beside_the_line_is_not_counted():
    """Объект прошёл снизу вверх правее конца линии - не через неё."""
    m = LineMonitor([LINE], confirm_frames=3)
    assert walk(m, [(900, 700), (900, 600), (900, 400), (900, 350), (900, 300)]) == []


def test_needs_track_id_and_class():
    m = LineMonitor([LINE], confirm_frames=3)
    assert walk(m, [(500, 700), (500, 400), (500, 350), (500, 300)], track_id=None) == []
    car = Detection(class_id=2, class_name="car", confidence=0.9, x1=480, y1=200, x2=520, y2=300, track_id=5)
    assert m.update([car], W, H, now=0.0) == []


def test_load_lines(tmp_path):
    good = tmp_path / "zones.yaml"
    good.write_text("lines:\n  gate:\n    classes: [person]\n    points: [[0.1, 0.5], [0.9, 0.5]]\n",
                    encoding="utf-8")
    lines = load_lines(good)
    assert lines[0].name == "gate" and len(lines[0].points) == 2

    bad = tmp_path / "bad.yaml"
    bad.write_text("lines:\n  gate:\n    classes: [person]\n    points: [[0.1, 0.5], [1.5, 0.5]]\n",
                   encoding="utf-8")
    with pytest.raises(ValueError):
        load_lines(bad)

    no_lines = tmp_path / "zones_only.yaml"
    no_lines.write_text("zones: {}\n", encoding="utf-8")
    assert load_lines(no_lines) == []
