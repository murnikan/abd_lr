"""Тесты ROI, temporal confirmation и логики событий зоны (сценарии T-03, T-04, T-05)."""
import pytest

from src.analytics.temporal import TemporalConfirm
from src.analytics.zone_monitor import ZoneMonitor
from src.inference.types import Detection
from src.zones.geometry import bottom_center, point_in_polygon, to_pixels
from src.zones.zones import Zone, load_zones

W, H = 1000, 1000
ZONE = Zone(name="restricted_01", polygon=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]],
            classes=["person", "car"])


def person(x: int, y: int, track_id: int = 1, cls: str = "person") -> Detection:
    """Человек, у которого нижняя центральная точка рамки в (x, y)."""
    return Detection(class_id=0, class_name=cls, confidence=0.9,
                     x1=x - 20, y1=y - 100, x2=x + 20, y2=y, track_id=track_id)


def run(monitor: ZoneMonitor, positions: list[tuple[int, int]], start: float = 0.0, cls: str = "person"):
    """Прогон кадров (25 кадров/с); возвращает список событий."""
    events = []
    for i, (x, y) in enumerate(positions):
        events += monitor.update([person(x, y, cls=cls)], W, H, now=start + i * 0.04)
    return events


def make_monitor() -> ZoneMonitor:
    return ZoneMonitor([ZONE], n=3, m=5, cooldown_sec=10)


def test_point_in_polygon():
    polygon = [(0, 0), (100, 0), (100, 100), (0, 100)]
    assert point_in_polygon((50, 50), polygon) is True
    assert point_in_polygon((150, 50), polygon) is False


def test_bottom_center_and_to_pixels():
    assert bottom_center(person(500, 700)) == (500, 700)
    assert to_pixels([[0.5, 0.25]], 640, 480) == [(320, 120)]


def test_temporal_confirm_3_of_5():
    tc = TemporalConfirm(n=3, m=5)
    results = [tc.update(v) for v in [True, True, True, False, False]]
    assert results == [False, False, False, False, True]  # окно заполнено, 3 из 5


def test_t03_outside_zone_no_event():
    assert run(make_monitor(), [(100, 100)] * 30) == []


def test_t04_enter_zone_one_event():
    events = run(make_monitor(), [(100, 100)] * 5 + [(500, 500)] * 30)
    assert len(events) == 1  # стоит в зоне 30 кадров - событие одно, без повторов
    assert events[0].event_type == "person_in_restricted_zone"
    assert events[0].zone == "restricted_01"
    assert events[0].track_id == 1


def test_short_visit_is_not_confirmed():
    # в зоне всего 2 кадра (меньше N=3) - события нет
    assert run(make_monitor(), [(100, 100)] * 5 + [(500, 500)] * 2 + [(100, 100)] * 10) == []


def test_t05_exit_no_new_event():
    events = run(make_monitor(), [(500, 500)] * 20 + [(100, 100)] * 30)
    assert len(events) == 1  # выход из зоны нового события не создаёт


def test_reenter_respects_cooldown():
    monitor = make_monitor()
    path = [(500, 500)] * 10 + [(100, 100)] * 10 + [(500, 500)] * 10
    assert len(run(monitor, path, start=0)) == 1            # повторный вход через ~0.8 с - cooldown
    assert len(run(monitor, [(100, 100)] * 10 + [(500, 500)] * 10, start=20)) == 1  # через 20 с - новое


def test_vehicle_event_type_and_class_filter():
    assert run(make_monitor(), [(500, 500)] * 10, cls="car")[0].event_type == "vehicle_in_restricted_zone"
    assert run(make_monitor(), [(500, 500)] * 10, cls="truck") == []  # truck не указан в classes зоны


def test_load_zones_rejects_bad_coordinates(tmp_path):
    bad = tmp_path / "zones.yaml"
    bad.write_text("zones:\n  z:\n    classes: [person]\n    polygon: [[0, 0], [2, 0], [1, 1]]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_zones(bad)


def test_load_project_zones():
    zones = load_zones("configs/zones.yaml")   # зон может и не быть - только линии
    assert all(len(z.polygon) >= 3 for z in zones)