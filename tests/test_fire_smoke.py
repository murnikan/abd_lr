"""Тесты логики дыма и огня: temporal confirmation N из M и hard negatives."""
from src.analytics.fire_smoke import FireSmokeMonitor
from src.inference.types import Detection

W, H = 1280, 720


def det(cls: str, conf: float = 0.8, size: int = 200) -> Detection:
    return Detection(class_id=0, class_name=cls, confidence=conf, x1=100, y1=100,
                     x2=100 + size, y2=100 + size)


def make_monitor() -> FireSmokeMonitor:
    return FireSmokeMonitor(classes={"fire": "fire_detected", "smoke": "smoke_detected"},
                            n=15, m=25, cooldown_sec=10,
                            min_confidence={"fire": 0.5, "smoke": 0.4}, min_area=0.001)


def run(frames: list[list[Detection]]) -> list[tuple[str, float]]:
    monitor = make_monitor()
    events = []
    for i, dets in enumerate(frames):
        t = i / 25
        events += monitor.update(dets, W, H, now=t, video_time=t)
    return [(e.event_type, e.video_time) for e in events]


def test_t12_stable_fire_one_event():
    events = run([[det("fire")]] * 100)
    assert [e[0] for e in events] == ["fire_detected"]
    assert events[0][1] < 1.1   # подтверждение за ~1 с (25 кадров)


def test_t10_smoke_event():
    assert [e[0] for e in run([[det("smoke", 0.45)]] * 60)] == ["smoke_detected"]


def test_t13_short_flashes_no_event():
    # фары/блик: огонь мелькает 3 кадра из каждых 10 - устойчивого события нет
    frames = ([[det("fire")]] * 3 + [[]] * 7) * 10
    assert run(frames) == []


def test_low_confidence_and_tiny_boxes_ignored():
    assert run([[det("fire", conf=0.3)]] * 60) == []      # ниже порога 0.5
    assert run([[det("fire", size=10)]] * 60) == []       # 100 px² < 0.1 % кадра


def test_fire_class_name_case_insensitive():
    assert [e[0] for e in run([[det("Fire")]] * 60)] == ["fire_detected"]
