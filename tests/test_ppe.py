"""Тесты контроля СИЗ: сценарии T-06...T-09 и правило минимального размера."""
from scripts.evaluate_ppe import scores
from src.analytics.ppe import PPEMonitor, has_item, helmet_area, vest_area
from src.inference.types import Detection

W, H = 1920, 1080
PERSON_BOX = (500, 200, 600, 600)  # высота 400 px - достаточно крупный


def person(track_id: int = 1, box=PERSON_BOX) -> Detection:
    return Detection(class_id=0, class_name="person", confidence=0.9,
                     x1=box[0], y1=box[1], x2=box[2], y2=box[3], track_id=track_id)


HELMET = Detection(class_id=1, class_name="helmet", confidence=0.8, x1=530, y1=190, x2=570, y2=240)
VEST = Detection(class_id=2, class_name="vest", confidence=0.8, x1=510, y1=300, x2=590, y2=450)


def make_monitor() -> PPEMonitor:
    return PPEMonitor(n=6, m=10, cooldown_sec=10, min_person_height=120, helmet_region=0.35)


def run(monitor: PPEMonitor, items_per_frame: list[list[Detection]], people=None):
    events = []
    for i, items in enumerate(items_per_frame):
        new, _ = monitor.update(people or [person()], items, W, H, now=i * 0.04)
        events += new
    return [e.event_type for e in events]


def test_areas_and_has_item():
    assert has_item(helmet_area(PERSON_BOX, 0.35), [(530, 190, 570, 240)])      # каска на голове
    assert not has_item(helmet_area(PERSON_BOX, 0.35), [(530, 500, 570, 550)])  # каска в руке внизу
    assert has_item(vest_area(PERSON_BOX), [(510, 300, 590, 450)])


def test_t06_t08_ppe_present_no_events():
    assert run(make_monitor(), [[HELMET, VEST]] * 30) == []


def test_t07_helmet_missing_one_event():
    assert run(make_monitor(), [[VEST]] * 30) == ["ppe_helmet_missing"]


def test_t09_vest_missing_one_event():
    assert run(make_monitor(), [[HELMET]] * 30) == ["ppe_vest_missing"]


def test_single_missed_frames_do_not_trigger():
    # модель иногда «теряет» каску на 1-2 кадра - это не нарушение (нужно 6 из 10)
    frames = [[HELMET, VEST], [VEST], [HELMET, VEST], [HELMET, VEST], [VEST]] * 6
    assert run(make_monitor(), frames) == []


def test_small_person_is_not_checked():
    small = person(box=(500, 500, 530, 580))  # высота 80 px < 120
    assert run(make_monitor(), [[]] * 30, people=[small]) == []


def test_ppe_scores():
    accuracy, precision, recall, f1 = scores({"tp": 8, "fp": 2, "fn": 2, "tn": 88})
    assert accuracy == 0.96 and precision == 0.8 and recall == 0.8


def test_balanced_accuracy_exposes_trivial_rule():
    from scripts.evaluate_ppe import balanced_scores
    # правило «всегда нарушение»: 95 нарушений найдены, 5 людей с каской - ложная тревога
    always_violation = {"tp": 95, "fp": 5, "fn": 0, "tn": 0}
    assert scores(always_violation)[0] == 0.95          # обычный Accuracy высокий
    assert balanced_scores(always_violation)[1] == 0.5  # balanced - как у монетки


def test_low_confidence_person_is_not_checked():
    # например, белая тумба, принятая за человека с confidence 0.35
    monitor = PPEMonitor(n=6, m=10, cooldown_sec=10, min_person_height=120,
                         helmet_region=0.35, min_person_confidence=0.5)
    doubtful = Detection(class_id=0, class_name="person", confidence=0.35,
                         x1=500, y1=200, x2=600, y2=600, track_id=3)
    assert run(monitor, [[]] * 30, people=[doubtful]) == []


def test_person_cut_by_frame_edge_is_not_checked():
    monitor = PPEMonitor(n=6, m=10, cooldown_sec=10, min_person_height=120,
                         helmet_region=0.35, edge_margin=5)
    cut = person(box=(1700, 500, 1920, 1080))  # уходит за правый и нижний край
    assert run(monitor, [[]] * 30, people=[cut]) == []
    # тот же человек целиком в кадре - проверяется, нарушение находится
    assert run(make_monitor(), [[]] * 30) == ["ppe_helmet_missing", "ppe_vest_missing"]
