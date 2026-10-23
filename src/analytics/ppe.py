from __future__ import annotations

import logging
from dataclasses import dataclass

from src.analytics.temporal import TemporalConfirm
from src.inference.types import Detection

logger = logging.getLogger("vision.events")

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def center(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def helmet_area(person: Box, helmet_region: float) -> Box:
    """Где у человека должна быть каска: верхняя часть рамки
    (плюс 10 % высоты над рамкой - каска может выступать за неё)."""
    x1, y1, x2, y2 = person
    h = y2 - y1
    return (x1, y1 - 0.10 * h, x2, y1 + helmet_region * h)


def vest_area(person: Box) -> Box:
    """Где должен быть жилет: туловище, от 15 до 80 % высоты рамки."""
    x1, y1, x2, y2 = person
    h = y2 - y1
    return (x1, y1 + 0.15 * h, x2, y1 + 0.80 * h)


def has_item(area: Box, items: list[Box]) -> bool:
    """True, если центр хотя бы одного предмета (каски/жилета) внутри области."""
    for item in items:
        cx, cy = center(item)
        if area[0] <= cx <= area[2] and area[1] <= cy <= area[3]:
            return True
    return False


def touches_edge(det: Detection, frame_w: int, frame_h: int, margin: int) -> bool:
    """True, если рамка ближе margin пикселей к любому краю кадра
    (человек виден не целиком)."""
    return (det.x1 <= margin or det.y1 <= margin
            or det.x2 >= frame_w - margin or det.y2 >= frame_h - margin)


@dataclass
class PPEEvent:
    event_type: str            # ppe_helmet_missing / ppe_vest_missing
    track_id: int | None
    class_name: str
    confidence: float          # уверенность детекции человека
    point: tuple[float, float]  # центр рамки человека, нормированный [0..1]
    timestamp: float


@dataclass
class PersonPPE:
    """Состояние проверки СИЗ одного человека (для отрисовки)."""
    checked: bool = False      # человек достаточно крупный, проверка выполняется
    helmet: bool = True        # каска найдена на текущем кадре
    vest: bool = True
    helmet_violation: bool = False  # отсутствие подтверждено N из M
    vest_violation: bool = False


class _TrackState:
    def __init__(self, n: int, m: int):
        self.helmet = TemporalConfirm(n, m)
        self.vest = TemporalConfirm(n, m)
        self.active = {"ppe_helmet_missing": False, "ppe_vest_missing": False}
        self.last_event: dict[str, float] = {}
        self.last_seen_frame = 0


class PPEMonitor:
    """Контроль СИЗ (п. 11.3): нарушение не по одному кадру, а когда каски
    (жилета) нет в N из M последних кадров, и только у достаточно крупных людей."""

    def __init__(self, n: int, m: int, cooldown_sec: float, min_person_height: int,
                 helmet_region: float, helmet_class: str = "helmet", vest_class: str = "vest",
                 min_person_confidence: float = 0.0, edge_margin: int = 0,
                 forget_after_frames: int = 50):
        self.n, self.m = n, m
        self.cooldown_sec = cooldown_sec
        self.min_person_height = min_person_height
        self.min_person_confidence = min_person_confidence
        self.edge_margin = edge_margin
        self.helmet_region = helmet_region
        self.helmet_class, self.vest_class = helmet_class, vest_class
        self.forget_after_frames = forget_after_frames
        self.frame_index = 0
        self.states: dict[int, _TrackState] = {}

    def update(self, persons: list[Detection], ppe_items: list[Detection], frame_w: int,
               frame_h: int, now: float) -> tuple[list[PPEEvent], dict[int, PersonPPE]]:
        """persons - люди с track_id (основной детектор), ppe_items - детекции PPE-модели.
        Возвращает новые события и статус каждого человека (ключ - индекс в persons)."""
        self.frame_index += 1
        helmets = [(d.x1, d.y1, d.x2, d.y2) for d in ppe_items if d.class_name == self.helmet_class]
        vests = [(d.x1, d.y1, d.x2, d.y2) for d in ppe_items if d.class_name == self.vest_class]
        events: list[PPEEvent] = []
        statuses: dict[int, PersonPPE] = {}

        for index, person in enumerate(persons):
            if person.class_name != "person":
                continue
            status = PersonPPE()
            statuses[index] = status
            if person.y2 - person.y1 < self.min_person_height:
                continue  # слишком мал для надёжной проверки
            if person.confidence < self.min_person_confidence:
                continue  # неуверенная детекция: возможно, это вообще не человек
            if self.edge_margin > 0 and touches_edge(person, frame_w, frame_h, self.edge_margin):
                continue  # человек обрезан краем кадра: пропорции рамки неверны
            status.checked = True

            box = (person.x1, person.y1, person.x2, person.y2)
            status.helmet = has_item(helmet_area(box, self.helmet_region), helmets)
            status.vest = has_item(vest_area(box), vests)

            key = person.track_id if person.track_id is not None else -1
            state = self.states.setdefault(key, _TrackState(self.n, self.m))
            state.last_seen_frame = self.frame_index
            status.helmet_violation = state.helmet.update(not status.helmet)
            status.vest_violation = state.vest.update(not status.vest)

            for event_type, violated in (("ppe_helmet_missing", status.helmet_violation),
                                         ("ppe_vest_missing", status.vest_violation)):
                if not violated:
                    state.active[event_type] = False
                    continue
                last = state.last_event.get(event_type)
                if not state.active[event_type] and (last is None or now - last >= self.cooldown_sec):
                    cx, cy = center(box)
                    event = PPEEvent(event_type, person.track_id, person.class_name,
                                     round(person.confidence, 3),
                                     (round(cx / frame_w, 3), round(cy / frame_h, 3)), now)
                    events.append(event)
                    state.last_event[event_type] = now
                    logger.info("%s track_id=%s conf=%.2f point=%s",
                                event_type, person.track_id, event.confidence, event.point)
                state.active[event_type] = True

        old = [k for k, s in self.states.items()
               if self.frame_index - s.last_seen_frame > self.forget_after_frames]
        for key in old:
            del self.states[key]
        return events, statuses
