from __future__ import annotations

import logging
from dataclasses import dataclass, field

from src.analytics.temporal import TemporalConfirm
from src.inference.types import Detection
from src.zones.geometry import bottom_center, point_in_polygon, to_pixels
from src.zones.zones import Zone

logger = logging.getLogger("vision.events")

VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}


@dataclass
class ZoneEvent:
    """Событие нахождения объекта в зоне. Полный формат (JSON, snapshot) - этап 8."""

    event_type: str          # person_in_restricted_zone / vehicle_in_restricted_zone
    zone: str
    track_id: int | None
    class_name: str
    confidence: float
    point: tuple[float, float]  # нижняя центральная точка, нормированная [0..1]
    timestamp: float


@dataclass
class _ObjectState:
    confirm: TemporalConfirm
    active: bool = False          # событие уже выдано, объект всё ещё в зоне
    last_seen_frame: int = 0
    last_event_time: float | None = field(default=None)


class ZoneMonitor:
    """Решает, когда детекция в зоне становится событием.

    Правило: объект нужного класса находится в зоне (по нижней центральной точке)
    в N из последних M кадров -> одно событие. Пока объект остаётся в зоне,
    повторных событий нет. После выхода и повторного входа событие возможно
    не раньше, чем через cooldown_sec после предыдущего.
    """

    def __init__(self, zones: list[Zone], n: int, m: int, cooldown_sec: float,
                 forget_after_frames: int = 50):
        self.zones = zones
        self.n, self.m = n, m
        self.cooldown_sec = cooldown_sec
        self.forget_after_frames = forget_after_frames
        self.frame_index = 0
        self.states: dict[tuple, _ObjectState] = {}
        self.occupied: dict[str, bool] = {z.name: False for z in zones}

    @staticmethod
    def event_type_for(class_name: str) -> str:
        return "vehicle_in_restricted_zone" if class_name in VEHICLE_CLASSES else "person_in_restricted_zone"

    def update(self, detections: list[Detection], frame_w: int, frame_h: int,
               now: float) -> list[ZoneEvent]:
        self.frame_index += 1
        events: list[ZoneEvent] = []
        self.occupied = {z.name: False for z in self.zones}

        for zone in self.zones:
            polygon_px = to_pixels(zone.polygon, frame_w, frame_h)
            for det in detections:
                if det.class_name not in zone.classes:
                    continue
                # Без tracking все объекты класса считаются одним объектом
                key = (zone.name, det.class_name, det.track_id if det.track_id is not None else -1)
                state = self.states.get(key)
                if state is None:
                    state = _ObjectState(confirm=TemporalConfirm(self.n, self.m))
                    self.states[key] = state
                state.last_seen_frame = self.frame_index

                point = bottom_center(det)
                inside = point_in_polygon(point, polygon_px)
                confirmed = state.confirm.update(inside)

                if confirmed:
                    self.occupied[zone.name] = True
                    cooldown_ok = (state.last_event_time is None
                                   or now - state.last_event_time >= self.cooldown_sec)
                    if not state.active and cooldown_ok:
                        event = ZoneEvent(
                            event_type=self.event_type_for(det.class_name),
                            zone=zone.name,
                            track_id=det.track_id,
                            class_name=det.class_name,
                            confidence=round(det.confidence, 3),
                            point=(round(point[0] / frame_w, 3), round(point[1] / frame_h, 3)),
                            timestamp=now,
                        )
                        events.append(event)
                        state.last_event_time = now
                        logger.info("%s zone=%s track_id=%s class=%s conf=%.2f point=%s",
                                    event.event_type, event.zone, event.track_id,
                                    event.class_name, event.confidence, event.point)
                    state.active = True
                elif not inside:
                    state.active = False  # объект вышел, следующий вход - новое событие

        self._forget_old_objects()
        return events

    def _forget_old_objects(self) -> None:
        """Удаляет состояние объектов, которых давно не видно (ушли из кадра)."""
        old = [k for k, s in self.states.items()
               if self.frame_index - s.last_seen_frame > self.forget_after_frames]
        for key in old:
            del self.states[key]
