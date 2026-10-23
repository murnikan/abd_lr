from __future__ import annotations

import logging
from dataclasses import dataclass

from src.analytics.temporal import TemporalConfirm
from src.inference.types import Detection

logger = logging.getLogger("vision.events")


@dataclass
class FireSmokeEvent:
    event_type: str             # fire_detected / smoke_detected
    track_id: None
    class_name: str
    confidence: float           # максимальная уверенность на кадре подтверждения
    bbox: tuple[float, float, float, float]  # самая крупная рамка, нормированная [0..1]
    timestamp: float
    video_time: float | None    # секунда видеофайла (для замера задержки)


class FireSmokeMonitor:
    """Дым и огонь (п. 12.3): событие формируется, только если класс найден
    минимум в N из последних M кадров. Одиночные вспышки (фары, блики,
    пар на 1-2 кадра) событие не создают. Пока признак держится - одно
    событие; новое возможно после пропадания признака и не раньше cooldown."""

    def __init__(self, classes: dict[str, str], n: int, m: int, cooldown_sec: float,
                 min_confidence: dict[str, float], min_area: float = 0.0):
        # classes: {"fire": "fire_detected", "smoke": "smoke_detected"}
        self.classes = classes
        self.min_confidence = min_confidence
        self.min_area = min_area   # минимальная доля площади кадра у рамки
        self.cooldown_sec = cooldown_sec
        self.confirm = {c: TemporalConfirm(n, m) for c in classes}
        self.active = {c: False for c in classes}
        self.last_event: dict[str, float] = {}
        self.confirmed = {c: False for c in classes}   # для отрисовки

    def update(self, detections: list[Detection], frame_w: int, frame_h: int, now: float,
               video_time: float | None = None) -> list[FireSmokeEvent]:
        events: list[FireSmokeEvent] = []
        frame_area = frame_w * frame_h
        for class_name, event_type in self.classes.items():
            found = [d for d in detections
                     if d.class_name.lower() == class_name
                     and d.confidence >= self.min_confidence.get(class_name, 0.0)
                     and (d.x2 - d.x1) * (d.y2 - d.y1) >= self.min_area * frame_area]
            confirmed = self.confirm[class_name].update(bool(found))
            self.confirmed[class_name] = confirmed
            if not confirmed:
                self.active[class_name] = False
                continue
            last = self.last_event.get(class_name)
            if found and not self.active[class_name] and (last is None or now - last >= self.cooldown_sec):
                biggest = max(found, key=lambda d: (d.x2 - d.x1) * (d.y2 - d.y1))
                event = FireSmokeEvent(
                    event_type=event_type, track_id=None, class_name=class_name,
                    confidence=round(max(d.confidence for d in found), 3),
                    bbox=(round(biggest.x1 / frame_w, 3), round(biggest.y1 / frame_h, 3),
                          round(biggest.x2 / frame_w, 3), round(biggest.y2 / frame_h, 3)),
                    timestamp=now, video_time=None if video_time is None else round(video_time, 2),
                )
                events.append(event)
                self.last_event[class_name] = now
                logger.info("%s conf=%.2f bbox=%s video_time=%s",
                            event_type, event.confidence, event.bbox, event.video_time)
            self.active[class_name] = True
        return events
