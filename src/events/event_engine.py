from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np

from src.events.storage import EventStorage

logger = logging.getLogger("vision.events")

# Допустимые типы событий (п. 13.3 методички)
EVENT_TYPES = {
    "person_detected", "person_in_restricted_zone", "vehicle_in_restricted_zone",
    "ppe_helmet_missing", "ppe_vest_missing", "smoke_detected", "fire_detected",
    "spill_detected", "camera_stream_lost", "camera_stream_restored",
    "line_crossed",
}


@dataclass
class Event:
    """Единый формат события - то, что сохраняется в event.json и отдаётся по API."""

    event_id: str
    event_type: str
    timestamp: str             # ISO 8601, UTC
    camera_id: str
    confidence: float
    track_id: int | None
    coordinates: dict          # точка {"x","y"} или рамка {"x1","y1","x2","y2"}, нормированные
    snapshot: str | None       # путь к snapshot.jpg относительно корня проекта
    status: str = "new"
    details: dict = field(default_factory=dict)   # зона, класс объекта, секунда видео и т.п.

    def to_dict(self) -> dict:
        return asdict(self)


class EventEngine:
    """Принимает результаты аналитики (зоны, СИЗ, дым/огонь, камера), не зная,
    какая модель их получила, и превращает их в события Event: присваивает
    event_id и время, сохраняет event.json и snapshot (evidence)."""

    def __init__(self, camera_id: str, storage: EventStorage):
        self.camera_id = camera_id
        self.storage = storage
        self.count = 0

    def emit(self, event_type: str, confidence: float, track_id: int | None,
             coordinates: dict, frame: np.ndarray | None = None,
             details: dict | None = None) -> Event:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"Неизвестный тип события: {event_type}")
        event = Event(
            event_id=str(uuid4()),
            event_type=event_type,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            camera_id=self.camera_id,
            confidence=round(float(confidence), 3),
            track_id=track_id,
            coordinates=coordinates,
            snapshot=None,
            details=details or {},
        )
        # Событие сохраняется локально всегда - не зависит от API и внешних систем
        self.storage.save(event, frame)
        self.count += 1
        logger.info("EVENT %s id=%s track_id=%s conf=%.2f snapshot=%s",
                    event.event_type, event.event_id, event.track_id,
                    event.confidence, event.snapshot)
        return event

    def from_analytics(self, item, frame: np.ndarray | None) -> Event:
        """Перевод событий модулей аналитики (ZoneEvent, PPEEvent, FireSmokeEvent)
        в единый формат."""
        details = {"class_name": item.class_name}
        if getattr(item, "zone", None):
            details["zone"] = item.zone
        if getattr(item, "line", None):            # line_crossed: линия и направление
            details["line"] = item.line
            details["direction"] = item.direction
        if getattr(item, "video_time", None) is not None:
            details["video_time"] = item.video_time
        if hasattr(item, "bbox"):
            x1, y1, x2, y2 = item.bbox
            coordinates = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
        else:
            coordinates = {"x": item.point[0], "y": item.point[1]}
        return self.emit(item.event_type, item.confidence, item.track_id,
                         coordinates, frame, details)

    def camera_event(self, event_type: str) -> Event:
        """Потеря/восстановление потока: без снимка (кадра нет) и без confidence."""
        return self.emit(event_type, confidence=1.0, track_id=None, coordinates={}, frame=None)
