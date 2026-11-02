from __future__ import annotations

import logging
from dataclasses import dataclass

from src.inference.types import Detection
from src.zones.geometry import bottom_center, segments_intersect, side_of_line, to_pixels
from src.zones.zones import Line

logger = logging.getLogger("vision.events")


@dataclass
class LineEvent:
    """Пересечение линии подсчёта объектом с track_id."""

    event_type: str             # line_crossed
    line: str
    direction: str              # in / out
    track_id: int
    class_name: str
    confidence: float
    point: tuple[float, float]  # нижняя центральная точка, нормированная [0..1]
    timestamp: float


@dataclass
class _LineState:
    side: int                   # подтверждённая сторона: +1 справа от линии, -1 слева
    last_point: tuple[int, int]  # последняя точка на подтверждённой стороне
    count: int = 0              # сколько кадров подряд объект на другой стороне
    last_seen_frame: int = 0


class LineMonitor:
    """Подсчёт пересечений линии в обе стороны.

    Сторона объекта - по нижней центральной точке рамки (как у зон).
    Пересечение засчитывается, когда объект простоял на новой стороне
    confirm_frames кадров подряд (дрожание рамки на самой линии не считается)
    и путь от последней точки на старой стороне прошёл через отрезок линии,
    а не мимо его конца. Направление: справа -> налево от направления
    "первая точка -> вторая" = in, обратно = out. Линия нарисована слева
    направо - in это движение снизу вверх по кадру.
    Нужен tracking: без track_id нельзя понять, что это тот же объект.
    """

    def __init__(self, lines: list[Line], confirm_frames: int = 3, forget_after_frames: int = 50):
        self.lines = lines
        self.confirm_frames = confirm_frames
        self.forget_after_frames = forget_after_frames
        self.frame_index = 0
        self.states: dict[tuple[str, int], _LineState] = {}
        self.counts = {line.name: {"in": 0, "out": 0} for line in lines}
        self.last_crossed: dict[str, float] = {}   # имя линии -> время последнего пересечения (для подсветки)

    def flashing(self, now: float, seconds: float) -> set[str]:
        """Линии, которые пересекли не раньше чем seconds назад."""
        return {name for name, t in self.last_crossed.items() if now - t <= seconds}

    def update(self, detections: list[Detection], frame_w: int, frame_h: int,
               now: float) -> list[LineEvent]:
        self.frame_index += 1
        events: list[LineEvent] = []
        for line in self.lines:
            a, b = to_pixels(line.points, frame_w, frame_h)
            for det in detections:
                if det.track_id is None or det.class_name not in line.classes:
                    continue
                point = bottom_center(det)
                side = side_of_line(point, a, b)
                key = (line.name, det.track_id)
                state = self.states.get(key)
                if state is not None:
                    state.last_seen_frame = self.frame_index
                if side == 0:
                    continue            # точка ровно на линии - кадр не решает ничего
                if state is None:
                    self.states[key] = _LineState(side=side, last_point=point,
                                                  last_seen_frame=self.frame_index)
                    continue
                if side == state.side:
                    state.last_point = point
                    state.count = 0
                    continue

                state.count += 1
                if state.count < self.confirm_frames:
                    continue
                # объект устойчиво на другой стороне: прошёл ли он через сам отрезок
                if segments_intersect(state.last_point, point, a, b):
                    direction = "in" if state.side > 0 else "out"
                    self.counts[line.name][direction] += 1
                    event = LineEvent(
                        event_type="line_crossed", line=line.name, direction=direction,
                        track_id=det.track_id, class_name=det.class_name,
                        confidence=round(det.confidence, 3),
                        point=(round(point[0] / frame_w, 3), round(point[1] / frame_h, 3)),
                        timestamp=now,
                    )
                    events.append(event)
                    self.last_crossed[line.name] = now
                    logger.info("line_crossed line=%s direction=%s track_id=%s class=%s",
                                line.name, direction, det.track_id, det.class_name)
                state.side = side
                state.last_point = point
                state.count = 0

        old = [k for k, s in self.states.items()
               if self.frame_index - s.last_seen_frame > self.forget_after_frames]
        for key in old:
            del self.states[key]
        return events
