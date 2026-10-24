from __future__ import annotations

from dataclasses import dataclass

from src.analytics.temporal import TemporalConfirm
from src.inference.types import Detection


@dataclass
class PresenceEvent:
    event_type: str            # person_detected
    track_id: int | None
    class_name: str
    confidence: float
    point: tuple[float, float]  # центр рамки, нормированный [0..1]


class PresenceMonitor:
    """person_detected: одно событие на каждого нового человека (track_id),
    когда он виден N из M кадров. Повторно на того же человека - нет."""

    def __init__(self, n: int, m: int, min_confidence: float = 0.5, forget_after_frames: int = 50):
        self.n, self.m = n, m
        self.min_confidence = min_confidence
        self.forget_after_frames = forget_after_frames
        self.frame_index = 0
        self.confirm: dict[int, TemporalConfirm] = {}
        self.reported: set[int] = set()
        self.last_seen: dict[int, int] = {}

    def update(self, detections: list[Detection], frame_w: int, frame_h: int) -> list[PresenceEvent]:
        self.frame_index += 1
        events = []
        seen = set()
        for det in detections:
            if det.class_name != "person" or det.track_id is None or det.confidence < self.min_confidence:
                continue
            seen.add(det.track_id)
            self.last_seen[det.track_id] = self.frame_index
            confirm = self.confirm.setdefault(det.track_id, TemporalConfirm(self.n, self.m))
            if confirm.update(True) and det.track_id not in self.reported:
                self.reported.add(det.track_id)
                cx, cy = (det.x1 + det.x2) / 2 / frame_w, (det.y1 + det.y2) / 2 / frame_h
                events.append(PresenceEvent("person_detected", det.track_id, "person",
                                            round(det.confidence, 3), (round(cx, 3), round(cy, 3))))
        # кадр без человека тоже учитывается в окне N из M
        for track_id, confirm in self.confirm.items():
            if track_id not in seen:
                confirm.update(False)
        old = [t for t, f in self.last_seen.items() if self.frame_index - f > self.forget_after_frames]
        for t in old:
            self.confirm.pop(t, None)
            self.last_seen.pop(t, None)
        return events
