from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.inference.types import Detection
from src.tracking.appearance import AppearanceMemory


class TrackHysteresis:
    """Гистерезис порога confidence для tracking и понятная нумерация треков.

    Новый объект показывается, только когда его уверенность хотя бы раз
    достигла основного порога (confirm_confidence, inference.confidence_threshold).
    После этого трек считается подтверждённым и держится, даже если уверенность
    упала ниже порога (человек частично закрыт столбом, машина под неудобным
    углом). Неподвижный ложный объект с уверенностью ниже порога (тумба 0.31-0.38)
    подтверждения не получает и не показывается никогда.

    Нумерация: трекер ultralytics выдаёт номер каждому кандидату в трек уже в
    первом кадре, даже если кандидат исчезает кадром позже и нигде не показывается,
    поэтому его номера быстро растут (#415). Подтверждённым трекам выдаются свои
    номера 1, 2, 3... по порядку - номер на экране равен числу показанных треков.

    С appearance (src/tracking/appearance.py) новый трек может получить номер
    недавно пропавшего похожего трека вместо нового номера.
    """

    def __init__(self, forget_after_frames: int = 300, appearance: AppearanceMemory | None = None):
        self.forget_after_frames = forget_after_frames
        self.appearance = appearance
        self.frame_index = 0
        self.confirmed: dict[int, int] = {}     # номер трекера -> последний кадр, где трек был виден
        self.display_ids: dict[int, int] = {}   # номер трекера -> наш номер
        self.next_display_id = 1
        self.reused = 0                         # сколько раз номер вернулся по внешнему виду

    def filter(self, detections: list[Detection], confirm_confidence: float,
               frame: np.ndarray | None = None) -> list[Detection]:
        """frame нужен только для appearance (гистограммы внутри рамок)."""
        self.frame_index += 1
        kept: list[Detection] = []
        # номера, которые уже есть на этом кадре, новому треку отдавать нельзя
        taken = {self.display_ids[d.track_id] for d in detections if d.track_id in self.display_ids}
        for det in detections:
            if det.track_id is None:
                # без track_id подтверждать нечего - обычный порог
                if det.confidence >= confirm_confidence:
                    kept.append(det)
                continue
            if det.confidence >= confirm_confidence or det.track_id in self.confirmed:
                self.confirmed[det.track_id] = self.frame_index
                if det.track_id not in self.display_ids:
                    self.display_ids[det.track_id] = self._new_display_id(det, frame, taken)
                    taken.add(self.display_ids[det.track_id])
                kept.append(replace(det, track_id=self.display_ids[det.track_id]))

        if self.appearance is not None and frame is not None:
            self.appearance.update(kept, frame, self.frame_index)

        old = [track_id for track_id, last in self.confirmed.items()
               if self.frame_index - last > self.forget_after_frames]
        for track_id in old:
            del self.confirmed[track_id]
            del self.display_ids[track_id]   # номера трекера не повторяются, наш номер тоже не вернётся
        return kept

    def _new_display_id(self, det: Detection, frame: np.ndarray | None, taken: set[int]) -> int:
        """Номер похожего пропавшего трека или следующий по порядку."""
        if self.appearance is not None and frame is not None:
            old = self.appearance.match(det, frame, self.frame_index, taken)
            if old is not None:
                # прежний трек трекера с этим номером больше не используется, иначе номер раздвоится
                for track_id in [t for t, d in self.display_ids.items() if d == old]:
                    del self.display_ids[track_id]
                    self.confirmed.pop(track_id, None)
                self.reused += 1
                return old
        display_id = self.next_display_id
        self.next_display_id += 1
        return display_id
