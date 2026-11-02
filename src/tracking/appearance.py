"""Возврат номера трека по внешнему виду: гистограмма цвета и яркости внутри рамки.

ByteTrack сопоставляет объекты только по положению рамок. Если человека на
секунду закрыл столб или другой человек, трекер заводит новый трек, и номер
на экране меняется. Здесь для каждого показанного трека хранится гистограмма
HSV (оттенок, насыщенность, яркость) центральной части рамки. Новый трек
сравнивается с недавно пропавшими треками того же класса, которые пропали
неподалёку; если гистограммы похожи, новому треку возвращается старый номер.

Ограничение: двое в одинаковой одежде для гистограммы одинаковы, поэтому
дополнительно проверяется расстояние от места, где трек пропал.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from src.inference.types import Detection

BINS = [8, 4, 4]                   # оттенок, насыщенность, яркость
RANGES = [0, 180, 0, 256, 0, 256]  # диапазоны HSV в OpenCV
UPDATE_RATE = 0.3                  # доля нового кадра в сохранённой гистограмме


def box_histogram(frame: np.ndarray, det: Detection) -> np.ndarray | None:
    """Гистограмма HSV центральной части рамки (края рамки - в основном фон).
    None - рамка вне кадра или слишком мала."""
    w, h = det.x2 - det.x1, det.y2 - det.y1
    x1, x2 = max(det.x1 + w // 5, 0), min(det.x2 - w // 5, frame.shape[1])
    y1, y2 = max(det.y1 + h // 10, 0), min(det.y2 - h // 10, frame.shape[0])
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, BINS, RANGES).flatten()
    return hist / hist.sum()


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1 - одинаковые гистограммы, 0 - совсем разные (через расстояние Бхаттачарьи)."""
    return 1.0 - float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


@dataclass
class _Track:
    class_name: str
    hist: np.ndarray
    center: tuple[float, float]
    height: float
    last_frame: int


class AppearanceMemory:
    """Гистограммы показанных треков (ключ - номер на экране)."""

    def __init__(self, min_similarity: float = 0.6, max_distance: float = 1.5,
                 max_lost_frames: int = 50):
        self.min_similarity = min_similarity
        self.max_distance = max_distance        # в высотах рамки
        self.max_lost_frames = max_lost_frames  # сколько кадров помнить пропавший трек
        self.tracks: dict[int, _Track] = {}

    def match(self, det: Detection, frame: np.ndarray, frame_index: int, taken: set[int]) -> int | None:
        """Номер пропавшего трека, похожего на новую рамку det, или None.
        taken - номера, которые уже есть на этом кадре."""
        hist = box_histogram(frame, det)
        if hist is None:
            return None
        cx, cy = (det.x1 + det.x2) / 2, (det.y1 + det.y2) / 2
        best, best_score = None, self.min_similarity
        for display_id, t in self.tracks.items():
            if display_id in taken or t.class_name != det.class_name:
                continue
            if frame_index - t.last_frame > self.max_lost_frames:
                continue
            if hypot(cx - t.center[0], cy - t.center[1]) > self.max_distance * max(t.height, det.y2 - det.y1):
                continue
            score = similarity(t.hist, hist)
            if score >= best_score:
                best, best_score = display_id, score
        return best

    def update(self, detections: list[Detection], frame: np.ndarray, frame_index: int) -> None:
        """Запоминает гистограммы и положение показанных на этом кадре треков."""
        for det in detections:
            if det.track_id is None:
                continue
            hist = box_histogram(frame, det)
            if hist is None:
                continue
            center = ((det.x1 + det.x2) / 2, (det.y1 + det.y2) / 2)
            t = self.tracks.get(det.track_id)
            if t is None or t.class_name != det.class_name:
                self.tracks[det.track_id] = _Track(det.class_name, hist, center, det.y2 - det.y1, frame_index)
                continue
            t.hist = (1 - UPDATE_RATE) * t.hist + UPDATE_RATE * hist
            t.center, t.height, t.last_frame = center, det.y2 - det.y1, frame_index

        old = [k for k, t in self.tracks.items() if frame_index - t.last_frame > self.max_lost_frames]
        for key in old:
            del self.tracks[key]


def make_appearance(cfg: dict | None, frame_step: int = 1) -> AppearanceMemory | None:
    """Из раздела tracking.appearance конфига; None - выключено.
    max_lost_frames в конфиге - в кадрах видео. При video.frame_step 3 обработанных
    кадров втрое меньше, поэтому память делится на шаг: время памяти не меняется.
    Иначе пропавший трек помнится втрое дольше и его номер забирает другой прохожий."""
    if not cfg or not cfg.get("enabled", False):
        return None
    return AppearanceMemory(min_similarity=float(cfg["min_similarity"]),
                            max_distance=float(cfg["max_distance"]),
                            max_lost_frames=max(1, round(int(cfg["max_lost_frames"]) / max(1, frame_step))))
