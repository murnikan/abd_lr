from __future__ import annotations

import cv2
import numpy as np


class SpillDetector:
    """Исследовательский детектор разлива (п. 13.1) без нейросети.

    Идея: камера стоит неподвижно, первые кадры - «чистый пол» (фон).
    Новое пятно на полу - область, которая заметно отличается от фона и
    держится долго (не человек, который прошёл мимо). Получается маска
    (сегментация), а не прямоугольник - для пятна произвольной формы это точнее.
    Ограничение: метод не отличает разлив от любого нового неподвижного
    предмета, тени или смены освещения - поэтому это исследование, а не
    рабочая функция.
    """

    def __init__(self, background_frames: int = 25, diff_threshold: int = 30,
                 min_area: float = 0.005, persist_frames: int = 50):
        self.background_frames = background_frames
        self.diff_threshold = diff_threshold
        self.min_area = min_area          # доля кадра
        self.persist_frames = persist_frames
        self._samples: list[np.ndarray] = []
        self.background: np.ndarray | None = None
        self.persistent: np.ndarray | None = None   # сколько кадров подряд пиксель «изменён»

    @staticmethod
    def _prepare(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (7, 7), 0)

    def update(self, frame: np.ndarray, roi_mask: np.ndarray | None = None) -> tuple[np.ndarray | None, float]:
        """Возвращает маску устойчивого пятна (или None, пока копится фон) и её долю площади."""
        gray = self._prepare(frame)
        if self.background is None:
            self._samples.append(gray)
            if len(self._samples) >= self.background_frames:
                self.background = np.median(np.stack(self._samples), axis=0).astype(np.uint8)
                self.persistent = np.zeros_like(gray, dtype=np.uint16)
            return None, 0.0

        diff = cv2.absdiff(gray, self.background)
        changed = diff > self.diff_threshold
        if roi_mask is not None:
            changed &= roi_mask > 0
        # счётчик подряд идущих кадров изменения: человек проходит быстро, пятно - остаётся
        self.persistent = np.where(changed, np.minimum(self.persistent + 1, 60000), 0).astype(np.uint16)
        mask = (self.persistent >= self.persist_frames).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        area = float(mask.mean() / 255)
        return mask, area

    def is_spill(self, area: float) -> bool:
        return area >= self.min_area
