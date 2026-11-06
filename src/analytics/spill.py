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
                 min_area: float = 0.005, persist_frames: int = 50, align: bool = False,
                 edge_threshold: float = 0, floor_from: float = 0.0):
        self.background_frames = background_frames
        self.diff_threshold = diff_threshold
        self.min_area = min_area          # доля кадра
        self.persist_frames = persist_frames
        self.align = align                # подгонять кадр под фон, если камера чуть плывёт
        self.edge_threshold = edge_threshold  # края фона ярче этого не считаем (0 - считать всё)
        self.floor_from = floor_from      # пол - кадр ниже этой доли высоты (0.4 - нижние 60 %)
        self.allowed: np.ndarray | None = None  # где вообще ищем пятно: пол без резких краёв
        self._samples: list[np.ndarray] = []
        self.background: np.ndarray | None = None
        self.persistent: np.ndarray | None = None   # сколько кадров подряд пиксель «изменён»
        self._warp = np.eye(2, 3, dtype=np.float32)  # последний сдвиг/масштаб кадра к фону

    @staticmethod
    def _prepare(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (7, 7), 0)

    def _allowed_area(self, background: np.ndarray) -> np.ndarray:
        """Где ищем пятно: только пол (низ кадра) и без резких краёв фона.

        На контурах бочек, швах плитки и рамах даже после подгонки остаётся
        «дрожание» в 1-2 px - оно и давало красные контуры на масках.
        """
        allowed = np.ones(background.shape, dtype=bool)
        allowed[:int(background.shape[0] * self.floor_from)] = False
        if self.edge_threshold > 0:
            gx = cv2.Sobel(background, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(background, cv2.CV_32F, 0, 1)
            edges = (cv2.magnitude(gx, gy) > self.edge_threshold).astype(np.uint8)
            edges = cv2.dilate(edges, np.ones((7, 7), np.uint8))   # край с запасом в 3 px
            allowed &= edges == 0
        return allowed

    def _aligned(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Кадр, подогнанный к фону (сдвиг, поворот, масштаб), и маска пикселей, где он есть.

        Без этого дрожание или медленный наезд камеры даёт «пятна» на всех краях
        предметов. Подгонка ищется на уменьшенном кадре (быстрее), начиная
        с прошлого результата: камера плывёт плавно.
        """
        h, w = gray.shape
        scale = min(1.0, 320 / w)
        small = cv2.resize(gray, None, fx=scale, fy=scale).astype(np.float32)
        small_bg = cv2.resize(self.background, None, fx=scale, fy=scale).astype(np.float32)
        warp = self._warp.copy()
        warp[:, 2] *= scale
        try:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
            _, warp = cv2.findTransformECC(small_bg, small, warp, cv2.MOTION_AFFINE, criteria, None, 1)
            warp[:, 2] /= scale
            self._warp = warp
        except cv2.error:
            pass                                  # не сошлось - берём прошлую подгонку
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        aligned = cv2.warpAffine(gray, self._warp, (w, h), flags=flags)
        valid = cv2.warpAffine(np.full_like(gray, 255), self._warp, (w, h), flags=flags)
        valid = cv2.erode(valid, np.ones((9, 9), np.uint8))   # края после сдвига не считаем
        return aligned, valid

    def update(self, frame: np.ndarray, roi_mask: np.ndarray | None = None) -> tuple[np.ndarray | None, float]:
        """Возвращает маску устойчивого пятна (или None, пока копится фон) и её долю площади."""
        gray = self._prepare(frame)
        if self.background is None:
            self._samples.append(gray)
            if len(self._samples) >= self.background_frames:
                self.background = np.median(np.stack(self._samples), axis=0).astype(np.uint8)
                self.persistent = np.zeros_like(gray, dtype=np.uint16)
                self.allowed = self._allowed_area(self.background)
            return None, 0.0

        valid = None
        if self.align:
            gray, valid = self._aligned(gray)
        diff = cv2.absdiff(gray, self.background)
        changed = diff > self.diff_threshold
        if valid is not None:
            changed &= valid > 0
        changed &= self.allowed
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
