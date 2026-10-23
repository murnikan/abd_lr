from __future__ import annotations

import cv2
import numpy as np

from src.inference.types import Detection


def bottom_center(det: Detection) -> tuple[int, int]:
    """Середина нижнего края рамки - примерная точка контакта с полом (п. 10.2)."""
    return ((det.x1 + det.x2) // 2, det.y2)


def to_pixels(polygon: list[list[float]], width: int, height: int) -> list[tuple[int, int]]:
    """Нормированные координаты [0..1] -> пиксели конкретного кадра."""
    return [(round(x * width), round(y * height)) for x, y in polygon]


def point_in_polygon(point: tuple[int, int], polygon_px: list[tuple[int, int]]) -> bool:
    """True, если точка внутри многоугольника или на его границе."""
    contour = np.array(polygon_px, dtype=np.int32)
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0
