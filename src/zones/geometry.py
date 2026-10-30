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


def side_of_line(point: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> int:
    """С какой стороны от направления a -> b лежит точка (координаты кадра, y вниз).

    +1 - справа, -1 - слева, 0 - ровно на прямой. Знак векторного произведения
    (b - a) x (point - a)."""
    cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
    if cross > 0:
        return 1
    if cross < 0:
        return -1
    return 0


def segments_intersect(p1: tuple[int, int], p2: tuple[int, int],
                       a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Пересекается ли отрезок движения p1-p2 с отрезком линии a-b.
    Концы отрезков лежат по разные стороны друг от друга (касание считается)."""
    return (side_of_line(p1, a, b) * side_of_line(p2, a, b) <= 0
            and side_of_line(a, p1, p2) * side_of_line(b, p1, p2) <= 0)
