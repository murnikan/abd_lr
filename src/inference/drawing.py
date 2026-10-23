from __future__ import annotations

import cv2
import numpy as np

from src.inference.types import Detection

FONT = cv2.FONT_HERSHEY_SIMPLEX
VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}

# Цвета в OpenCV задаются в порядке BGR
PERSON_COLOR = (0, 200, 0)      # зелёный
VEHICLE_COLOR = (0, 140, 255)   # оранжевый
OTHER_COLOR = (255, 120, 0)     # синий


def color_for(class_name: str) -> tuple[int, int, int]:
    if class_name == "person":
        return PERSON_COLOR
    if class_name in VEHICLE_CLASSES:
        return VEHICLE_COLOR
    return OTHER_COLOR


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Рисует рамку и подпись 'класс confidence' для каждой детекции."""
    for det in detections:
        color = color_for(det.class_name)
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)

        track = f" #{det.track_id}" if det.track_id is not None else ""
        label = f"{det.class_name}{track} {det.confidence:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        y = max(det.y1, text_h + 4)  # чтобы подпись не уехала за верх кадра
        cv2.rectangle(frame, (det.x1, y - text_h - 4), (det.x1 + text_w + 4, y), color, -1)
        cv2.putText(frame, label, (det.x1 + 2, y - 3), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def draw_info(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """Служебный текст в левом верхнем углу (FPS, время инференса и т.п.)."""
    for i, text in enumerate(lines):
        position = (10, 25 + i * 25)
        cv2.putText(frame, text, position, FONT, 0.7, (0, 0, 0), 4, cv2.LINE_AA)    # обводка
        cv2.putText(frame, text, position, FONT, 0.7, (0, 255, 0), 2, cv2.LINE_AA)  # текст
    return frame


ZONE_COLOR = (255, 255, 0)        # голубой - зона свободна
ZONE_ALARM_COLOR = (0, 0, 255)    # красный - в зоне подтверждённый объект


def draw_zones(frame: np.ndarray, zones_px: dict[str, list[tuple[int, int]]],
               occupied: dict[str, bool]) -> np.ndarray:
    """Контур каждой зоны и её имя; занятая зона рисуется красным."""
    for name, points in zones_px.items():
        color = ZONE_ALARM_COLOR if occupied.get(name) else ZONE_COLOR
        contour = np.array(points, dtype=np.int32)
        cv2.polylines(frame, [contour], isClosed=True, color=color, thickness=2)
        cv2.putText(frame, name, points[0], FONT, 0.6, color, 2, cv2.LINE_AA)
    return frame


def draw_points(frame: np.ndarray, points: list[tuple[int, int]]) -> np.ndarray:
    """Точки, по которым проверяется попадание в зону (низ рамки)."""
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (255, 0, 255), -1)
    return frame


def draw_banner(frame: np.ndarray, text: str) -> np.ndarray:
    """Красная плашка внизу кадра - последнее событие."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 35), (w, h), (0, 0, 180), -1)
    cv2.putText(frame, text, (10, h - 10), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return frame
