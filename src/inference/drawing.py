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

        label = f"{det.class_name} {det.confidence:.2f}"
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
