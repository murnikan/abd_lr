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


LINE_COLOR = (0, 165, 255)       # оранжевый - линия подсчёта
LINE_FLASH_COLOR = (0, 0, 255)   # красный - линию только что пересекли


def draw_lines(frame: np.ndarray, lines_px: dict[str, tuple[tuple[int, int], tuple[int, int]]],
               counts: dict[str, dict[str, int]], flashing: set[str] | None = None) -> np.ndarray:
    """Линия подсчёта, стрелка в сторону "in" и счётчики in / out.
    Линии из flashing (только что пересечённые) - красные и толще."""
    for name, (a, b) in lines_px.items():
        if flashing and name in flashing:
            cv2.line(frame, a, b, LINE_FLASH_COLOR, 7)
        else:
            cv2.line(frame, a, b, LINE_COLOR, 3)
        mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = max((dx * dx + dy * dy) ** 0.5, 1.0)
        # перпендикуляр влево от направления a -> b - туда идёт "in"
        tip = (int(mid[0] + dy / length * 40), int(mid[1] - dx / length * 40))
        cv2.arrowedLine(frame, mid, tip, LINE_COLOR, 2, tipLength=0.3)
        cv2.putText(frame, "in", tip, FONT, 0.6, LINE_COLOR, 2, cv2.LINE_AA)
        c = counts.get(name, {"in": 0, "out": 0})
        cv2.putText(frame, f"{name}  in: {c['in']} | out: {c['out']}", (a[0], a[1] - 10),
                    FONT, 0.7, LINE_COLOR, 2, cv2.LINE_AA)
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


def draw_ppe_status(frame: np.ndarray, person: Detection, helmet_ok: bool, vest_ok: bool,
                    violation: bool) -> np.ndarray:
    """Подпись внутри рамки человека, сверху: что найдено из СИЗ.
    Красная - нарушение подтверждено."""
    text = f"helmet {'OK' if helmet_ok else 'NO'} | vest {'OK' if vest_ok else 'NO'}"
    color = (0, 0, 255) if violation else (0, 200, 0)
    position = (person.x1 + 4, max(person.y1 + 20, 20))
    cv2.putText(frame, text, position, FONT, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, position, FONT, 0.6, color, 2, cv2.LINE_AA)
    return frame


def draw_ppe_items(frame: np.ndarray, items: list[Detection]) -> np.ndarray:
    """Тонкие рамки касок и жилетов от PPE-модели."""
    for det in items:
        if det.class_name in ("helmet", "vest"):
            color = (0, 255, 255) if det.class_name == "helmet" else (0, 165, 255)
            cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 1)
    return frame


def draw_fire_smoke(frame: np.ndarray, detections: list[Detection],
                    fire_class: str, smoke_class: str, spill_class: str = "spill") -> np.ndarray:
    """Огонь - красные рамки, дым - серые, разлив - голубые.
    Если у объекта есть маска (модель сегментации) - закрашенный контур вместо рамки."""
    for det in detections:
        name = det.class_name.lower()
        if name == fire_class:
            color = (0, 0, 255)
        elif name == smoke_class:
            color = (180, 180, 180)
        elif name == spill_class:
            color = (255, 200, 0)
        else:
            continue
        if det.mask:
            contour = np.array(det.mask, dtype=np.int32)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [contour], color)
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, dst=frame)   # полупрозрачная заливка
            cv2.polylines(frame, [contour], True, color, 2)
        else:
            cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        cv2.putText(frame, f"{name} {det.confidence:.2f}", (det.x1 + 2, max(det.y1 - 5, 15)),
                    FONT, 0.6, color, 2, cv2.LINE_AA)
    return frame
