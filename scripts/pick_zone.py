"""Рисование зоны мышкой на кадре видео.

Запуск из корня проекта:  python -m scripts.pick_zone
(видео берётся из video.source в configs/configuration.yaml)

Управление:
  левая кнопка мыши - добавить точку      правая кнопка - убрать последнюю
  Пробел - следующий кадр видео           c - очистить все точки
  Enter - напечатать координаты для configs/zones.yaml      Esc - выход
"""
from __future__ import annotations

import cv2

from src.capture.video_capture import VideoSource
from src.config import load_config

WINDOW_NAME = "Pick zone"
points: list[tuple[int, int]] = []


def on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN and points:
        points.pop()


def print_polygon(width: int, height: int) -> None:
    if len(points) < 3:
        print("Нужно минимум 3 точки")
        return
    print("\n    polygon:")
    for x, y in points:
        print(f"      - [{x / width:.3f}, {y / height:.3f}]")
    print("Скопируйте эти строки в configs/zones.yaml вместо старого polygon\n")


def main() -> None:
    config = load_config()
    source = VideoSource(config["video"]["source"], reconnect_attempts=1, reconnect_interval=1)
    source.open()
    frame = source.read()
    height, width = frame.shape[:2]

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    print(__doc__)
    while True:
        view = frame.copy()
        for i, p in enumerate(points):
            cv2.circle(view, p, 5, (0, 0, 255), -1)
            if i > 0:
                cv2.line(view, points[i - 1], p, (0, 255, 255), 2)
        if len(points) > 2:
            cv2.line(view, points[-1], points[0], (0, 255, 255), 1)
        cv2.imshow(WINDOW_NAME, view)

        key = cv2.waitKey(30) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == 32:          # пробел
            frame = source.read()
        elif key == ord("c"):
            points.clear()
        elif key == 13:        # Enter
            print_polygon(width, height)

    source.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
