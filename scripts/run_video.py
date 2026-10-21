"""Этап 2: показ видеопотока с FPS.

Запуск из корня проекта:  python -m scripts.run_video
Выход: Esc или q (в английской раскладке), либо закрыть окно.
"""
from __future__ import annotations

import logging
import time

import cv2

from src.capture.video_capture import VideoSource
from src.config import load_config
from src.logging.setup import setup_logging
from src.monitoring.fps_meter import FPSMeter

WINDOW_NAME = "Industrial Vision"


def main() -> None:
    config = load_config()
    setup_logging(config)
    logger = logging.getLogger("vision.app")

    video_cfg = config["video"]
    source = VideoSource(
        source=video_cfg["source"],
        camera_id=video_cfg.get("camera_id", "cam_01"),
        reconnect_interval=float(video_cfg["reconnect_interval"]),
        reconnect_attempts=int(config["reliability"]["reconnect_attempts"]),
        read_timeout=float(video_cfg["read_timeout"]),
    )

    # target_fps ограничивает скорость показа (иначе файл "пролетит" за секунды).
    # 0 - без ограничения, так меряется максимальная скорость обработки.
    target_fps = float(video_cfg.get("target_fps", 0))
    frame_interval = 1.0 / target_fps if target_fps > 0 else 0.0
    fps_meter = FPSMeter(window=30)

    logger.info("Запуск видеопотока, источник: %s", source.source)
    try:
        source.open()
        while True:
            loop_start = time.perf_counter()

            frame = source.read()
            fps = fps_meter.tick()

            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):  # Esc или q
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break  # окно закрыли крестиком

            elapsed = time.perf_counter() - loop_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    except RuntimeError as exc:
        logger.critical("Работа остановлена: %s", exc)
    except KeyboardInterrupt:
        logger.info("Остановлено пользователем (Ctrl+C)")
    finally:
        source.close()
        cv2.destroyAllWindows()
        logger.info("Завершение работы")


if __name__ == "__main__":
    main()
