"""Основной конвейер (этап 5): видео -> детектор -> tracking -> зоны -> события.

Запуск из корня проекта:  python -m scripts.run_pipeline
Выход: Esc или q (в английской раскладке), либо закрыть окно.
"""
from __future__ import annotations

import logging
import time
from collections import Counter

import cv2

from src.analytics.zone_monitor import ZoneMonitor
from src.capture.video_capture import VideoSource
from src.config import load_config
from src.inference.detector import Detector, DetectorError
from src.inference.drawing import draw_banner, draw_detections, draw_info, draw_points, draw_zones
from src.logging.setup import setup_logging
from src.monitoring.fps_meter import FPSMeter
from src.zones.geometry import bottom_center, to_pixels
from src.zones.zones import load_zones

WINDOW_NAME = "Industrial Vision - pipeline"
BANNER_SECONDS = 3.0   # сколько секунд показывать плашку с последним событием


def main() -> None:
    config = load_config()
    setup_logging(config)
    logger = logging.getLogger("vision.app")

    video_cfg = config["video"]
    inf_cfg = config["inference"]
    track_cfg = config["tracking"]
    zones_cfg = config["zones"]
    events_cfg = config["events"]

    try:
        detector = Detector(
            model_path=inf_cfg["model"],
            confidence=float(inf_cfg["confidence_threshold"]),
            iou=float(inf_cfg["iou_threshold"]),
            image_size=int(inf_cfg["image_size"]),
            device=str(inf_cfg["device"]),
            classes=inf_cfg.get("classes"),
        )
    except DetectorError as exc:
        logger.critical("Детектор не запущен: %s", exc)
        return

    zones = load_zones(zones_cfg["configuration_file"]) if zones_cfg["enabled"] else []
    monitor = ZoneMonitor(
        zones,
        n=int(events_cfg["confirmation_n"]),
        m=int(events_cfg["confirmation_m"]),
        cooldown_sec=float(events_cfg["cooldown_sec"]),
    )
    logger.info("Зон загружено: %d (%s), tracking: %s", len(zones),
                ", ".join(z.name for z in zones) or "нет", track_cfg["enabled"])

    source = VideoSource(
        source=video_cfg["source"],
        camera_id=video_cfg.get("camera_id", "cam_01"),
        reconnect_interval=float(video_cfg["reconnect_interval"]),
        reconnect_attempts=int(config["reliability"]["reconnect_attempts"]),
        read_timeout=float(video_cfg["read_timeout"]),
    )
    target_fps = float(video_cfg.get("target_fps", 0))
    frame_interval = 1.0 / target_fps if target_fps > 0 else 0.0
    fps_meter = FPSMeter(window=30)

    banner_text, banner_until = "", 0.0
    event_count = 0

    try:
        source.open()
        while True:
            loop_start = time.perf_counter()
            frame = source.read()
            h, w = frame.shape[:2]

            if track_cfg["enabled"]:
                detections = detector.track(frame, tracker=track_cfg["tracker"])
            else:
                detections = detector.predict(frame)

            now = time.monotonic()
            for event in monitor.update(detections, w, h, now):
                event_count += 1
                track = f" #{event.track_id}" if event.track_id is not None else ""
                banner_text = f"{event.event_type}: {event.class_name}{track} in {event.zone}"
                banner_until = now + BANNER_SECONDS

            # Отрисовка
            draw_zones(frame, {z.name: to_pixels(z.polygon, w, h) for z in zones}, monitor.occupied)
            draw_detections(frame, detections)
            draw_points(frame, [bottom_center(d) for d in detections])
            fps = fps_meter.tick()
            counts = Counter(d.class_name for d in detections)
            draw_info(frame, [
                f"FPS: {fps:.1f}  device: {detector.device}",
                "  ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "no objects",
                f"events: {event_count}",
            ])
            if now < banner_until:
                draw_banner(frame, banner_text)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            elapsed = time.perf_counter() - loop_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    except (RuntimeError, DetectorError) as exc:
        logger.critical("Работа остановлена: %s", exc)
    except KeyboardInterrupt:
        logger.info("Остановлено пользователем (Ctrl+C)")
    finally:
        source.close()
        cv2.destroyAllWindows()
        logger.info("Завершение работы, событий за сеанс: %d", event_count)


if __name__ == "__main__":
    main()
