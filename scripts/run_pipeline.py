"""Основной конвейер: видео -> детектор -> tracking -> зоны + СИЗ + дым/огонь -> события.

Запуск из корня проекта:  python -m scripts.run_pipeline
Выход: Esc или q (в английской раскладке), либо закрыть окно.
"""
from __future__ import annotations

import logging
import time
from collections import Counter

import cv2

from src.analytics.fire_smoke import FireSmokeMonitor
from src.analytics.ppe import PPEMonitor
from src.analytics.zone_monitor import ZoneMonitor
from src.capture.video_capture import VideoSource
from src.config import load_config
from src.inference.detector import Detector, DetectorError
from src.inference.drawing import (
    draw_banner,
    draw_detections,
    draw_fire_smoke,
    draw_info,
    draw_points,
    draw_ppe_items,
    draw_ppe_status,
    draw_zones,
)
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
    ppe_cfg = config["ppe"]
    fs_cfg = config["fire_smoke"]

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

    # Вторая модель - каски и жилеты (этап 4); работает по всему кадру
    ppe_detector = None
    ppe_monitor = None
    if ppe_cfg["enabled"]:
        try:
            ppe_detector = Detector(
                model_path=ppe_cfg["model"],
                confidence=float(ppe_cfg["confidence_threshold"]),
                iou=float(inf_cfg["iou_threshold"]),
                image_size=int(inf_cfg["image_size"]),
                device=str(inf_cfg["device"]),
            )
        except DetectorError as exc:
            logger.critical("PPE-модель не запущена: %s", exc)
            return
        ppe_monitor = PPEMonitor(
            n=int(ppe_cfg["confirmation_n"]),
            m=int(ppe_cfg["confirmation_m"]),
            cooldown_sec=float(events_cfg["cooldown_sec"]),
            min_person_height=int(ppe_cfg["min_person_height"]),
            helmet_region=float(ppe_cfg["helmet_region"]),
            helmet_class=ppe_cfg["helmet_class"],
            vest_class=ppe_cfg["vest_class"],
            min_person_confidence=float(ppe_cfg.get("min_person_confidence", 0.0)),
            edge_margin=int(ppe_cfg.get("edge_margin", 0)),
        )

    # Третья модель - дым и огонь (готовая модель, этап 7)
    fs_detector = None
    fs_monitor = None
    fire_cls, smoke_cls = fs_cfg["fire_class"].lower(), fs_cfg["smoke_class"].lower()
    if fs_cfg["enabled"]:
        try:
            fs_detector = Detector(
                model_path=fs_cfg["model"],
                confidence=min(float(fs_cfg["fire_confidence"]), float(fs_cfg["smoke_confidence"])),
                iou=float(inf_cfg["iou_threshold"]),
                image_size=int(inf_cfg["image_size"]),
                device=str(inf_cfg["device"]),
            )
            fs_detector.require_classes([fire_cls, smoke_cls])
        except DetectorError as exc:
            logger.critical("Модель дыма/огня не запущена: %s", exc)
            return
        fs_monitor = FireSmokeMonitor(
            classes={fire_cls: "fire_detected", smoke_cls: "smoke_detected"},
            n=int(fs_cfg["confirmation_n"]),
            m=int(fs_cfg["confirmation_m"]),
            cooldown_sec=float(events_cfg["cooldown_sec"]),
            min_confidence={fire_cls: float(fs_cfg["fire_confidence"]),
                            smoke_cls: float(fs_cfg["smoke_confidence"])},
            min_area=float(fs_cfg["min_area"]),
        )

    zones = load_zones(zones_cfg["configuration_file"]) if zones_cfg["enabled"] else []
    monitor = ZoneMonitor(
        zones,
        n=int(events_cfg["confirmation_n"]),
        m=int(events_cfg["confirmation_m"]),
        cooldown_sec=float(events_cfg["cooldown_sec"]),
    )
    logger.info("Зон загружено: %d (%s), tracking: %s, контроль СИЗ: %s, дым/огонь: %s", len(zones),
                ", ".join(z.name for z in zones) or "нет", track_cfg["enabled"], ppe_cfg["enabled"],
                fs_cfg["enabled"])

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
            new_events = monitor.update(detections, w, h, now)

            ppe_items, ppe_statuses = [], {}
            if ppe_detector is not None:
                ppe_items = ppe_detector.predict(frame)
                ppe_events, ppe_statuses = ppe_monitor.update(detections, ppe_items, w, h, now)
                new_events += ppe_events

            fs_items = []
            if fs_detector is not None:
                fs_items = fs_detector.predict(frame)
                new_events += fs_monitor.update(fs_items, w, h, now, video_time=source.position_sec)

            for event in new_events:
                event_count += 1
                track = f" #{event.track_id}" if event.track_id is not None else ""
                zone = getattr(event, "zone", None)
                banner_text = f"{event.event_type}: {event.class_name}{track}" + (f" in {zone}" if zone else "")
                banner_until = now + BANNER_SECONDS

            # Отрисовка
            draw_zones(frame, {z.name: to_pixels(z.polygon, w, h) for z in zones}, monitor.occupied)
            draw_detections(frame, detections)
            draw_points(frame, [bottom_center(d) for d in detections])
            draw_ppe_items(frame, ppe_items)
            draw_fire_smoke(frame, fs_items, fire_cls, smoke_cls)
            for index, status in ppe_statuses.items():
                if status.checked:
                    draw_ppe_status(frame, detections[index], status.helmet, status.vest,
                                    status.helmet_violation or status.vest_violation)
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
