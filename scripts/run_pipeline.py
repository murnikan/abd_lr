"""Основной конвейер:
видео -> детектор + tracking -> аналитика (зоны, СИЗ, дым/огонь, присутствие)
-> Event Engine (event.json + snapshot) -> журналы.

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
from src.analytics.presence import PresenceMonitor
from src.analytics.zone_monitor import ZoneMonitor
from src.capture.video_capture import VideoSource
from src.config import load_config
from src.events.event_engine import EventEngine
from src.events.storage import EventStorage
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
from src.monitoring.system_monitor import SystemMonitor
from src.zones.geometry import bottom_center, to_pixels
from src.zones.zones import load_zones

WINDOW_NAME = "Industrial Vision - pipeline"
BANNER_SECONDS = 3.0   # сколько секунд показывать плашку с последним событием


def make_detector(model: str, confidence: float, inf_cfg: dict, classes=None) -> Detector:
    return Detector(model_path=model, confidence=confidence,
                    iou=float(inf_cfg["iou_threshold"]), image_size=int(inf_cfg["image_size"]),
                    device=str(inf_cfg["device"]), classes=classes)


def main() -> None:
    config = load_config()
    setup_logging(config)
    logger = logging.getLogger("vision.app")
    video_cfg, inf_cfg, track_cfg = config["video"], config["inference"], config["tracking"]
    zones_cfg, events_cfg = config["zones"], config["events"]
    ppe_cfg, fs_cfg, storage_cfg = config["ppe"], config["fire_smoke"], config["storage"]
    camera_id = video_cfg.get("camera_id", "cam_01")
    n, m, cooldown = int(events_cfg["confirmation_n"]), int(events_cfg["confirmation_m"]), float(events_cfg["cooldown_sec"])

    # --- Модели ---------------------------------------------------------------
    fire_cls, smoke_cls = fs_cfg["fire_class"].lower(), fs_cfg["smoke_class"].lower()
    try:
        detector = make_detector(inf_cfg["model"], float(inf_cfg["confidence_threshold"]),
                                 inf_cfg, inf_cfg.get("classes"))
        ppe_detector = make_detector(ppe_cfg["model"], float(ppe_cfg["confidence_threshold"]),
                                     inf_cfg) if ppe_cfg["enabled"] else None
        fs_detector = None
        if fs_cfg["enabled"]:
            fs_detector = make_detector(fs_cfg["model"], min(float(fs_cfg["fire_confidence"]),
                                                             float(fs_cfg["smoke_confidence"])), inf_cfg)
            fs_detector.require_classes([fire_cls, smoke_cls])
    except DetectorError as exc:
        logger.critical("Модель не запущена: %s", exc)
        return

    # --- Аналитика (не зависит от конкретных моделей) ------------------------
    zones = load_zones(zones_cfg["configuration_file"]) if zones_cfg["enabled"] else []
    zone_monitor = ZoneMonitor(zones, n=n, m=m, cooldown_sec=cooldown)
    presence = PresenceMonitor(n=n, m=m) if events_cfg.get("person_detected", False) else None
    ppe_monitor = PPEMonitor(
        n=int(ppe_cfg["confirmation_n"]), m=int(ppe_cfg["confirmation_m"]), cooldown_sec=cooldown,
        min_person_height=int(ppe_cfg["min_person_height"]), helmet_region=float(ppe_cfg["helmet_region"]),
        helmet_class=ppe_cfg["helmet_class"], vest_class=ppe_cfg["vest_class"],
        min_person_confidence=float(ppe_cfg.get("min_person_confidence", 0.0)),
        edge_margin=int(ppe_cfg.get("edge_margin", 0)),
    ) if ppe_detector else None
    fs_monitor = FireSmokeMonitor(
        classes={fire_cls: "fire_detected", smoke_cls: "smoke_detected"},
        n=int(fs_cfg["confirmation_n"]), m=int(fs_cfg["confirmation_m"]), cooldown_sec=cooldown,
        min_confidence={fire_cls: float(fs_cfg["fire_confidence"]), smoke_cls: float(fs_cfg["smoke_confidence"])},
        min_area=float(fs_cfg["min_area"]),
    ) if fs_detector else None

    # --- События, хранилище, мониторинг ---------------------------------------
    storage = EventStorage(storage_cfg["root"], save_snapshot=bool(storage_cfg["save_snapshot"]),
                           retention_days=int(storage_cfg["retention_days"]))
    storage.cleanup()
    engine = EventEngine(camera_id, storage)
    monitor_cfg = config["monitoring"]
    system_monitor = SystemMonitor(float(monitor_cfg["interval_seconds"])) if monitor_cfg["enabled"] else None

    source = VideoSource(
        source=video_cfg["source"], camera_id=camera_id,
        reconnect_interval=float(video_cfg["reconnect_interval"]),
        reconnect_attempts=int(config["reliability"]["reconnect_attempts"]),
        read_timeout=float(video_cfg["read_timeout"]),
        on_event=engine.camera_event,   # camera_stream_lost / camera_stream_restored
    )
    logger.info("Запуск: зон %d, tracking %s, СИЗ %s, дым/огонь %s, person_detected %s, события -> %s",
                len(zones), track_cfg["enabled"], ppe_cfg["enabled"], fs_cfg["enabled"],
                presence is not None, storage.root)

    target_fps = float(video_cfg.get("target_fps", 0))
    frame_interval = 1.0 / target_fps if target_fps > 0 else 0.0
    fps_meter = FPSMeter(window=30)
    banner_text, banner_until = "", 0.0

    try:
        source.open()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 1280, 720)
        while True:
            loop_start = time.perf_counter()
            frame = source.read()
            h, w = frame.shape[:2]
            now = time.monotonic()

            # 1. Детекция
            detections = (detector.track(frame, tracker=track_cfg["tracker"])
                          if track_cfg["enabled"] else detector.predict(frame))
            ppe_items = ppe_detector.predict(frame) if ppe_detector else []
            fs_items = fs_detector.predict(frame) if fs_detector else []

            # 2. Аналитика -> кандидаты в события
            found = zone_monitor.update(detections, w, h, now)
            if presence:
                found += presence.update(detections, w, h)
            ppe_statuses = {}
            if ppe_monitor:
                ppe_events, ppe_statuses = ppe_monitor.update(detections, ppe_items, w, h, now)
                found += ppe_events
            if fs_monitor:
                found += fs_monitor.update(fs_items, w, h, now, video_time=source.position_sec)

            # 3. Отрисовка
            draw_zones(frame, {z.name: to_pixels(z.polygon, w, h) for z in zones}, zone_monitor.occupied)
            draw_detections(frame, detections)
            draw_points(frame, [bottom_center(d) for d in detections])
            draw_ppe_items(frame, ppe_items)
            for index, status in ppe_statuses.items():
                if status.checked:
                    draw_ppe_status(frame, detections[index], status.helmet, status.vest,
                                    status.helmet_violation or status.vest_violation)
            draw_fire_smoke(frame, fs_items, fire_cls, smoke_cls)

            # 4. События: snapshot - кадр с разметкой, на котором событие подтвердилось
            for item in found:
                event = engine.from_analytics(item, frame)
                track = f" #{event.track_id}" if event.track_id is not None else ""
                zone = event.details.get("zone")
                banner_text = f"{event.event_type}: {item.class_name}{track}" + (f" in {zone}" if zone else "")
                banner_until = now + BANNER_SECONDS

            fps = fps_meter.tick()
            if system_monitor:
                system_monitor.maybe_log(fps, now)
            counts = Counter(d.class_name for d in detections)
            draw_info(frame, [
                f"FPS: {fps:.1f}  device: {detector.device}",
                "  ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "no objects",
                f"events: {engine.count}",
            ])
            if now < banner_until:
                draw_banner(frame, banner_text)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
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
        logger.info("Завершение работы, событий за сеанс: %d", engine.count)


if __name__ == "__main__":
    main()
