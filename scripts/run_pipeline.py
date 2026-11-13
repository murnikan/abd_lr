"""Основной конвейер:
видео -> модели + tracking -> аналитика (зоны, СИЗ, дым/огонь, присутствие)
-> Event Engine (event.json + snapshot) -> журналы, статус для API.

Запуск из корня проекта:  python -m scripts.run_pipeline
    --source data/videos/street.mp4   другой источник вместо video.source
    --once                            видеофайл один раз, без повтора (иначе - video.loop)
    --control runtime/control.json    команды окна запуска scripts.gui: пауза, повтор, стоп
Выход: Esc или q (в английской раскладке), либо закрыть окно.
"""
from __future__ import annotations

import argparse
import logging
import time
from collections import Counter

import cv2

from src.api.runtime import ControlWatcher, OverridesWatcher, write_status
from src.capture.video_capture import EndOfVideo, VideoSource
from src.config import load_config
from src.events.event_engine import EventEngine
from src.events.storage import EventStorage
from src.inference.detector import DetectorError
from src.inference.drawing import draw_banner, draw_info
from src.logging.setup import setup_logging
from src.monitoring.fps_meter import FPSMeter
from src.monitoring.system_monitor import SystemMonitor
from src.pipeline import Components, analyze, build, detect, draw, make_zone_monitor
from src.zones.zones import Zone

WINDOW_NAME = "Industrial Vision - pipeline"
BANNER_SECONDS = 3.0    # сколько секунд показывать плашку с последним событием
STATUS_EVERY_SEC = 1.0  # как часто обновлять runtime/status.json для API


def apply_overrides(c: Components, data: dict, events_cfg: dict) -> None:
    """Пороги и зоны, присланные через API (POST /config/thresholds, /config/zones)."""
    thresholds = data.get("thresholds", {})
    if "inference_confidence" in thresholds:
        c.detector.confidence = float(thresholds["inference_confidence"])
    if c.ppe_detector and "ppe_confidence" in thresholds:
        c.ppe_detector.confidence = float(thresholds["ppe_confidence"])
    if c.fs_monitor and c.fs_detector:
        for name, key in ((c.fire_cls, "fire_confidence"), (c.smoke_cls, "smoke_confidence")):
            if key in thresholds:
                c.fs_monitor.min_confidence[name] = float(thresholds[key])
        c.fs_detector.confidence = min(c.fs_monitor.min_confidence.values())
    if "zones" in data:
        c.zones = [Zone(name=name, polygon=z["polygon"], classes=z["classes"])
                   for name, z in data["zones"].items()]
        c.zone_monitor = make_zone_monitor(c.zones, events_cfg)


def status_dict(state: str, c: Components, source: VideoSource, config: dict, fps: float,
                engine: EventEngine, started: float, resources: dict) -> dict:
    """Содержимое runtime/status.json - его читает API (/status, /cameras)."""
    return {
        "pipeline": state,
        "camera_id": source.camera_id,
        "camera": ("connected" if source.is_connected
                   else "disconnected" if state == "stopped" else "reconnecting"),
        "source": str(source.source),
        "fps": round(fps, 1),
        "device": c.detector.device,
        "models": {"detector": config["inference"].get("merged_model") or config["inference"]["model"],
                   "ppe": config["ppe"]["model"] if c.ppe_detector else None,
                   "fire_smoke": config["fire_smoke"]["model"] if c.fs_detector else None},
        "thresholds": {"inference_confidence": c.detector.confidence,
                       "ppe_confidence": c.ppe_detector.confidence if c.ppe_detector else None,
                       **({f"{k}_confidence": v for k, v in c.fs_monitor.min_confidence.items()}
                          if c.fs_monitor else {})},
        "zones": [z.name for z in c.zones],
        "lines": ({ln.name: c.line_monitor.counts[ln.name] for ln in c.lines}
                  if c.line_monitor else {}),
        "events_session": engine.count,
        "uptime_sec": round(time.time() - started),
        "resources": resources,
        "updated_at": time.time(),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Основной конвейер Industrial Vision")
    parser.add_argument("--source", help="видеофайл, номер камеры или адрес потока вместо video.source")
    parser.add_argument("--once", action="store_true", help="видеофайл один раз, без повтора")
    parser.add_argument("--control", help="файл команд окна запуска (пауза, повтор, стоп)")
    return parser.parse_args(argv)


def should_quit(key: int) -> bool:
    """Esc, q или окно закрыто крестиком."""
    return (key & 0xFF) in (27, ord("q")) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config()
    setup_logging(config)
    logger = logging.getLogger("vision.app")
    video_cfg, track_cfg, storage_cfg = config["video"], config["tracking"], config["storage"]

    try:
        c = build(config)
    except DetectorError as exc:
        logger.critical("Модель не запущена: %s", exc)
        return

    storage = EventStorage(storage_cfg["root"], save_snapshot=bool(storage_cfg["save_snapshot"]),
                           retention_days=int(storage_cfg["retention_days"]))
    storage.cleanup()
    engine = EventEngine(video_cfg.get("camera_id", "cam_01"), storage)
    monitor_cfg = config["monitoring"]
    system_monitor = SystemMonitor(float(monitor_cfg["interval_seconds"])) if monitor_cfg["enabled"] else None
    source = VideoSource(
        source=args.source or video_cfg["source"], camera_id=video_cfg.get("camera_id", "cam_01"),
        reconnect_interval=float(video_cfg["reconnect_interval"]),
        reconnect_attempts=int(config["reliability"]["reconnect_attempts"]),
        read_timeout=float(video_cfg["read_timeout"]),
        on_event=engine.camera_event,   # camera_stream_lost / camera_stream_restored
        frame_step=int(video_cfg.get("frame_step", 1)),
        loop=bool(video_cfg.get("loop", True)) and not args.once,
    )
    control = ControlWatcher(args.control) if args.control else None
    logger.info("Запуск: зон %d, tracking %s, СИЗ %s, дым/огонь %s, person_detected %s, события -> %s",
                len(c.zones), track_cfg["enabled"], c.ppe_monitor is not None,
                c.fs_monitor is not None, c.presence is not None, storage.root)

    target_fps = float(video_cfg.get("target_fps", 0))
    fps_meter = FPSMeter(window=30)
    watcher = OverridesWatcher()
    banner_text, banner_until, fps = "", 0.0, 0.0
    started, last_status = time.time(), 0.0

    def publish(state: str) -> None:
        resources = system_monitor.last if system_monitor else {}
        write_status(status_dict(state, c, source, config, fps, engine, started, resources))

    try:
        source.open()
        # Видеофайл показывается с его родной частотой (12.5 FPS не ускоряется до 25, 60 FPS
        # не замедляется), камера - не чаще target_fps. При frame_step 3 на обработанный кадр
        # приходится 3 кадра видео, поэтому пауза между ними втрое длиннее.
        play_fps = source.file_fps or target_fps
        frame_interval = source.frame_step / play_fps if play_fps > 0 else 0.0
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)   # окно можно менять по размеру
        cv2.resizeWindow(WINDOW_NAME, 1280, 720)           # и оно влезает в экран целиком
        paused, shown = False, None
        while True:
            # 0. Команды окна запуска: пауза, повтор видео, стоп
            command = control.check() if control else None
            if command:
                paused = bool(command.get("paused", paused))
                source.loop = bool(command.get("loop", source.loop))
                if command.get("stop"):
                    logger.info("Остановлено из окна запуска")
                    break
            if paused:
                if shown is not None:
                    cv2.imshow(WINDOW_NAME, draw_banner(shown.copy(), "PAUSE"))
                if should_quit(cv2.waitKey(50)):
                    break
                continue

            loop_start = time.perf_counter()
            frame = source.read()
            h, w = frame.shape[:2]
            now = time.monotonic()

            # 1-2. Модели и аналитика
            detections, ppe_items, fs_items = detect(c, frame, track_cfg["enabled"], track_cfg["tracker"])
            found, ppe_statuses = analyze(c, detections, ppe_items, fs_items, w, h, now, source.position_sec)

            # 3. Отрисовка
            flashing = (c.line_monitor.flashing(now, float(config["events"].get("line_flash_sec", 0.5)))
                        if c.line_monitor else None)
            draw(c, frame, detections, ppe_items, fs_items, ppe_statuses, flashing)

            # 4. События: snapshot - кадр с разметкой, на котором событие подтвердилось
            for item in found:
                event = engine.from_analytics(item, frame)
                track = f" #{event.track_id}" if event.track_id is not None else ""
                zone, line = event.details.get("zone"), event.details.get("line")
                banner_text = f"{event.event_type}: {item.class_name}{track}"
                if zone:
                    banner_text += f" in {zone}"
                if line:
                    banner_text += f" {line} ({event.details['direction']})"
                banner_until = now + BANNER_SECONDS

            # 5. Мониторинг, статус для API, настройки из API
            fps = fps_meter.tick()
            if system_monitor:
                system_monitor.maybe_log(fps, now)
            if time.time() - last_status >= STATUS_EVERY_SEC:
                last_status = time.time()
                publish("running")
                overrides = watcher.check()
                if overrides:
                    apply_overrides(c, overrides, config["events"])
                    logger.info("Применены настройки из API: %s", overrides)

            counts = Counter(d.class_name for d in detections)
            draw_info(frame, [
                f"FPS: {fps:.1f}  device: {c.detector.device}",
                "  ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "no objects",
                f"events: {engine.count}",
            ])
            if now < banner_until:
                draw_banner(frame, banner_text)

            cv2.imshow(WINDOW_NAME, frame)
            shown = frame
            if should_quit(cv2.waitKey(1)):
                break
            elapsed = time.perf_counter() - loop_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    except EndOfVideo:
        logger.info("Видео закончилось, повтор выключен")
    except (RuntimeError, DetectorError) as exc:
        logger.critical("Работа остановлена: %s", exc)
    except KeyboardInterrupt:
        logger.info("Остановлено пользователем (Ctrl+C)")
    finally:
        source.close()
        publish("stopped")
        cv2.destroyAllWindows()
        logger.info("Завершение работы, событий за сеанс: %d", engine.count)


if __name__ == "__main__":
    main()
