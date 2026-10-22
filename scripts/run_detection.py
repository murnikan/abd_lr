"""Этап 3: видеопоток + baseline-детектор людей и транспорта.

Запуск из корня проекта:  python -m scripts.run_detection
Выход: Esc или q (в английской раскладке), либо закрыть окно.
"""
from __future__ import annotations

import logging
import time
from collections import Counter

import cv2

from src.capture.video_capture import VideoSource
from src.config import load_config
from src.inference.detector import Detector, DetectorError
from src.inference.drawing import draw_detections, draw_info
from src.logging.setup import setup_logging
from src.monitoring.fps_meter import FPSMeter

WINDOW_NAME = "Industrial Vision - detection"
WARMUP_FRAMES = 10  # первые кадры медленные (загрузка CUDA), в среднее не берём


def main() -> None:
    config = load_config()
    setup_logging(config)
    logger = logging.getLogger("vision.app")

    video_cfg = config["video"]
    inf_cfg = config["inference"]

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

    # Для итоговой статистики конвейера (capture + detector + отрисовка)
    frame_index = 0
    total_pipeline_ms = 0.0
    total_inference_ms = 0.0
    measured_frames = 0

    logger.info("Запуск конвейера, источник: %s", source.source)
    try:
        source.open()
        while True:
            loop_start = time.perf_counter()

            frame = source.read()

            t0 = time.perf_counter()
            detections = detector.predict(frame)
            inference_ms = (time.perf_counter() - t0) * 1000

            counts = Counter(det.class_name for det in detections)
            draw_detections(frame, detections)

            pipeline_ms = (time.perf_counter() - loop_start) * 1000
            fps = fps_meter.tick()
            counts_text = "  ".join(f"{name}: {n}" for name, n in sorted(counts.items()))
            draw_info(frame, [
                f"FPS: {fps:.1f}  device: {detector.device}",
                f"inference: {inference_ms:.1f} ms  pipeline: {pipeline_ms:.1f} ms",
                counts_text or "no objects",
            ])

            frame_index += 1
            if frame_index > WARMUP_FRAMES:
                total_pipeline_ms += pipeline_ms
                total_inference_ms += inference_ms
                measured_frames += 1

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
        if measured_frames > 0:
            avg_pipeline = total_pipeline_ms / measured_frames
            logger.info(
                "Итог: кадров %d, средний инференс %.1f мс, средний конвейер %.1f мс "
                "(до %.1f FPS без ограничения target_fps)",
                measured_frames, total_inference_ms / measured_frames,
                avg_pipeline, 1000 / avg_pipeline if avg_pipeline > 0 else 0,
            )
        logger.info("Завершение работы")


if __name__ == "__main__":
    main()
