"""Испытания разлива моделью (класс spill одной модели) на тестовых видео.

Запуск из корня проекта:  python -m scripts.test_spill
Модель - inference.merged_model, ролики и пороги - раздел spill в configs/configuration.yaml.
Событие spill_detected - класс найден в N из последних M кадров (как у дыма и огня).
Результат - docs/spill_tests_model.md. Алгоритм «фон минус кадр» - scripts.spill_research.
"""
from __future__ import annotations

import sys

import cv2

from src.analytics.fire_smoke import FireSmokeMonitor
from src.config import PROJECT_ROOT, load_config
from src.inference.detector import Detector


def main() -> None:
    config = load_config()
    cfg = config["spill"]
    model = config["inference"].get("merged_model")
    if not model:
        sys.exit("Не задана inference.merged_model в configs/configuration.yaml")
    spill_cls = str(cfg.get("class_name", "spill")).lower()
    confidence = float(cfg["confidence"])
    detector = Detector(model, confidence=confidence, image_size=int(config["inference"]["image_size"]),
                        device=str(config["inference"]["device"]))
    detector.require_classes([spill_cls])

    rows = ["| Видео | Ожидается | Кадров с разливом | События (секунда видео) | Результат |",
            "|---|---|---|---|---|"]
    for item in cfg["test_videos"]:
        path = PROJECT_ROOT / item["path"]
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"Не удалось открыть {path}, пропускаю")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        monitor = FireSmokeMonitor(classes={spill_cls: "spill_detected"}, n=int(cfg["confirmation_n"]),
                                   m=int(cfg["confirmation_m"]),
                                   cooldown_sec=float(config["events"]["cooldown_sec"]),
                                   min_confidence={spill_cls: confidence}, min_area=float(cfg["min_area"]))
        print(f"Видео {path.name} ...")
        frames = hits = 0
        events = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frames / fps
            frames += 1
            h, w = frame.shape[:2]
            dets = detector.predict(frame)
            hits += any(d.class_name.lower() == spill_cls for d in dets)
            events += monitor.update(dets, w, h, now=t, video_time=t)
        cap.release()
        passed = bool(events) == (item["expected"] == "spill")
        events_text = ", ".join(f"{e.event_type} @ {e.video_time:.1f}" for e in events) or "нет"
        rows.append(f"| {path.name} | {item['expected']} | {hits}/{frames} | {events_text} | "
                    f"{'PASS' if passed else 'FAIL'} |")

    report = (
        "# Испытания разлива моделью\n\n"
        f"Модель: `{model}`, класс {spill_cls}, порог {confidence}, min_area {cfg['min_area']}, "
        f"подтверждение {cfg['confirmation_n']} из {cfg['confirmation_m']} кадров.\n\n"
        + "\n".join(rows) + "\n"
    )
    out = PROJECT_ROOT / "docs" / "spill_tests_model.md"
    out.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Сохранено в {out}")


if __name__ == "__main__":
    main()
