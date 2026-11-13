"""Этап 7: испытания дыма и огня на тестовых видео (T-10...T-13) и задержка события.

Запуск из корня проекта:  python -m scripts.test_fire_smoke
Список роликов - fire_smoke.test_videos в configs/configuration.yaml.
Видео прогоняется без окна, кадр за кадром; время считается по номеру кадра
и FPS файла (п. 12.4). Результат - таблица в docs/fire_smoke_tests.md
(с inference.merged_model - объединённая модель, отчёт docs/fire_smoke_tests_merged.md)
"""
from __future__ import annotations

import cv2

from src.analytics.fire_smoke import FireSmokeMonitor
from src.config import PROJECT_ROOT, load_config
from src.inference.detector import Detector

EXPECTED_EVENT = {"fire": "fire_detected", "smoke": "smoke_detected"}


def run_video(path, detector: Detector, monitor: FireSmokeMonitor,
              fire_cls: str, smoke_cls: str) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Не удалось открыть видео: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = fire_frames = smoke_frames = 0
    events = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frames / fps          # секунда видео
        frames += 1
        h, w = frame.shape[:2]
        dets = detector.predict(frame)
        names = {d.class_name.lower() for d in dets}
        fire_frames += fire_cls in names
        smoke_frames += smoke_cls in names
        # время видео вместо реального: cooldown и задержка в секундах ролика
        events += monitor.update(dets, w, h, now=t, video_time=t)
    cap.release()
    return {"frames": frames, "fps": fps, "fire_frames": fire_frames,
            "smoke_frames": smoke_frames, "events": events}


def main() -> None:
    config = load_config()
    fs = config["fire_smoke"]
    fire_cls, smoke_cls = fs["fire_class"].lower(), fs["smoke_class"].lower()
    # одна модель вместо трёх (inference.merged_model) - проверяем её, иначе отдельную fire_smoke
    model = config["inference"].get("merged_model") or fs["model"]
    detector = Detector(model,
                        confidence=min(float(fs["fire_confidence"]), float(fs["smoke_confidence"])),
                        image_size=int(config["inference"]["image_size"]),
                        device=str(config["inference"]["device"]))
    detector.require_classes([fire_cls, smoke_cls])

    rows = ["| Видео | Ожидается | Кадров с огнём | Кадров с дымом | События (секунда видео) "
            "| Задержка, с | Результат |", "|---|---|---|---|---|---|---|"]
    for item in fs["test_videos"]:
        path = PROJECT_ROOT / item["path"]
        expected = item["expected"]
        # новый монитор на каждый ролик, чтобы ролики не влияли друг на друга
        monitor = FireSmokeMonitor(
            classes={fire_cls: "fire_detected", smoke_cls: "smoke_detected"},
            n=int(fs["confirmation_n"]), m=int(fs["confirmation_m"]),
            cooldown_sec=float(config["events"]["cooldown_sec"]),
            min_confidence={fire_cls: float(fs["fire_confidence"]),
                            smoke_cls: float(fs["smoke_confidence"])},
            min_area=float(fs["min_area"]),
        )
        print(f"Видео {path.name} ...")
        r = run_video(path, detector, monitor, fire_cls, smoke_cls)
        events_text = ", ".join(f"{e.event_type} @ {e.video_time:.1f}" for e in r["events"]) or "нет"
        types = [e.event_type for e in r["events"]]

        latency = "-"
        if expected == "none":
            passed = not types       # hard negative: устойчивого события быть не должно
        else:
            target = EXPECTED_EVENT[expected]
            passed = target in types
            if passed:
                first = next(e.video_time for e in r["events"] if e.event_type == target)
                latency = f"{first - float(item.get('visible_from', 0)):.1f}"
        rows.append(f"| {path.name} | {expected} | {r['fire_frames']}/{r['frames']} | "
                    f"{r['smoke_frames']}/{r['frames']} | {events_text} | {latency} | "
                    f"{'PASS' if passed else 'FAIL'} |")

    report = (
        "# Испытания дыма и огня\n\n"
        f"Модель: `{model}`, пороги: fire {fs['fire_confidence']}, smoke {fs['smoke_confidence']}, "
        f"min_area {fs['min_area']}, подтверждение {fs['confirmation_n']} из {fs['confirmation_m']} кадров.\n"
        "Задержка = секунда события минус секунда, с которой признак хорошо виден (visible_from). "
        "Hard negative (expected none) проходит, если событий нет.\n\n"
        + "\n".join(rows) + "\n"
    )
    # у объединённой модели свой отчёт, чтобы не затереть результаты отдельной
    suffix = "_merged" if config["inference"].get("merged_model") else ""
    out = PROJECT_ROOT / "docs" / f"fire_smoke_tests{suffix}.md"
    out.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Сохранено в {out}")


if __name__ == "__main__":
    main()
