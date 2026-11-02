"""Эксперимент: устойчивость tracking до и после гистерезиса, возврат ID по гистограмме,
ByteTrack против BoT-SORT с ReID.

Запуск из корня проекта:
    python -m scripts.count_tracks                          (видео из video.source)
    python -m scripts.count_tracks data/videos/street_washing.mp4 data/videos/worker-zone-detection.mp4
    python -m scripts.count_tracks --step=1 data/videos/street.mp4   (шаг кадров вместо video.frame_step)

Каждый вариант прогоняет видео целиком без окна, с нуля (новый трекер).
Чем меньше уникальных ID и обрывков при том же числе людей в ролике, тем реже
трекер теряет объект. Номера треков считаются после гистерезиса (только показанные
треки, по порядку). Для BoT-SORT нужна модель models/yolo26n-cls.pt:
python -m scripts.download_model. Покрытие - доля кадров, на которых трек был виден, за
время его жизни (100 % - рамка ни разу не пропадала). Результат - docs/tracking_tests.md,
при шаге кадров больше 1 - docs/tracking_tests_step<шаг>.md
"""
from __future__ import annotations

import sys
import time

import cv2
import yaml

from src.config import PROJECT_ROOT, load_config
from src.inference.detector import Detector
from src.tracking.appearance import make_appearance

VEHICLES = {"bicycle", "car", "motorcycle", "bus", "truck"}
SHORT_TRACK = 10        # трек короче 10 кадров считаем обрывком
KEEP = 0.1              # порог, на котором держится подтверждённый трек
# Сколько людей в ролике на самом деле (посчитано вручную; вышел из кадра и вернулся - два)
REAL_PEOPLE = {"street_washing.mp4": "11-12", "worker-zone-detection.mp4": "6",
               "people-detection.mp4": "7", "street.mp4": "23"}

# (название, keep_confidence, базовый конфиг трекера, что в нём поменять, возврат ID по гистограмме)
VARIANTS = [
    ("до: ByteTrack по умолчанию, без гистерезиса", None, "configs/bytetrack.yaml",
     {"track_buffer": 30, "track_high_thresh": 0.25, "new_track_thresh": 0.25}, False),
    ("ByteTrack + гистерезис (configs/bytetrack.yaml)", KEEP, "configs/bytetrack.yaml", {}, False),
    ("ByteTrack + гистерезис + гистограмма (tracking.appearance)", KEEP, "configs/bytetrack.yaml", {}, True),
    ("BoT-SORT + ReID + гистерезис (configs/botsort_reid.yaml)", KEEP, "configs/botsort_reid.yaml", {}, False),
]


def make_tracker_yaml(base_file: str, changes: dict, index: int) -> str:
    """Копия конфига трекера с изменёнными параметрами в папке runtime/."""
    base = yaml.safe_load((PROJECT_ROOT / base_file).read_text(encoding="utf-8"))
    base.update(changes)
    path = PROJECT_ROOT / "runtime" / f"tracker_variant{index}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(base, allow_unicode=True), encoding="utf-8")
    return str(path)


def run_variant(video, config: dict, keep, tracker: str, use_appearance: bool, step: int = 1) -> dict:
    inf = config["inference"]
    # параметры гистограммы - из tracking.appearance, включается только в своём варианте
    appearance = (make_appearance({**config["tracking"]["appearance"], "enabled": True}, step)
                  if use_appearance else None)
    detector = Detector(inf["model"], confidence=float(inf["confidence_threshold"]),
                        iou=float(inf["iou_threshold"]), image_size=int(inf["image_size"]),
                        device=str(inf["device"]), classes=inf.get("classes"), keep_confidence=keep,
                        appearance=appearance)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Не удалось открыть видео: {video}")
    tracks: dict[int, dict] = {}    # track_id -> класс, первый и последний кадр, сколько кадров виден
    frames = person_frames = vehicle_frames = 0
    total_ms = 0.0
    while True:
        for _ in range(step - 1):           # пропуск кадров, как video.frame_step в конвейере
            cap.grab()
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        start = time.perf_counter()
        detections = detector.track(frame, tracker=tracker)
        total_ms += (time.perf_counter() - start) * 1000
        names = {d.class_name for d in detections}
        if "person" in names:
            person_frames += 1
        if names & VEHICLES:
            vehicle_frames += 1
        for d in detections:
            if d.track_id is None:
                continue
            t = tracks.setdefault(d.track_id, {"cls": d.class_name, "first": frames, "seen": 0})
            t["last"] = frames
            t["seen"] += 1
    cap.release()

    people = [t for t in tracks.values() if t["cls"] == "person"]
    vehicles = [t for t in tracks.values() if t["cls"] in VEHICLES]
    life = sum(t["last"] - t["first"] + 1 for t in tracks.values())
    return {
        "frames": frames,
        "person_ids": len(people),
        "vehicle_ids": len(vehicles),
        "short": sum(t["seen"] < SHORT_TRACK for t in tracks.values()),
        "coverage": 100 * sum(t["seen"] for t in tracks.values()) / life if life else 0.0,
        "person_frames": person_frames,
        "vehicle_frames": vehicle_frames,
        "ms": total_ms / frames if frames else 0.0,
        "reused": detector.hysteresis.reused if detector.hysteresis else 0,
    }


def main() -> None:
    config = load_config()
    args = sys.argv[1:]
    step = int(config["video"].get("frame_step", 1))
    if args and args[0].startswith("--step="):
        step = max(1, int(args.pop(0).split("=")[1]))
    videos = args or [config["video"]["source"]]
    lines = ["# Испытания tracking: гистерезис, ByteTrack и BoT-SORT с ReID", "",
             f"Модель {config['inference']['model']}, порог {config['inference']['confidence_threshold']}, "
             f"гистерезис держит подтверждённый трек от {KEEP}, обрывок - трек короче {SHORT_TRACK} кадров.",
             f"Обрабатывается каждый {step}-й кадр видео; кадры в таблице - обработанные.", ""]
    for video in videos:
        path = PROJECT_ROOT / video
        lines += [f"## {path.name}", "",
                  "| Вариант | ID людей | ID транспорта | Обрывков | Покрытие треков | "
                  "Кадров с людьми | Кадров с транспортом | Возвратов ID | мс/кадр |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for index, (title, keep, base_file, changes, use_appearance) in enumerate(VARIANTS):
            print(f"{path.name}: {title} ...")
            tracker = make_tracker_yaml(base_file, changes, index)
            r = run_variant(path, config, keep, tracker, use_appearance, step)
            lines.append(f"| {title} | {r['person_ids']} | {r['vehicle_ids']} | {r['short']} | "
                         f"{r['coverage']:.1f} % | {r['person_frames']}/{r['frames']} | "
                         f"{r['vehicle_frames']}/{r['frames']} | {r['reused']} | {r['ms']:.1f} |")
        lines += ["", f"Реальное число людей в ролике: {REAL_PEOPLE.get(path.name, '___ (посчитать вручную)')}", ""]

    text = "\n".join(lines)
    # замер на каждом кадре не перезаписывается замером с пропуском кадров
    out = PROJECT_ROOT / "docs" / ("tracking_tests.md" if step == 1 else f"tracking_tests_step{step}.md")
    out.write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\nСохранено: {out}")


if __name__ == "__main__":
    main()
