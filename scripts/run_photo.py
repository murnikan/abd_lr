"""Проверка одного фото: те же модели, что в конвейере, но решение по одному кадру.

Запуск из корня проекта:  python -m scripts.run_photo путь/к/фото.jpg
Выход: любая клавиша или закрыть окно.

Отличия от видео:
- подтверждение N из M невозможно (кадр один), поэтому нарушение СИЗ, дым и огонь
  засчитываются сразу (N = M = 1);
- зоны, линии и person_detected не проверяются: они размечены под кадр камеры
  из configs/zones.yaml и к чужому фото не относятся;
- tracking не нужен.
Найденные нарушения сохраняются как обычные события (camera_id "photo") со снимком,
кадр с разметкой - в runtime/photos/<имя>_result.jpg.
"""
from __future__ import annotations

import copy
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.config import PROJECT_ROOT, load_config
from src.events.event_engine import EventEngine
from src.events.storage import EventStorage
from src.inference.detector import DetectorError
from src.inference.drawing import draw_info
from src.logging.setup import setup_logging
from src.pipeline import analyze, build, detect, draw

WINDOW_NAME = "Industrial Vision - photo"
OUT_DIR = PROJECT_ROOT / "runtime" / "photos"


def photo_config(config: dict) -> dict:
    """Копия конфигурации для одного кадра: подтверждение 1 из 1, без зон и линий."""
    cfg = copy.deepcopy(config)
    for section in ("ppe", "fire_smoke", "events"):
        cfg[section]["confirmation_n"] = cfg[section]["confirmation_m"] = 1
    cfg["zones"]["enabled"] = False
    cfg["events"]["person_detected"] = False
    cfg["tracking"]["appearance"] = {"enabled": False}
    return cfg


def read_image(path: Path) -> np.ndarray | None:
    """cv2.imread не открывает пути с русскими буквами на Windows - читаем байты сами."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Укажите фото: python -m scripts.run_photo путь/к/фото.jpg")
    path = Path(sys.argv[1])
    frame = read_image(path)
    if frame is None:
        sys.exit(f"Не удалось открыть фото: {path}")

    config = photo_config(load_config())
    setup_logging(config)
    try:
        c = build(config)
    except DetectorError as exc:
        sys.exit(f"Модель не запущена: {exc}")

    h, w = frame.shape[:2]
    detections, ppe_items, fs_items = detect(c, frame, tracking=False, tracker="")
    # номер вместо track_id: иначе все люди фото считались бы одним объектом
    detections = [replace(d, track_id=i) for i, d in enumerate(detections, 1)]
    found, ppe_statuses = analyze(c, detections, ppe_items, fs_items, w, h, time.monotonic(), None)
    draw(c, frame, detections, ppe_items, fs_items, ppe_statuses)

    people = [d for d in detections if d.class_name == "person"]
    checked = [s for s in ppe_statuses.values() if s.checked]
    lines = [
        f"people: {len(people)}, PPE checked: {len(checked)}",
        f"no helmet: {sum(not s.helmet for s in checked)}  no vest: {sum(not s.vest for s in checked)}",
        # по событиям, а не по рамкам: у событий уже учтены пороги fire/smoke и площадь
        "fire/smoke: " + (", ".join(sorted({e.class_name for e in found
                                             if e.event_type in ("fire_detected", "smoke_detected")}))
                          or "no"),
    ]
    draw_info(frame, lines)

    storage_cfg = config["storage"]
    storage = EventStorage(storage_cfg["root"], save_snapshot=bool(storage_cfg["save_snapshot"]),
                           retention_days=int(storage_cfg["retention_days"]))
    engine = EventEngine("photo", storage)
    for item in found:
        engine.from_analytics(item, frame)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{path.stem}_result.jpg"
    cv2.imencode(".jpg", frame)[1].tofile(str(out))   # tofile - тоже ради русских букв в пути
    print("\n".join(lines))
    print(f"Людей меньше {config['ppe']['min_person_height']} px или у края кадра СИЗ не проверяются.")
    print(f"Событий сохранено: {engine.count}. Кадр с разметкой: {out}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    scale = min(1280 / w, 720 / h, 1.0)                # большое фото уменьшается под экран
    cv2.resizeWindow(WINDOW_NAME, int(w * scale), int(h * scale))
    cv2.imshow(WINDOW_NAME, frame)
    while cv2.waitKey(100) == -1:
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
