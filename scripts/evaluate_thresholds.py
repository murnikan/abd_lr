"""Этап 5: подбор порога confidence для одного класса (п. 10.5 методички).

Запуск из корня проекта:  python -m scripts.evaluate_thresholds
Детектор из inference.model прогоняется по размеченным изображениям (раздел
thresholds в configs/training.yaml). Для каждого порога считаются TP, FP, FN,
Precision, Recall и F1; таблица пишется в docs/thresholds_<класс>.md
"""
from __future__ import annotations

from pathlib import Path

import cv2
import yaml

from src.config import PROJECT_ROOT, load_config
from src.inference.detector import Detector

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 в пикселях


def iou(a: Box, b: Box) -> float:
    """Площадь пересечения / площадь объединения двух рамок."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(ground_truth: list[Box], predictions: list[tuple[float, Box]],
          iou_threshold: float) -> tuple[int, int, int]:
    """Сопоставление предсказаний с разметкой на одном изображении.
    Предсказания идут от самого уверенного; каждое берёт лучшую ещё свободную
    рамку разметки с IoU >= порога (TP), иначе это FP. Несопоставленная
    разметка - FN. Возвращает (TP, FP, FN)."""
    used = [False] * len(ground_truth)
    tp = fp = 0
    for _, pred in sorted(predictions, key=lambda p: p[0], reverse=True):
        best_i, best_iou = -1, iou_threshold
        for i, gt in enumerate(ground_truth):
            if not used[i]:
                value = iou(pred, gt)
                if value >= best_iou:
                    best_i, best_iou = i, value
        if best_i >= 0:
            used[best_i] = True
            tp += 1
        else:
            fp += 1
    return tp, fp, used.count(False)


def read_ground_truth(label_path: Path, class_id: int, w: int, h: int) -> list[Box]:
    boxes = []
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5 and int(parts[0]) == class_id:
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def main() -> None:
    config = load_config()
    with (PROJECT_ROOT / "configs" / "training.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["thresholds"]
    with (PROJECT_ROOT / cfg["data"]).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)

    class_name = cfg["class_name"]
    gt_class_id = next(i for i, n in data["names"].items() if n == class_name)
    thresholds = sorted(float(t) for t in cfg["values"])
    image_dir = PROJECT_ROOT / data["path"] / "images" / cfg["split"]
    label_dir = PROJECT_ROOT / data["path"] / "labels" / cfg["split"]

    inf = config["inference"]
    model_path = cfg.get("model") or inf["model"]
    # Прогоняем один раз с самым низким порогом, остальные пороги - фильтрацией
    detector = Detector(model_path, confidence=thresholds[0], iou=float(inf["iou_threshold"]),
                        image_size=int(inf["image_size"]), device=str(inf["device"]))

    totals = {t: [0, 0, 0] for t in thresholds}
    images = sorted(image_dir.glob("*.jpg"))
    for k, img_path in enumerate(images, 1):
        frame = cv2.imread(str(img_path))
        h, w = frame.shape[:2]
        gt = read_ground_truth(label_dir / f"{img_path.stem}.txt", gt_class_id, w, h)
        preds = [(d.confidence, (d.x1, d.y1, d.x2, d.y2))
                 for d in detector.predict(frame) if d.class_name == class_name]
        for t in thresholds:
            tp, fp, fn = match(gt, [p for p in preds if p[0] >= t], float(cfg["iou"]))
            totals[t][0] += tp
            totals[t][1] += fp
            totals[t][2] += fn
        if k % 200 == 0:
            print(f"  обработано {k}/{len(images)}")

    rows = ["| Порог | TP | FP | FN | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|"]
    best_t, best_f1 = thresholds[0], -1.0
    for t in thresholds:
        tp, fp, fn = totals[t]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if f1 > best_f1:
            best_t, best_f1 = t, f1
        rows.append(f"| {t:.2f} | {tp} | {fp} | {fn} | {p:.3f} | {r:.3f} | {f1:.3f} |")

    report = (
        f"# Подбор порога confidence: класс {class_name}\n\n"
        f"Модель: `{model_path}`, данные: `{data['path']}/{cfg['split']}` ({len(images)} изображений), "
        f"совпадение при IoU >= {cfg['iou']}\n\n" + "\n".join(rows)
        + f"\n\nМаксимальный F1 = {best_f1:.3f} при пороге {best_t:.2f}\n"
    )
    out = PROJECT_ROOT / "docs" / f"thresholds_{class_name}.md"
    out.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Сохранено в {out}")


if __name__ == "__main__":
    main()
