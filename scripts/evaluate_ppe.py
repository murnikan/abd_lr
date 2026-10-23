"""Этап 6: точность контроля СИЗ на test (цель методички - не менее 70 %).

Запуск из корня проекта:  python -m scripts.evaluate_ppe

Для каждого размеченного человека на test проверяется правило «каска в верхней
части рамки» и «жилет на туловище» дважды: по эталонной разметке и по
детекциям PPE-модели. Рамки людей берутся из разметки, чтобы оценивалась
именно проверка СИЗ, а не детектор людей. Нарушение (нет каски / нет жилета)
считается положительным классом: TP - нарушение найдено верно, FP - ложное
нарушение, FN - пропущенное нарушение, TN - верно подтверждённое наличие СИЗ.
"""
from __future__ import annotations

import cv2
import yaml

from src.analytics.ppe import has_item, helmet_area, vest_area
from src.config import PROJECT_ROOT, load_config
from src.inference.detector import Detector

# Пороги высоты человека в пикселях изображений test (длинная сторона 640 px)
MIN_HEIGHTS = [0, 60, 120, 200]


def read_boxes(label_path, names: dict[int, str], w: int, h: int) -> dict[str, list]:
    boxes: dict[str, list] = {n: [] for n in names.values()}
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cx, cy, bw, bh = (float(v) for v in parts[1:])
            boxes[names[int(parts[0])]].append(
                ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def scores(c: dict[str, int]) -> tuple[float, float, float, float]:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return accuracy, precision, recall, f1


def balanced_scores(c: dict[str, int]) -> tuple[float, float]:
    """Specificity - доля людей С СИЗ, у которых СИЗ найдено (не поднята ложная тревога).
    Balanced accuracy - среднее Recall нарушений и Specificity. При сильном
    дисбалансе (почти все без каски) обычный Accuracy завышен: правило
    «всегда нарушение» уже дало бы ~95 %, а Balanced accuracy - только 50 %."""
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return specificity, (recall + specificity) / 2


def main() -> None:
    config = load_config()
    ppe_cfg = config["ppe"]
    with (PROJECT_ROOT / "configs" / "dataset.yaml").open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = {int(k): v for k, v in data["names"].items()}
    image_dir = PROJECT_ROOT / data["path"] / "images" / "test"
    label_dir = PROJECT_ROOT / data["path"] / "labels" / "test"
    helmet_cls, vest_cls = ppe_cfg["helmet_class"], ppe_cfg["vest_class"]
    region = float(ppe_cfg["helmet_region"])

    detector = Detector(ppe_cfg["model"], confidence=float(ppe_cfg["confidence_threshold"]),
                        image_size=int(config["inference"]["image_size"]),
                        device=str(config["inference"]["device"]))

    counts = {(item, mh): {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
              for item in ("helmet", "vest") for mh in MIN_HEIGHTS}
    images = sorted(image_dir.glob("*.jpg"))
    for k, img_path in enumerate(images, 1):
        frame = cv2.imread(str(img_path))
        h, w = frame.shape[:2]
        gt = read_boxes(label_dir / f"{img_path.stem}.txt", names, w, h)
        preds = detector.predict(frame)
        pred_helmets = [(d.x1, d.y1, d.x2, d.y2) for d in preds if d.class_name == helmet_cls]
        pred_vests = [(d.x1, d.y1, d.x2, d.y2) for d in preds if d.class_name == vest_cls]

        for person in gt["person"]:
            height = person[3] - person[1]
            checks = {
                "helmet": (has_item(helmet_area(person, region), gt[helmet_cls]),
                           has_item(helmet_area(person, region), pred_helmets)),
                "vest": (has_item(vest_area(person), gt[vest_cls]),
                         has_item(vest_area(person), pred_vests)),
            }
            for item, (gt_has, pred_has) in checks.items():
                for mh in MIN_HEIGHTS:
                    if height < mh:
                        continue
                    c = counts[(item, mh)]
                    if not gt_has and not pred_has:
                        c["tp"] += 1      # нарушение есть и найдено
                    elif gt_has and not pred_has:
                        c["fp"] += 1      # ложное нарушение
                    elif not gt_has and pred_has:
                        c["fn"] += 1      # пропущенное нарушение
                    else:
                        c["tn"] += 1      # СИЗ есть и найдено
        if k % 200 == 0:
            print(f"  обработано {k}/{len(images)}")

    rows = ["| СИЗ | Мин. высота, px | Людей | Нарушений в разметке | С СИЗ в разметке | TP | FP | FN | TN "
            "| Accuracy | Precision | Recall | F1 | Specificity | Balanced accuracy |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for item in ("helmet", "vest"):
        for mh in MIN_HEIGHTS:
            c = counts[(item, mh)]
            acc, p, r, f1 = scores(c)
            spec, bal = balanced_scores(c)
            total = sum(c.values())
            rows.append(f"| {item} | {mh} | {total} | {c['tp'] + c['fn']} | {c['tn'] + c['fp']} | {c['tp']} | "
                        f"{c['fp']} | {c['fn']} | {c['tn']} | {acc:.3f} | {p:.3f} | {r:.3f} | {f1:.3f} | "
                        f"{spec:.3f} | {bal:.3f} |")

    report = (
        "# Точность контроля СИЗ на test\n\n"
        f"Модель: `{ppe_cfg['model']}`, порог confidence {ppe_cfg['confidence_threshold']}, "
        f"каска ищется в верхних {region:.0%} рамки человека, жилет - на 15-80 % высоты.\n"
        "Рамки людей - из разметки; положительный класс - нарушение (нет СИЗ).\n"
        "Высота в пикселях изображений test (длинная сторона 640 px).\n"
        "Specificity - доля людей с СИЗ, у которых СИЗ найдено; Balanced accuracy - среднее "
        "Recall и Specificity (не завышается дисбалансом классов).\n\n"
        + "\n".join(rows) + "\n"
    )
    out = PROJECT_ROOT / "docs" / "ppe_metrics.md"
    out.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Сохранено в {out}")


if __name__ == "__main__":
    main()
