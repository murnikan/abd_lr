"""Этап 4: оценка обученной модели на test (данные, которые модель не видела).

Запуск из корня проекта:  python -m scripts.evaluate
Считает Precision, Recall, F1, mAP@0.5 и mAP@0.5:0.95 по каждому классу
и записывает таблицу в docs/metrics_<experiment>.md
"""
from __future__ import annotations

import sys

from ultralytics import YOLO

from scripts.train import load_train_config
from src.config import PROJECT_ROOT
from src.inference.detector import resolve_device


def f1_score(precision: float, recall: float) -> float:
    """F1 = 2 * P * R / (P + R) - баланс точности и полноты."""
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def main() -> None:
    cfg = load_train_config()
    experiment = str(cfg["experiment"])
    weights = PROJECT_ROOT / "models" / f"ppe_{experiment}.pt"
    if not weights.is_file():
        sys.exit(f"Нет весов {weights}. Сначала обучите модель: python -m scripts.train")

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(PROJECT_ROOT / cfg["data"]),
        split="test",
        imgsz=int(cfg["image_size"]),
        batch=int(cfg["batch"]),
        device=resolve_device(cfg["device"]),
        project=str(PROJECT_ROOT / cfg["project"]),
        name=f"{experiment}_test",
        exist_ok=True,
        plots=True,
    )

    box = metrics.box
    rows = ["| Класс | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |",
            "|---|---|---|---|---|---|"]
    for i, class_id in enumerate(box.ap_class_index):
        p, r = float(box.p[i]), float(box.r[i])
        rows.append(f"| {model.names[int(class_id)]} | {p:.3f} | {r:.3f} | {f1_score(p, r):.3f} | "
                    f"{float(box.ap50[i]):.3f} | {float(box.ap[i]):.3f} |")
    rows.append(f"| **все классы** | {box.mp:.3f} | {box.mr:.3f} | {f1_score(box.mp, box.mr):.3f} | "
                f"{box.map50:.3f} | {box.map:.3f} |")

    speed = metrics.speed
    report = (
        f"# Метрики эксперимента {experiment} на test\n\n"
        f"Веса: `models/ppe_{experiment}.pt`, imgsz={cfg['image_size']}\n\n"
        + "\n".join(rows)
        + "\n\nPrecision и Recall посчитаны ultralytics в точке порога confidence, где F1 максимален. "
          "Сравнение порогов 0.3 / 0.5 / 0.7 выполняется на этапе 5.\n\n"
        + f"Скорость на изображение: preprocess {speed['preprocess']:.1f} мс, "
          f"inference {speed['inference']:.1f} мс, postprocess {speed['postprocess']:.1f} мс\n"
    )
    out = PROJECT_ROOT / "docs" / f"metrics_{experiment}.md"
    out.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Сохранено в {out}")


if __name__ == "__main__":
    main()
