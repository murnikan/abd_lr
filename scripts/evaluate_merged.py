"""Сравнение одной модели (merged) со старыми отдельными моделями на test.

Запуск из корня проекта:  python -m scripts.evaluate_merged
Параметры - раздел train_merged в configs/training.yaml и раздел набора из его поля
prepare (по умолчанию prepare_merged).

Берутся те же test-снимки, что попали в datasets/merged (SH17 для каски и жилета,
пожары для огня и дыма), и только ручная разметка - без авторазметки учителей.
Для каждого источника собираются два одинаковых набора: с номерами классов
объединённой модели и с номерами старой модели. Обе модели проверяются ultralytics
на одних и тех же снимках и рамках, поэтому цифры можно сравнивать напрямую.

Люди и транспорт не сравниваются: ручной разметки для них нет, только разметка yolo26n.

Результат: docs/metrics_merged_<experiment>.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

from scripts.evaluate import f1_score
from scripts.prepare_merged_dataset import (label_path_for, link_or_copy, load_merged_config, pick_images,
                                            read_gt)
from scripts.train import load_train_config
from src.config import PROJECT_ROOT
from src.inference.detector import resolve_device, resolve_model_path


def old_model_for(gt_names: set[str], teachers: list[dict]) -> str | None:
    """Старая модель источника - учитель, который размечал те же классы.
    None - такой модели нет (новый класс, например spill): сравнивать не с чем."""
    for t in teachers:
        if gt_names <= set(t["conf"]):
            return t["model"]
    return None


def build_eval_set(folder: Path, images: list[Path], gt: dict[int, str], names: list[str]) -> Path:
    """Набор test: снимки (жёсткие ссылки) + ручная разметка с номерами классов из names.
    Возвращает путь к yaml набора."""
    (folder / "images" / "test").mkdir(parents=True, exist_ok=True)
    (folder / "labels" / "test").mkdir(parents=True, exist_ok=True)
    for image in images:
        link_or_copy(image, folder / "images" / "test" / f"{image.stem}{image.suffix.lower()}")
        lines = read_gt(label_path_for(image), gt, names)
        (folder / "labels" / "test" / f"{image.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    data = folder / "data.yaml"
    # train ultralytics требует в любом yaml, здесь он не используется
    data.write_text(yaml.safe_dump({"path": str(folder), "train": "images/test", "val": "images/test",
                                    "test": "images/test",
                                    "names": dict(enumerate(names))}, allow_unicode=True), encoding="utf-8")
    return data


def per_class(model: YOLO, data: Path, cfg: dict, run_name: str) -> tuple[dict[str, tuple], float]:
    """Метрики по классам: имя -> (P, R, F1, mAP50, mAP50-95); и время сети на снимок, мс."""
    m = model.val(data=str(data), split="test", imgsz=int(cfg["image_size"]), batch=int(cfg["batch"]),
                  device=resolve_device(cfg["device"]), project=str(PROJECT_ROOT / cfg["project"]),
                  name=run_name, exist_ok=True, plots=False, verbose=False)
    out = {}
    for i, class_id in enumerate(m.box.ap_class_index):
        p, r = float(m.box.p[i]), float(m.box.r[i])
        out[str(model.names[int(class_id)]).lower()] = (p, r, f1_score(p, r), float(m.box.ap50[i]),
                                                        float(m.box.ap[i]))
    return out, float(m.speed["inference"])


def main() -> None:
    cfg = load_train_config("train_merged")
    prep = load_merged_config(str(cfg.get("prepare", "prepare_merged")))
    experiment = str(cfg["experiment"])
    names: list[str] = list(prep["names"])
    weights = PROJECT_ROOT / "models" / str(cfg.get("weights_name", f"merged_{experiment}.pt"))
    if not weights.is_file():
        sys.exit(f"Нет весов {weights}. Сначала обучите: python -m scripts.train merged")
    merged = YOLO(str(weights))
    eval_dir = PROJECT_ROOT / str(cfg.get("eval_dir", "datasets/merged_eval"))

    rows = ["| Источник | Класс | Модель | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |",
            "|---|---|---|---|---|---|---|---|"]
    speeds = []
    for source in prep["sources"]:
        gt = {int(k): str(v) for k, v in (source.get("gt") or {}).items()}
        images = pick_images(source, int(prep["seed"]))["test"]
        if not gt or not images:
            continue
        old_path = old_model_for(set(gt.values()), prep["teachers"])
        print(f"{source['name']}: {len(images)} снимков, "
              f"{Path(old_path).name if old_path else 'старой модели нет'} против {weights.name}")

        new_data = build_eval_set(eval_dir / source["name"] / "merged", images, gt, names)
        new_res, new_speed = per_class(merged, new_data, cfg, f"{experiment}_eval_{source['name']}")
        compared = [(weights.name, new_res)]
        if old_path:
            old = YOLO(str(resolve_model_path(old_path)))
            old_names = [str(old.names[i]).lower() for i in range(len(old.names))]
            old_data = build_eval_set(eval_dir / source["name"] / "old", images, gt, old_names)
            old_res, old_speed = per_class(old, old_data, cfg, f"{experiment}_eval_{source['name']}_old")
            speeds.append((Path(old_path).name, old_speed))
            compared.insert(0, (Path(old_path).name, old_res))
        speeds.append((f"{weights.name} на {source['name']}", new_speed))

        for cls in gt.values():
            for label, res in compared:
                if cls in res:
                    p, r, f1, ap50, ap = res[cls]
                    rows.append(f"| {source['name']} | {cls} | {label} | {p:.3f} | {r:.3f} | {f1:.3f} | "
                                f"{ap50:.3f} | {ap:.3f} |")

    report = (
        f"# Одна модель {experiment} против отдельных моделей на test\n\n"
        f"Веса: `models/{weights.name}`, imgsz={cfg['image_size']}. Снимки и рамки одни и те же, "
        "только ручная разметка источников.\n\n"
        + "\n".join(rows)
        + "\n\nPrecision и Recall - в точке порога, где F1 максимален (как в scripts.evaluate).\n\n"
          "Люди и транспорт не сравниваются: ручной разметки для них в наборе нет.\n\n"
          "Время сети на снимок (ultralytics, inference):\n\n"
        + "\n".join(f"- {name}: {ms:.1f} мс" for name, ms in speeds) + "\n"
    )
    out = PROJECT_ROOT / "docs" / f"metrics_merged_{experiment}.md"
    out.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Сохранено в {out}")


if __name__ == "__main__":
    main()
