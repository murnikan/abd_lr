"""Этап 4: дообучение (fine-tuning) предобученной YOLO на наборе PPE.

Запуск из корня проекта:  python -m scripts.train
Параметры - в разделе train файла configs/training.yaml.
Одна модель вместо трёх:  python -m scripts.train merged  (раздел train_merged)
Результат: графики и веса в runs/ppe/<experiment>/, лучшие веса копируются
в models/ppe_<experiment>.pt
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

from src.config import PROJECT_ROOT
from src.inference.detector import resolve_device, resolve_model_path


def load_train_config(section: str = "train") -> dict:
    with (PROJECT_ROOT / "configs" / "training.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)[section]


def main() -> None:
    cfg = load_train_config("train_merged" if sys.argv[1:] == ["merged"] else "train")
    experiment = str(cfg["experiment"])
    base_model = resolve_model_path(cfg["base_model"])
    data_yaml = PROJECT_ROOT / cfg["data"]
    project_dir = PROJECT_ROOT / cfg["project"]

    if not base_model.is_file():
        sys.exit(f"Нет предобученных весов {base_model}. Запустите: python -m scripts.download_model")
    with data_yaml.open(encoding="utf-8") as f:
        dataset_root = PROJECT_ROOT / yaml.safe_load(f)["path"]
    if not (dataset_root / "images" / "train").is_dir():
        sys.exit(f"Набор не подготовлен ({dataset_root}). Запустите: python -m scripts.prepare_ppe_dataset")
    if (project_dir / experiment).exists():
        sys.exit(f"Эксперимент {experiment} уже есть в {project_dir}. "
                 f"Поменяйте train.experiment в configs/training.yaml (например, на E02)")

    device = resolve_device(cfg["device"])
    print(f"Эксперимент {experiment}: {base_model.name} -> {data_yaml.name}, устройство {device}")

    model = YOLO(str(base_model))
    model.train(
        data=str(data_yaml),
        epochs=int(cfg["epochs"]),
        imgsz=int(cfg["image_size"]),
        batch=int(cfg["batch"]),
        workers=int(cfg["workers"]),
        patience=int(cfg["patience"]),
        warmup_epochs=float(cfg.get("warmup_epochs", 3.0)),   # 3.0 - как по умолчанию в ultralytics
        device=device,
        project=str(project_dir),
        name=experiment,
        seed=0,
        plots=True,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    target = PROJECT_ROOT / "models" / cfg.get("weights_name", f"ppe_{experiment}.pt")
    shutil.copy2(best, target)
    print(f"\nГотово. Графики: {save_dir}")
    print(f"Лучшие веса скопированы в {target}")
    print("Дальше: python -m scripts.evaluate")


if __name__ == "__main__":
    main()
