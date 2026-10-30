"""Скачивает стандартные веса моделей Ultralytics.

Запуск из корня проекта:  python -m scripts.download_model
Нужен один раз на каждом компьютере (веса не хранятся в Git):
  - inference.model (yolo26n.pt) - основной детектор людей и транспорта;
  - models/yolo26n-cls.pt - модель внешнего вида для трекера BoT-SORT с ReID
    (configs/botsort_reid.yaml).
"""
from __future__ import annotations

from ultralytics import YOLO

from src.config import load_config
from src.inference.detector import resolve_model_path

REID_MODEL = "models/yolo26n-cls.pt"


def download(model: str) -> None:
    path = resolve_model_path(model)
    if path.is_file():
        print(f"Веса уже есть: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю {path.name} в {path.parent} ...")
    YOLO(str(path))  # ultralytics сам скачивает официальные веса по имени файла
    print("Готово" if path.is_file() else "Не удалось скачать, проверьте имя модели")


def main() -> None:
    config = load_config()
    download(config["inference"]["model"])
    download(REID_MODEL)


if __name__ == "__main__":
    main()
