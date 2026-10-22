"""Скачивает стандартные веса модели, указанные в inference.model.

Запуск из корня проекта:  python -m scripts.download_model
Нужен один раз на каждом компьютере (веса не хранятся в Git).
"""
from __future__ import annotations

from ultralytics import YOLO

from src.config import load_config
from src.inference.detector import resolve_model_path


def main() -> None:
    config = load_config()
    path = resolve_model_path(config["inference"]["model"])

    if path.is_file():
        print(f"Веса уже есть: {path}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю {path.name} в {path.parent} ...")
    YOLO(str(path))  # ultralytics сам скачивает официальные веса по имени файла
    print("Готово" if path.is_file() else "Не удалось скачать, проверьте имя модели")


if __name__ == "__main__":
    main()
