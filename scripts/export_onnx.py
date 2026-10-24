"""Этап 9: экспорт основного детектора в ONNX (п. 14.4).

Запуск из корня проекта:  python -m scripts.export_onnx
Перед первым запуском:    pip install onnx onnxslim onnxruntime
Результат: models/yolo26n.onnx рядом с исходными весами.
Экспорт выполняется на CPU: ONNX-файл не зависит от устройства, а для
запуска на CPU нужен обычный пакет onnxruntime.
"""
from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO

from src.config import load_config
from src.inference.detector import resolve_model_path


def main() -> None:
    config = load_config()
    weights = resolve_model_path(config["inference"]["model"])
    print(f"Экспорт {weights.name} в ONNX ...")
    onnx_path = Path(YOLO(str(weights)).export(format="onnx", imgsz=int(config["inference"]["image_size"]),
                                               device="cpu", simplify=True))
    print(f"Готово: {onnx_path} ({onnx_path.stat().st_size / 1024 ** 2:.1f} МБ, "
          f"исходный .pt - {weights.stat().st_size / 1024 ** 2:.1f} МБ)")


if __name__ == "__main__":
    main()
