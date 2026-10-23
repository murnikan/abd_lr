from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.config import PROJECT_ROOT


@dataclass
class Zone:
    """Контролируемая зона: многоугольник в нормированных координатах [0..1]."""

    name: str
    polygon: list[list[float]]
    classes: list[str]  # какие классы объектов проверяются в этой зоне


def load_zones(path: str | Path) -> list[Zone]:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Файл зон не найден: {path}")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    zones = []
    for name, cfg in (data.get("zones") or {}).items():
        polygon = [[float(x), float(y)] for x, y in cfg["polygon"]]
        if len(polygon) < 3:
            raise ValueError(f"Зона '{name}': нужно минимум 3 точки")
        if not all(0 <= v <= 1 for point in polygon for v in point):
            raise ValueError(f"Зона '{name}': координаты должны быть в диапазоне 0..1")
        zones.append(Zone(name=name, polygon=polygon, classes=list(cfg["classes"])))
    return zones
