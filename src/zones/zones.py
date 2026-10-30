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


@dataclass
class Line:
    """Линия подсчёта: отрезок из двух точек в нормированных координатах [0..1]."""

    name: str
    points: list[list[float]]   # [начало, конец]: от порядка точек зависит, где "in", а где "out"
    classes: list[str]


def _read_zones_file(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Файл зон не найден: {path}")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_zones(path: str | Path) -> list[Zone]:
    data = _read_zones_file(path)

    zones = []
    for name, cfg in (data.get("zones") or {}).items():
        polygon = [[float(x), float(y)] for x, y in cfg["polygon"]]
        if len(polygon) < 3:
            raise ValueError(f"Зона '{name}': нужно минимум 3 точки")
        if not all(0 <= v <= 1 for point in polygon for v in point):
            raise ValueError(f"Зона '{name}': координаты должны быть в диапазоне 0..1")
        zones.append(Zone(name=name, polygon=polygon, classes=list(cfg["classes"])))
    return zones


def load_lines(path: str | Path) -> list[Line]:
    """Раздел lines того же файла configs/zones.yaml. Нет раздела - нет линий."""
    data = _read_zones_file(path)
    lines = []
    for name, cfg in (data.get("lines") or {}).items():
        points = [[float(x), float(y)] for x, y in cfg["points"]]
        if len(points) != 2:
            raise ValueError(f"Линия '{name}': нужно ровно 2 точки")
        if not all(0 <= v <= 1 for point in points for v in point):
            raise ValueError(f"Линия '{name}': координаты должны быть в диапазоне 0..1")
        if points[0] == points[1]:
            raise ValueError(f"Линия '{name}': точки совпадают")
        lines.append(Line(name=name, points=points, classes=list(cfg["classes"])))
    return lines
