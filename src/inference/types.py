from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Detection:
    """Одна найденная моделью рамка в нейтральном формате (не зависит от библиотеки)."""

    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    track_id: int | None = None  # номер объекта от трекера (None, если tracking выключен)
    mask: list[list[int]] | None = None  # контур маски [[x, y], ...] в пикселях - у моделей сегментации

    def to_dict(self) -> dict:
        return asdict(self)
