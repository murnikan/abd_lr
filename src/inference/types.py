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

    def to_dict(self) -> dict:
        return asdict(self)
