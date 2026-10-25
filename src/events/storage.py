from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from src.config import PROJECT_ROOT

logger = logging.getLogger("vision.app")


class EventStorage:
    """Локальное хранилище событий (п. 13.4):
    events/ГГГГ/ММ/ДД/<event_id>/event.json и snapshot.jpg"""

    def __init__(self, root: str | Path = "events", save_snapshot: bool = True,
                 retention_days: int = 30):
        root = Path(root)
        self.root = root if root.is_absolute() else PROJECT_ROOT / root
        self.save_snapshot = save_snapshot
        self.retention_days = retention_days
        self.root.mkdir(parents=True, exist_ok=True)

    def event_dir(self, event) -> Path:
        day = datetime.fromisoformat(event.timestamp)
        return self.root / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}" / event.event_id

    def save(self, event, frame: np.ndarray | None) -> None:
        folder = self.event_dir(event)
        folder.mkdir(parents=True, exist_ok=True)
        if frame is not None and self.save_snapshot:
            snapshot = folder / "snapshot.jpg"
            cv2.imwrite(str(snapshot), frame)
            event.snapshot = snapshot.relative_to(PROJECT_ROOT).as_posix() \
                if snapshot.is_relative_to(PROJECT_ROOT) else str(snapshot)
        with (folder / "event.json").open("w", encoding="utf-8") as f:
            json.dump(event.to_dict(), f, ensure_ascii=False, indent=2)

    def load_all(self) -> list[dict]:
        """Все сохранённые события, новые первыми (для API, этап 9)."""
        events = []
        for path in self.root.glob("*/*/*/*/event.json"):
            try:
                with path.open(encoding="utf-8") as f:
                    events.append(json.load(f))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Не удалось прочитать %s: %s", path, exc)
        return sorted(events, key=lambda e: e["timestamp"], reverse=True)

    def get(self, event_id: str) -> dict | None:
        for path in self.root.glob(f"*/*/*/{event_id}/event.json"):
            with path.open(encoding="utf-8") as f:
                return json.load(f)
        return None

    def cleanup(self, now: datetime | None = None) -> int:
        """Удаляет папки дней старше retention_days. Возвращает число удалённых дней."""
        now = now or datetime.now(timezone.utc)
        limit = (now - timedelta(days=self.retention_days)).date()
        removed = 0
        for day_dir in self.root.glob("*/*/*"):
            try:
                day = datetime.strptime("/".join(day_dir.parts[-3:]), "%Y/%m/%d").date()
            except ValueError:
                continue
            if day < limit:
                shutil.rmtree(day_dir)
                removed += 1
        if removed:
            logger.info("Удалено старых дней событий: %d (хранение %d дн.)", removed, self.retention_days)
        return removed
