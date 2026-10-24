"""Обмен данными между конвейером и API через файлы в папке runtime/.

Конвейер и API - разные процессы: если API упал или не запущен, конвейер
работает и сохраняет события дальше (T-19). Конвейер пишет status.json,
API его читает. API пишет overrides.json (новые пороги/зоны), конвейер
раз в секунду проверяет файл и применяет изменения без перезапуска.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from src.config import PROJECT_ROOT

RUNTIME_DIR = PROJECT_ROOT / "runtime"


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)   # замена одним действием: читатель не увидит недописанный файл


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_status(data: dict, runtime_dir: Path = RUNTIME_DIR) -> None:
    _write_json(runtime_dir / "status.json", data)


def read_status(runtime_dir: Path = RUNTIME_DIR) -> dict | None:
    return _read_json(runtime_dir / "status.json")


def write_overrides(data: dict, runtime_dir: Path = RUNTIME_DIR) -> None:
    current = read_overrides(runtime_dir) or {}
    current.update(data)
    _write_json(runtime_dir / "overrides.json", current)


def read_overrides(runtime_dir: Path = RUNTIME_DIR) -> dict | None:
    return _read_json(runtime_dir / "overrides.json")


class OverridesWatcher:
    """Конвейер: возвращает новые переопределения, только если файл изменился."""

    def __init__(self, runtime_dir: Path = RUNTIME_DIR):
        self.path = runtime_dir / "overrides.json"
        self.mtime = self.path.stat().st_mtime if self.path.exists() else 0.0

    def check(self) -> dict | None:
        if not self.path.exists():
            return None
        mtime = self.path.stat().st_mtime
        if mtime == self.mtime:
            return None
        self.mtime = mtime
        return _read_json(self.path)
