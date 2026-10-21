from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "configuration.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Читает YAML-конфигурацию и возвращает её как словарь."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл конфигурации не найден: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Конфигурация пуста или имеет неверный формат: {path}")

    for section in ("video", "inference", "logging"):
        if section not in config:
            raise KeyError(f"В конфигурации нет обязательного раздела '{section}'")

    return config
