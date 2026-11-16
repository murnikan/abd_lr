from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "configuration.yaml"
# Необязательные правки для конкретной машины (например, пути к моделям RKNN на одноплатном
# компьютере). Файл не хранится в git и накладывается поверх configuration.yaml.
LOCAL_CONFIG_PATH = PROJECT_ROOT / "configs" / "local.yaml"


def merge_config(base: dict, extra: dict) -> dict:
    """Накладывает extra на base: вложенные разделы объединяются, остальные значения заменяются."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_config(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path = DEFAULT_CONFIG_PATH, local: str | Path | None = None) -> dict:
    """Читает YAML-конфигурацию и возвращает её как словарь.
    local - файл правок поверх основной конфигурации; по умолчанию configs/local.yaml,
    и только для основной конфигурации (для другого path правки не применяются)."""
    path = Path(path)
    if local is None and path == DEFAULT_CONFIG_PATH:
        local = LOCAL_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Файл конфигурации не найден: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Конфигурация пуста или имеет неверный формат: {path}")

    for section in ("video", "inference", "logging"):
        if section not in config:
            raise KeyError(f"В конфигурации нет обязательного раздела '{section}'")

    if local is not None and Path(local).is_file():
        with Path(local).open("r", encoding="utf-8") as f:
            extra = yaml.safe_load(f)
        if isinstance(extra, dict):
            merge_config(config, extra)

    return config
