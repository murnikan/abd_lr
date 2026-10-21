from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from src.config import PROJECT_ROOT

# Отдельные журналы по методичке (п. 13.5).
# Всё, что пишут эти логгеры, дополнительно попадает в application.log и в консоль.
SEPARATE_LOGS = {
    "vision.camera": "camera.log",
    "vision.events": "ai_events.log",
    "vision.monitoring": "monitoring.log",
}

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def _file_handler(path, max_bytes: int, backup_count: int) -> RotatingFileHandler:
    handler = RotatingFileHandler(
        path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    return handler


def setup_logging(config: dict) -> None:
    """Настраивает журналы приложения по разделу logging из конфигурации."""
    log_cfg = config["logging"]
    log_dir = PROJECT_ROOT / log_cfg["directory"]
    log_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(log_cfg.get("max_bytes", 5_000_000))
    backup_count = int(log_cfg.get("backup_count", 5))

    # Главный логгер проекта: консоль + application.log
    main_logger = logging.getLogger("vision")
    main_logger.setLevel(log_cfg["level"])
    main_logger.handlers.clear()

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(LOG_FORMAT))
    main_logger.addHandler(console)
    main_logger.addHandler(
        _file_handler(log_dir / "application.log", max_bytes, backup_count)
    )

    # Дочерние логгеры: свой файл, а сообщения передаются и в главный логгер
    for name, filename in SEPARATE_LOGS.items():
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.addHandler(_file_handler(log_dir / filename, max_bytes, backup_count))
