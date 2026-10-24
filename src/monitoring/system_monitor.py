from __future__ import annotations

import logging
import shutil

import psutil

from src.config import PROJECT_ROOT

logger = logging.getLogger("vision.monitoring")

try:
    import pynvml  # пакет nvidia-ml-py: данные видеокарты NVIDIA
except ImportError:
    pynvml = None


class SystemMonitor:
    """Ресурсы системы (п. 14.7): CPU, RAM, диск, видеокарта (загрузка, память,
    температура) и FPS. Раз в interval_sec пишет строку в logs/monitoring.log."""

    def __init__(self, interval_sec: float = 5.0):
        self.interval_sec = interval_sec
        self.last_log = 0.0
        self.last: dict = {}
        self.gpu = None
        if pynvml is not None:
            try:
                pynvml.nvmlInit()
                self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception as exc:  # нет NVIDIA или драйвера - работаем без GPU-метрик
                logger.warning("Метрики видеокарты недоступны: %s", exc)
        psutil.cpu_percent(interval=None)  # первый вызов всегда 0, «прогреваем»

    def snapshot(self, fps: float) -> dict:
        memory = psutil.virtual_memory()
        disk = shutil.disk_usage(PROJECT_ROOT)
        data = {
            "fps": round(fps, 1),
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_percent": memory.percent,
            "ram_used_gb": round(memory.used / 1024 ** 3, 2),
            "disk_free_gb": round(disk.free / 1024 ** 3, 1),
        }
        if self.gpu is not None:
            try:
                data["gpu_util_percent"] = pynvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu
                data["gpu_mem_used_mb"] = pynvml.nvmlDeviceGetMemoryInfo(self.gpu).used // 1024 ** 2
                data["gpu_temp_c"] = pynvml.nvmlDeviceGetTemperature(self.gpu, pynvml.NVML_TEMPERATURE_GPU)
            except Exception as exc:
                logger.warning("Ошибка чтения метрик видеокарты: %s", exc)
        return data

    def maybe_log(self, fps: float, now: float) -> None:
        if now - self.last_log < self.interval_sec:
            return
        self.last_log = now
        self.last = self.snapshot(fps)
        logger.info(" ".join(f"{k}={v}" for k, v in self.last.items()))
