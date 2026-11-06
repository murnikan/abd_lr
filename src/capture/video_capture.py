from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from src.config import PROJECT_ROOT

logger = logging.getLogger("vision.camera")


def parse_source(source: str | int) -> str | int:
    """Приводит источник из конфига к виду, который понимает OpenCV.

    "0", "1" ...           -> 0, 1 ... (номер USB/веб-камеры)
    "rtsp://...", "http://..." -> без изменений (сетевой поток)
    "data/videos/a.mp4"    -> абсолютный путь от корня проекта
    """
    if isinstance(source, int):
        return source
    text = str(source).strip()
    if text.isdigit():
        return int(text)
    if "://" in text:
        return text
    path = Path(text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path)


class EndOfVideo(Exception):
    """Видеофайл закончился, а повтор выключен (loop=False)."""


class VideoSource:
    """Источник кадров: видеофайл, USB-камера или RTSP-поток.

    При потере потока пишет ошибку в журнал камеры и пытается
    переподключиться reconnect_attempts раз с паузой reconnect_interval.
    Видеофайл по окончании начинается сначала (loop=True) или read() бросает EndOfVideo.
    frame_step > 1 - обрабатывается только каждый frame_step-й кадр (быстрее на слабом железе).
    """

    def __init__(
        self,
        source: str | int,
        camera_id: str = "cam_01",
        reconnect_interval: float = 5.0,
        reconnect_attempts: int = 10,
        read_timeout: float = 10.0,
        on_event: Callable[[str], None] | None = None,
        frame_step: int = 1,
        loop: bool = True,
    ):
        self.source = parse_source(source)
        self.loop = loop    # можно менять на ходу (окно запуска)
        # отдаётся каждый frame_step-й кадр, остальные пропускаются без декодирования
        self.frame_step = max(1, int(frame_step))
        # Вызывается с "camera_stream_lost" / "camera_stream_restored" (для Event Engine)
        self.on_event = on_event
        self.camera_id = camera_id
        self.reconnect_interval = reconnect_interval
        self.reconnect_attempts = reconnect_attempts
        self.read_timeout = read_timeout
        self.cap: cv2.VideoCapture | None = None
        self.is_connected = False
        self.frames_since_open = 0

    @property
    def is_network(self) -> bool:
        return isinstance(self.source, str) and "://" in self.source

    @property
    def is_file(self) -> bool:
        return isinstance(self.source, str) and not self.is_network

    def _create_capture(self) -> cv2.VideoCapture:
        """Создаёт объект OpenCV. Для сетевого потока задаём таймауты,
        чтобы программа не висела бесконечно на недоступной камере."""
        if self.is_network:
            timeout_ms = int(self.read_timeout * 1000)
            return cv2.VideoCapture(
                self.source,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms,
                ],
            )
        return cv2.VideoCapture(self.source)

    def _notify(self, event_type: str) -> None:
        if self.on_event is not None:
            self.on_event(event_type)

    def _release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _try_open(self) -> bool:
        """Одна попытка открыть источник. True - успешно."""
        self._release()
        if self.is_file and not Path(self.source).is_file():
            logger.error("[%s] файл не найден: %s", self.camera_id, self.source)
            return False
        self.cap = self._create_capture()
        if not self.cap.isOpened():
            logger.error("[%s] не удалось открыть источник: %s", self.camera_id, self.source)
            self._release()
            return False
        self.frames_since_open = 0
        return True

    def open(self) -> None:
        """Открывает источник; при неудаче переходит к переподключению."""
        if self._try_open():
            self.is_connected = True
            logger.info("[%s] источник открыт: %s", self.camera_id, self.source)
        else:
            self._notify("camera_stream_lost")
            self._reconnect()

    def _reconnect(self) -> None:
        """Повторные попытки подключения. Если все неудачны - RuntimeError."""
        self.is_connected = False
        for attempt in range(1, self.reconnect_attempts + 1):
            logger.warning(
                "[%s] попытка переподключения %d/%d через %.1f с",
                self.camera_id, attempt, self.reconnect_attempts, self.reconnect_interval,
            )
            time.sleep(self.reconnect_interval)
            if self._try_open():
                self.is_connected = True
                logger.info("[%s] camera_stream_restored: поток восстановлен", self.camera_id)
                self._notify("camera_stream_restored")
                return
        raise RuntimeError(
            f"[{self.camera_id}] источник недоступен после "
            f"{self.reconnect_attempts} попыток: {self.source}"
        )

    def read(self) -> np.ndarray:
        """Возвращает следующий кадр (BGR). Сам восстанавливает поток при сбое."""
        if self.cap is None:
            self.open()

        for _ in range(self.frame_step - 1):
            if not self.cap.grab():     # конец файла или обрыв - разберётся read() ниже
                break
            self.frames_since_open += 1

        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.frames_since_open += 1
            return frame

        # Обычный конец видеофайла - это не ошибка: начинаем сначала или заканчиваем
        if self.is_file and self.frames_since_open > 0 and Path(self.source).is_file():
            if not self.loop:
                logger.info("[%s] конец видеофайла, повтор выключен", self.camera_id)
                raise EndOfVideo(str(self.source))
            logger.info("[%s] конец видеофайла, воспроизведение сначала", self.camera_id)
            if self._try_open():
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    self.frames_since_open += 1
                    return frame

        # Иначе поток потерян
        logger.error("[%s] camera_stream_lost: не удалось получить кадр", self.camera_id)
        self._notify("camera_stream_lost")
        self._reconnect()
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"[{self.camera_id}] нет кадров после переподключения")
        self.frames_since_open += 1
        return frame

    @property
    def file_fps(self) -> float | None:
        """Родная частота кадров видеофайла (для показа с обычной скоростью).
        Для камеры и сетевого потока - None: кадры и так приходят в реальном времени."""
        if not self.is_file or self.cap is None:
            return None
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return fps if fps > 0 else None

    @property
    def position_sec(self) -> float | None:
        """Время текущего кадра от начала видеофайла, в секундах.
        Для камеры и сетевого потока - None. Нужно для замера задержки события."""
        if not self.is_file or self.cap is None:
            return None
        return self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    def close(self) -> None:
        self._release()
        self.is_connected = False
        logger.info("[%s] источник закрыт", self.camera_id)
