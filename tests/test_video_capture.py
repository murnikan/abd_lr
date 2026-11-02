"""Тесты модуля capture без настоящей камеры: используется поддельный источник."""
import logging
import time

import numpy as np
import pytest

from src.capture.video_capture import VideoSource, parse_source
from src.config import PROJECT_ROOT
from src.monitoring.fps_meter import FPSMeter


class FakeCapture:
    """Имитирует cv2.VideoCapture: отдаёт frames кадров, потом "обрыв"."""

    def __init__(self, opened: bool = True, frames: int = 1000):
        self.opened = opened
        self.frames_left = frames
        self.index = 0              # номер следующего кадра, он же записан в пиксели кадра

    def isOpened(self):
        return self.opened

    def grab(self):
        if self.frames_left > 0:
            self.frames_left -= 1
            self.index += 1
            return True
        return False

    def read(self):
        if self.frames_left > 0:
            self.frames_left -= 1
            self.index += 1
            return True, np.full((10, 10, 3), self.index - 1, dtype=np.uint8)
        return False, None

    def release(self):
        pass


class FakeSource(VideoSource):
    """VideoSource, который вместо камеры берёт заранее заданные FakeCapture."""

    def __init__(self, captures, **kwargs):
        super().__init__("rtsp://fake", reconnect_interval=0, **kwargs)
        self.captures = list(captures)

    def _create_capture(self):
        return self.captures.pop(0)


def test_parse_source():
    assert parse_source("0") == 0
    assert parse_source(1) == 1
    assert parse_source("rtsp://cam/stream") == "rtsp://cam/stream"
    assert parse_source("data/v.mp4") == str(PROJECT_ROOT / "data" / "v.mp4")


def test_stream_lost_and_restored(caplog):
    # 1-е подключение: 3 кадра и обрыв; 2-е подключение не открылось; 3-е работает
    source = FakeSource(
        [FakeCapture(frames=3), FakeCapture(opened=False), FakeCapture()],
        reconnect_attempts=5,
    )
    with caplog.at_level(logging.INFO, logger="vision.camera"):
        for _ in range(6):
            assert source.read() is not None
    assert "camera_stream_lost" in caplog.text
    assert "camera_stream_restored" in caplog.text
    assert source.is_connected


def test_frame_step_returns_every_third_frame():
    source = FakeSource([FakeCapture(frames=10)], frame_step=3)
    assert [int(source.read()[0, 0, 0]) for _ in range(3)] == [2, 5, 8]


def test_frame_step_survives_stream_end():
    """Поток оборвался посреди пропуска кадров - переподключение, кадры идут дальше."""
    source = FakeSource([FakeCapture(frames=4), FakeCapture()], frame_step=3, reconnect_attempts=2)
    assert int(source.read()[0, 0, 0]) == 2
    assert source.read() is not None      # 4-й кадр пропущен, 5-го нет -> переподключение
    assert source.is_connected


def test_file_fps_only_for_files():
    """У потока своей частоты для показа нет - кадры приходят в реальном времени."""
    source = FakeSource([FakeCapture()])
    source.read()
    assert source.file_fps is None


def test_source_unavailable_raises():
    source = FakeSource([FakeCapture(opened=False)] * 4, reconnect_attempts=3)
    with pytest.raises(RuntimeError):
        source.read()


def test_missing_file_raises():
    source = VideoSource("data/videos/no_such_file.mp4",
                         reconnect_interval=0, reconnect_attempts=2)
    with pytest.raises(RuntimeError):
        source.open()


def test_fps_meter():
    meter = FPSMeter(window=30)
    assert meter.tick() == 0.0   # по одной отметке FPS не посчитать
    time.sleep(0.05)
    fps = meter.tick()            # 1 кадр за ~0.05 с -> около 20 FPS
    assert 5 < fps < 25
