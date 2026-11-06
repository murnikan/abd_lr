"""Тесты управления из окна запуска: повтор видео, файл команд, аргументы, режим фото."""
import cv2
import numpy as np
import pytest

from scripts.run_photo import photo_config, read_image
from scripts.run_pipeline import parse_args
from src.api.runtime import ControlWatcher, write_control
from src.capture.video_capture import EndOfVideo, VideoSource
from src.config import load_config


def make_video(path, frames: int = 5) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i * 40, dtype=np.uint8))
    writer.release()


def test_video_once_ends_and_loop_restarts(tmp_path):
    video = tmp_path / "clip.avi"
    make_video(video)
    once = VideoSource(str(video), reconnect_interval=0, reconnect_attempts=1, loop=False)
    for _ in range(5):
        once.read()
    with pytest.raises(EndOfVideo):
        once.read()

    looped = VideoSource(str(video), reconnect_interval=0, reconnect_attempts=1)
    for _ in range(12):                      # больше 5 кадров - видео начинается сначала
        assert looped.read() is not None


def test_control_watcher_reads_only_changes(tmp_path):
    path = tmp_path / "control.json"
    watcher = ControlWatcher(path)
    assert watcher.check() is None           # файла ещё нет
    write_control({"paused": True, "loop": False}, path)
    assert watcher.check() == {"paused": True, "loop": False}
    assert watcher.check() is None           # не изменился
    write_control({"stop": True}, path)
    assert watcher.check() == {"paused": True, "loop": False, "stop": True}


def test_pipeline_args():
    args = parse_args(["--source", "data/videos/street.mp4", "--once"])
    assert args.source == "data/videos/street.mp4" and args.once and args.control is None
    assert parse_args([]).source is None


def test_photo_config_confirms_on_one_frame():
    config = load_config()
    cfg = photo_config(config)
    for section in ("ppe", "fire_smoke", "events"):
        assert cfg[section]["confirmation_n"] == cfg[section]["confirmation_m"] == 1
    assert cfg["zones"]["enabled"] is False and cfg["events"]["person_detected"] is False
    assert config["ppe"]["confirmation_n"] != 1 or config["ppe"]["confirmation_m"] != 1   # оригинал не тронут


def test_read_image_with_russian_path(tmp_path):
    path = tmp_path / "фото.jpg"
    cv2.imencode(".jpg", np.zeros((20, 30, 3), dtype=np.uint8))[1].tofile(str(path))
    assert read_image(path).shape == (20, 30, 3)
    assert read_image(tmp_path / "нет.jpg") is None
