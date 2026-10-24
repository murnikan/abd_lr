"""Тесты исследовательского детектора разлива."""
import numpy as np

from src.analytics.spill import SpillDetector

H, W = 120, 160


def floor() -> np.ndarray:
    frame = np.full((H, W, 3), 140, dtype=np.uint8)
    frame[::8, :] = 120                     # «плитка», чтобы фон не был идеально ровным
    return frame


def run(frames) -> list[float]:
    detector = SpillDetector(background_frames=10, diff_threshold=30, min_area=0.005, persist_frames=20)
    return [detector.update(f)[1] for f in frames]


def test_stain_that_stays_is_detected():
    stain = floor()
    stain[60:90, 60:110] = 40                # тёмное пятно 30x50 px
    areas = run([floor()] * 10 + [stain] * 40)
    assert max(areas) > 0.005


def test_passing_person_is_not_a_spill():
    frames = [floor()] * 10
    for x in range(0, 140, 10):              # тёмный «человек» проходит за 14 кадров
        f = floor()
        f[20:100, x:x + 20] = 30
        frames.append(f)
    assert max(run(frames)) < 0.005
