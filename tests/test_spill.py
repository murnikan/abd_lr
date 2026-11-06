"""Тесты исследовательского детектора разлива."""
import cv2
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


def textured_floor() -> np.ndarray:
    """Пол из светлых и тёмных квадратов 8x8 - на краях квадратов сдвиг камеры хорошо заметен."""
    rng = np.random.default_rng(0)
    cells = rng.choice([50, 200], size=((H + 20) // 8 + 1, (W + 20) // 8 + 1)).astype(np.uint8)
    base = np.kron(cells, np.ones((8, 8), np.uint8))[:H + 20, :W + 20]
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)


def test_camera_shift_is_not_a_spill_with_align():
    big = textured_floor()
    still = [big[10:10 + H, 10:10 + W].copy()] * 10
    shifted = [big[14:14 + H, 6:6 + W].copy()] * 40          # камера сдвинулась на 4 px
    plain = SpillDetector(background_frames=10, diff_threshold=30, min_area=0.005, persist_frames=20)
    aligned = SpillDetector(background_frames=10, diff_threshold=30, min_area=0.005, persist_frames=20,
                            align=True)
    plain_areas = [plain.update(f)[1] for f in still + shifted]
    aligned_areas = [aligned.update(f)[1] for f in still + shifted]
    assert max(plain_areas) > 0.005                           # без подгонки - ложное «пятно»
    assert max(aligned_areas) < 0.005


def test_stain_is_detected_with_align():
    stain = floor()
    stain[60:90, 60:110] = 40
    detector = SpillDetector(background_frames=10, diff_threshold=30, min_area=0.005, persist_frames=20,
                             align=True)
    areas = [detector.update(f)[1] for f in [floor()] * 10 + [stain] * 40]
    assert max(areas) > 0.005


def test_edges_and_wall_are_ignored():
    big = textured_floor()
    still = [big[10:10 + H, 10:10 + W].copy()] * 10
    shifted = [big[11:11 + H, 10:10 + W].copy()] * 40         # дрожание на 1 px - только по краям
    stain_top = floor()
    stain_top[5:35, 60:110] = 40                               # «пятно» на стене, выше пола
    det = SpillDetector(background_frames=10, diff_threshold=30, min_area=0.005, persist_frames=20,
                        edge_threshold=80)
    assert max(det.update(f)[1] for f in still + shifted) < 0.005
    det = SpillDetector(background_frames=10, diff_threshold=30, min_area=0.005, persist_frames=20,
                        floor_from=0.4)
    assert max(det.update(f)[1] for f in [floor()] * 10 + [stain_top] * 40) < 0.005


def test_passing_person_is_not_a_spill():
    frames = [floor()] * 10
    for x in range(0, 140, 10):              # тёмный «человек» проходит за 14 кадров
        f = floor()
        f[20:100, x:x + 20] = 30
        frames.append(f)
    assert max(run(frames)) < 0.005
