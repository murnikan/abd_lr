"""Тесты сборки набора E02: копии, камеры, ограничение числа снимков, классы."""
import numpy as np

from scripts.prepare_ppe2_dataset import camera_of, group_duplicates, hash_pair, is_close, pick_per_group
from scripts.prepare_ppe_dataset import remap_label_lines


def picture(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (64, 72, 3), dtype=np.uint8)


def test_camera_of():
    assert camera_of("192.168.2.22_43") == "192.168.2.22"
    assert camera_of("192.168.2.210_neg_10c_235") == "192.168.2.210"


def test_mirror_copy_goes_to_one_group():
    a, b = picture(1), picture(2)
    hashes = [hash_pair(a), hash_pair(a[:, ::-1]), hash_pair(b)]
    normal, mirrored = [h[0] for h in hashes], [h[1] for h in hashes]
    groups = sorted(group_duplicates(normal, mirrored, 5), key=len)
    assert groups == [[2], [0, 1]]


def test_is_close_finds_mirror_only_when_near():
    a, b = picture(1), picture(2)
    n, m = hash_pair(a)
    assert is_close(hash_pair(a[:, ::-1])[0], [n], [m], 5) is True
    assert is_close(hash_pair(b)[0], [n], [m], 5) is False
    assert is_close(n, [], [], 5) is False


def test_pick_per_group_limit_and_repeatability():
    groups = {"cam1": [f"{i}.jpg" for i in range(10)], "cam2": ["a.jpg"]}
    first = pick_per_group(groups, 3, seed=42)
    assert len(first["cam1"]) == 3 and first["cam2"] == ["a.jpg"]
    assert first == pick_per_group(groups, 3, seed=42)


def test_sfchd_keeps_only_helmets():
    lines = ["1 0.5 0.5 0.1 0.1", "3 0.5 0.5 0.2 0.2", "4 0.1 0.1 0.1 0.1"]
    assert remap_label_lines(lines, {1: 0}) == ["0 0.5 0.5 0.1 0.1"]
