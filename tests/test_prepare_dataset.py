"""Тесты подготовки набора: перенумерация классов, разбиение по группам, дубликаты."""
import cv2
import numpy as np

from scripts.evaluate import f1_score
from scripts.prepare_ppe_dataset import (
    find_cross_split_duplicates,
    image_hash,
    remap_label_lines,
    split_by_groups,
)

FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def test_remap_keeps_only_needed_classes():
    lines = ["0 0.1 0.2 0.3 0.4", "9 0.5 0.5 0.1 0.1", "16 0.5 0.5 0.2 0.2", "битая строка"]
    result = remap_label_lines(lines, {0: 0, 10: 1, 16: 2, 12: 3})
    assert result == ["0 0.1 0.2 0.3 0.4", "2 0.5 0.5 0.2 0.2"]


def test_group_never_split_between_parts():
    groups = {f"photographer_{g}": [f"{g}_{i}.jpg" for i in range(g % 5 + 1)] for g in range(40)}
    assignment = split_by_groups(groups, FRACTIONS, seed=42)
    for files in groups.values():
        assert len({assignment[f] for f in files}) == 1  # вся группа в одной части


def test_split_fractions_are_close():
    groups = {f"g{i}": [f"{i}.jpg"] for i in range(200)}
    assignment = split_by_groups(groups, FRACTIONS, seed=1)
    train_share = list(assignment.values()).count("train") / 200
    assert abs(train_share - 0.70) < 0.03


def make_image() -> np.ndarray:
    y, x = np.mgrid[0:480, 0:640]
    return np.dstack([(x * 0.3 + y * 0.1) % 255, np.sin(x / 40) * 100 + 120, (y * 0.4) % 255]).astype(np.uint8)


def test_resized_copy_is_duplicate_but_flip_is_not():
    img = make_image()
    hashes = np.array([image_hash(img), image_hash(cv2.resize(img, (320, 240))), image_hash(cv2.flip(img, 1))])
    duplicates = find_cross_split_duplicates(hashes, ["train", "test", "val"], max_distance=5)
    assert duplicates == {1}


def test_f1_score():
    assert f1_score(0.5, 0.5) == 0.5
    assert f1_score(0.0, 0.0) == 0.0
