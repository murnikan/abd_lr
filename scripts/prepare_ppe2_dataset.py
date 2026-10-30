"""Эксперимент E02: сборка набора из трёх источников, два класса - helmet и vest.

Запуск из корня проекта:  python -m scripts.prepare_ppe2_dataset
Параметры - раздел prepare_ppe2 файла configs/training.yaml.

Что берётся из источников:
- SH17 (datasets/ppe): каски и жилеты, разбиение E01 не меняется, поэтому test SH17
  остаётся тем же, что и у E01. Фото без СИЗ работают как негативные примеры.
- SHRJ (Kaggle): каски и сигнальные жилеты. Половина снимков - зеркальные копии, и они
  разбросаны по частям набора, поэтому из каждой группы копий остаётся один снимок,
  а разбиение делается заново. Снимки, похожие на val/test SH17, не берутся.
- SFCHD (два химзавода, камеры наблюдения): только каски. Класс safety_clothes - это
  рабочая форма, а не сигнальный жилет. Разбиение по камерам: фон у камеры постоянный,
  поэтому снимки одной камеры в разных частях набора дали бы утечку.

Результат: datasets/ppe2, configs/dataset_ppe2.yaml (test = test SH17),
configs/dataset_ppe2_new.yaml (test = новые источники), docs/dataset_stats_ppe2.md
"""
from __future__ import annotations

import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from scripts.prepare_ppe_dataset import (image_hash, load_training_config, read_resized,
                                         remap_label_lines, split_by_groups)
from src.config import PROJECT_ROOT

NAMES = ["helmet", "vest"]
OUT_SPLITS = {"train": "train", "val": "val", "test": "test_new"}   # test новых источников - отдельно


def camera_of(stem: str) -> str:
    """Камера SFCHD - начало имени файла: 192.168.2.22_43 -> 192.168.2.22."""
    return stem.split("_")[0]


def pack_hash(bits: np.ndarray) -> int:
    """64 бита хеша -> одно число, чтобы быстро считать расстояние Хэмминга."""
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def hash_pair(image: np.ndarray) -> tuple[int, int]:
    """Хеш снимка и его зеркального отражения."""
    return pack_hash(image_hash(image)), pack_hash(image_hash(image[:, ::-1]))


def group_duplicates(normal: list[int], mirrored: list[int], max_distance: int) -> list[list[int]]:
    """Группы почти одинаковых снимков (прямые и зеркальные копии), индексы по порядку."""
    a, b = np.array(normal, dtype=np.uint64), np.array(mirrored, dtype=np.uint64)
    parent = list(range(len(a)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(a)):
        near = (np.bitwise_count(a ^ a[i]) <= max_distance) | (np.bitwise_count(b ^ a[i]) <= max_distance)
        for j in np.where(near)[0]:
            parent[find(int(j))] = find(i)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(a)):
        groups[find(i)].append(i)
    return list(groups.values())


def is_close(value: int, normal: list[int], mirrored: list[int], max_distance: int) -> bool:
    """Есть ли среди хешей снимок, близкий к value (напрямую или зеркально)."""
    if not normal:
        return False
    v = np.uint64(value)
    return bool((np.bitwise_count(np.array(normal, dtype=np.uint64) ^ v) <= max_distance).any()
                or (np.bitwise_count(np.array(mirrored, dtype=np.uint64) ^ v) <= max_distance).any())


def pick_per_group(groups: dict[str, list[str]], limit: int, seed: int) -> dict[str, list[str]]:
    """Не больше limit снимков из группы: случайно, но воспроизводимо."""
    rng = random.Random(seed)
    return {k: sorted(rng.sample(sorted(v), limit)) if len(v) > limit else sorted(v)
            for k, v in groups.items()}


def read_labels(path: Path, id_map: dict[int, int]) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return remap_label_lines(lines, id_map)


def write_item(out: Path, split: str, name: str, lines: list[str], stats: Counter) -> None:
    (out / "labels" / split / f"{name}.txt").write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    source = name.split("_")[0]
    stats[(source, split, "images")] += 1
    for line in lines:
        stats[(source, split, NAMES[int(line.split()[0])])] += 1


def add_sh17(cfg: dict, out: Path, stats: Counter) -> tuple[list[int], list[int]]:
    """Копирует SH17 с разбиением E01. Возвращает хеши его val и test."""
    root = PROJECT_ROOT / cfg["sh17_dir"]
    id_map = {int(k): int(v) for k, v in cfg["sh17_class_map"].items()}
    normal, mirrored = [], []
    for split in ("train", "val", "test"):
        images = sorted((root / "images" / split).glob("*.jpg"))
        print(f"SH17 {split}: {len(images)} снимков", flush=True)
        for path in images:
            name = f"sh17_{path.stem}"
            shutil.copy2(path, out / "images" / split / f"{name}.jpg")
            write_item(out, split, name, read_labels(root / "labels" / split / f"{path.stem}.txt", id_map), stats)
            if split != "train":
                n, m = hash_pair(cv2.imread(str(path)))
                normal.append(n)
                mirrored.append(m)
    return normal, mirrored


def add_shrj(cfg: dict, out: Path, stats: Counter, sh17_n: list[int], sh17_m: list[int]) -> None:
    """Убирает копии, делит заново, не берёт снимки, похожие на val/test SH17."""
    root = PROJECT_ROOT / cfg["shrj_dir"]
    id_map = {int(k): int(v) for k, v in cfg["shrj_class_map"].items()}
    max_distance = int(cfg["duplicate_max_distance"])
    paths = sorted(p for part in ("train", "valid", "test") for p in (root / part / "images").glob("*.jpg"))
    print(f"SHRJ: считаю хеши {len(paths)} снимков", flush=True)
    normal, mirrored = zip(*(hash_pair(cv2.imread(str(p))) for p in paths))
    groups = group_duplicates(list(normal), list(mirrored), max_distance)
    kept = [g for g in groups if not any(is_close(normal[i], sh17_n, sh17_m, max_distance) for i in g)]
    print(f"SHRJ: групп копий {len(groups)}, близких к val/test SH17 {len(groups) - len(kept)}", flush=True)

    chosen = {paths[g[0]].name: paths[g[0]] for g in kept}     # один снимок из группы
    assignment = split_by_groups({n: [n] for n in chosen}, cfg["split"], int(cfg["seed"]))
    for file_name, path in chosen.items():
        split = OUT_SPLITS[assignment[file_name]]
        name = f"shrj_{path.stem}"
        shutil.copy2(path, out / "images" / split / f"{name}.jpg")
        write_item(out, split, name, read_labels(path.parent.parent / "labels" / f"{path.stem}.txt", id_map), stats)


def add_sfchd(cfg: dict, out: Path, stats: Counter) -> None:
    """Только каски, разбиение целыми камерами, не больше max_images_per_camera с камеры."""
    root = PROJECT_ROOT / cfg["sfchd_dir"]
    id_map = {int(k): int(v) for k, v in cfg["sfchd_class_map"].items()}
    cameras: dict[str, list[str]] = defaultdict(list)
    for path in (root / "images").glob("*.jpg"):
        cameras[camera_of(path.stem)].append(path.name)
    assignment = split_by_groups(cameras, cfg["split"], int(cfg["seed"]))
    picked = pick_per_group(cameras, int(cfg["max_images_per_camera"]), int(cfg["seed"]))
    names = [n for group in picked.values() for n in group]
    print(f"SFCHD: камер {len(cameras)}, берём {len(names)} снимков", flush=True)
    for k, file_name in enumerate(names, 1):
        path = root / "images" / file_name
        image = read_resized(path, int(cfg["max_image_side"]), None)
        if image is None:
            continue
        split = OUT_SPLITS[assignment[file_name]]
        name = f"sfchd_{path.stem}"
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        write_item(out, split, name, read_labels(root / "labels" / f"{path.stem}.txt", id_map), stats)
        if k % 1000 == 0:
            print(f"  обработано {k}/{len(names)}", flush=True)


def write_dataset_yaml(file_name: str, output_dir: str, test: str, comment: str) -> None:
    data = {"path": output_dir, "train": "images/train", "val": "images/val", "test": f"images/{test}",
            "names": dict(enumerate(NAMES))}
    with (PROJECT_ROOT / "configs" / file_name).open("w", encoding="utf-8") as f:
        f.write(f"# Создано scripts/prepare_ppe2_dataset.py - вручную не править. {comment}\n")
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def main() -> None:
    cfg = load_training_config()["prepare_ppe2"]
    out = PROJECT_ROOT / cfg["output_dir"]
    for key in ("sh17_dir", "shrj_dir", "sfchd_dir"):
        if not (PROJECT_ROOT / cfg[key]).is_dir():
            sys.exit(f"Не найдена папка {cfg[key]}. Проверьте prepare_ppe2.{key} в configs/training.yaml")
    if out.exists():
        sys.exit(f"Папка {out} уже существует. Удалите её вручную, чтобы собрать набор заново.")
    parts = ("train", "val", "test", "test_new")
    for part in parts:
        (out / "images" / part).mkdir(parents=True)
        (out / "labels" / part).mkdir(parents=True)

    stats: Counter = Counter()
    sh17_n, sh17_m = add_sh17(cfg, out, stats)
    add_shrj(cfg, out, stats, sh17_n, sh17_m)
    add_sfchd(cfg, out, stats)

    write_dataset_yaml("dataset_ppe2.yaml", cfg["output_dir"], "test", "test = test SH17, как у E01.")
    write_dataset_yaml("dataset_ppe2_new.yaml", cfg["output_dir"], "test_new", "test = SHRJ и SFCHD.")

    rows = ["| Источник | Часть | Изображений | helmet | vest |", "|---|---|---|---|---|"]
    for source in ("sh17", "shrj", "sfchd"):
        for part in parts:
            if stats[(source, part, "images")]:
                rows.append(f"| {source} | {part} | {stats[(source, part, 'images')]} | "
                            f"{stats[(source, part, 'helmet')]} | {stats[(source, part, 'vest')]} |")
    for part in parts:
        rows.append(f"| **всего** | {part} | {sum(stats[(s, part, 'images')] for s in ('sh17', 'shrj', 'sfchd'))} | "
                    f"{sum(stats[(s, part, 'helmet')] for s in ('sh17', 'shrj', 'sfchd'))} | "
                    f"{sum(stats[(s, part, 'vest')] for s in ('sh17', 'shrj', 'sfchd'))} |")
    report = "# Статистика набора E02 (создано scripts/prepare_ppe2_dataset.py)\n\n" + "\n".join(rows) + "\n"
    (PROJECT_ROOT / "docs" / "dataset_stats_ppe2.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print("Готово: configs/dataset_ppe2.yaml, configs/dataset_ppe2_new.yaml, docs/dataset_stats_ppe2.md")


if __name__ == "__main__":
    main()
