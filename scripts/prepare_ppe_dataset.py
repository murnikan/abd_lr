"""Этап 4: подготовка набора данных PPE из SH17.

Что делает:
1. Оставляет 4 класса (person, helmet, vest, head) и перенумеровывает их.
2. Делит изображения на train/val/test ПО ФОТОГРАФАМ (photographer_id из meta-data),
   чтобы серии похожих снимков одного автора не попали в разные части (data leakage).
3. Уменьшает фото до max_image_side (модель всё равно учится на 640).
4. Ищет почти одинаковые изображения в разных частях и переносит их в train.
5. Пишет configs/dataset.yaml, datasets/ppe/split.csv и docs/dataset_stats.md.

Запуск из корня проекта:  python -m scripts.prepare_ppe_dataset
"""
from __future__ import annotations

import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.config import PROJECT_ROOT

SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_training_config() -> dict:
    with (PROJECT_ROOT / "configs" / "training.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def remap_label_lines(lines: list[str], id_map: dict[int, int]) -> list[str]:
    """Оставляет только нужные классы и меняет их номера. Координаты YOLO
    нормированы (0..1), поэтому при уменьшении фото они не меняются."""
    result = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        old_id = int(float(parts[0]))
        if old_id in id_map:
            result.append(" ".join([str(id_map[old_id])] + parts[1:]))
    return result


def split_by_groups(groups: dict[str, list[str]], fractions: dict[str, float],
                    seed: int) -> dict[str, str]:
    """Распределяет ЦЕЛЫЕ группы (фотографов) по частям так, чтобы число
    изображений было близко к нужным долям. Возвращает {имя_файла: часть}."""
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    # крупные группы раскладываем первыми, так доли получаются точнее
    keys.sort(key=lambda k: len(groups[k]), reverse=True)

    total = sum(len(v) for v in groups.values())
    counts = {s: 0 for s in SPLITS}
    assignment = {}
    for key in keys:
        # часть, которой сильнее всего "не хватает" до своей доли
        split = min(SPLITS, key=lambda s: counts[s] / (fractions[s] * total))
        for name in groups[key]:
            assignment[name] = split
        counts[split] += len(groups[key])
    return assignment


def image_hash(image: np.ndarray) -> np.ndarray:
    """Перцептивный хеш (dHash), 64 бита: кадр сжимается до 9x8 в оттенках серого,
    и для каждой пары соседних пикселей запоминается, какой ярче.
    У почти одинаковых картинок хеши отличаются лишь в нескольких битах."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def find_cross_split_duplicates(hashes: np.ndarray, splits: list[str],
                                max_distance: int) -> set[int]:
    """Индексы изображений из val/test, у которых есть почти такая же картинка
    в другой части. Расстояние = число различающихся бит хеша (расстояние Хэмминга)."""
    splits_arr = np.array(splits)
    duplicates = set()
    for i in np.where(splits_arr != "train")[0]:
        distances = (hashes != hashes[i]).sum(axis=1)
        close = (distances <= max_distance) & (splits_arr != splits_arr[i])
        if close.any():
            duplicates.add(int(i))
    return duplicates


def read_resized(path: Path, max_side: int, original_long_side: int | None) -> np.ndarray | None:
    """Читает и уменьшает изображение. Для очень больших JPEG сразу читаем
    в уменьшенном виде (флаги IMREAD_REDUCED_*) - это в разы быстрее."""
    flag = cv2.IMREAD_COLOR
    if original_long_side:
        for factor, reduced_flag in ((8, cv2.IMREAD_REDUCED_COLOR_8),
                                     (4, cv2.IMREAD_REDUCED_COLOR_4),
                                     (2, cv2.IMREAD_REDUCED_COLOR_2)):
            if original_long_side / factor >= max_side:
                flag = reduced_flag
                break
    image = cv2.imread(str(path), flag)
    if image is None:
        return None
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return image


def read_meta(meta_dir: Path, stem: str) -> dict:
    path = meta_dir / f"{stem}.json"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    cfg = load_training_config()["prepare"]
    raw = PROJECT_ROOT / cfg["raw_dir"]
    out = PROJECT_ROOT / cfg["output_dir"]
    max_side = int(cfg["max_image_side"])
    class_map = {int(k): str(v) for k, v in cfg["class_map"].items()}
    new_names = list(class_map.values())
    id_map = {old: new for new, old in enumerate(class_map)}

    for sub in ("images", "labels", "meta-data"):
        if not (raw / sub).is_dir():
            sys.exit(f"Не найдена папка {raw / sub}. Проверьте prepare.raw_dir в configs/training.yaml")
    if out.exists():
        sys.exit(f"Папка {out} уже существует. Удалите её вручную, чтобы собрать набор заново.")

    # 1. Список изображений и группировка по фотографам
    images = sorted(p for p in (raw / "images").iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    groups: dict[str, list[str]] = defaultdict(list)
    meta_by_name: dict[str, dict] = {}
    for img in images:
        meta = read_meta(raw / "meta-data", img.stem)
        meta_by_name[img.name] = meta
        group = str(meta.get("photographer_id") or f"unknown_{img.stem}")
        groups[group].append(img.name)
    print(f"Изображений: {len(images)}, фотографов: {len(groups)}")

    assignment = split_by_groups(groups, cfg["split"], int(cfg["seed"]))

    # 2. Обработка: уменьшение, новая разметка, хеш
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    hash_list: list[np.ndarray] = []
    hash_names: list[str] = []
    final_split: dict[str, str] = {}      # имя выходного файла -> часть
    photographer: dict[str, str] = {}     # имя выходного файла -> photographer_id
    skipped = 0
    for i, img in enumerate(images, 1):
        meta = meta_by_name[img.name]
        long_side = max(meta.get("width", 0), meta.get("height", 0)) or None
        image = read_resized(img, max_side, long_side)
        label_path = raw / "labels" / f"{img.stem}.txt"
        if image is None or not label_path.is_file():
            skipped += 1
            continue

        split = assignment[img.name]
        out_name = f"{img.stem}.jpg"
        cv2.imwrite(str(out / "images" / split / out_name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = label_path.read_text(encoding="utf-8").splitlines()
        new_lines = remap_label_lines(lines, id_map)
        (out / "labels" / split / f"{img.stem}.txt").write_text(
            "\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")

        final_split[out_name] = split
        photographer[out_name] = str(meta.get("photographer_id", ""))
        hash_list.append(image_hash(image))
        hash_names.append(out_name)
        if i % 500 == 0:
            print(f"  обработано {i}/{len(images)}")

    # 3. Почти одинаковые изображения в разных частях -> переносим в train
    duplicates = find_cross_split_duplicates(
        np.array(hash_list), [final_split[n] for n in hash_names], int(cfg["duplicate_max_distance"]))
    for index in duplicates:
        name = hash_names[index]
        split, stem = final_split[name], Path(name).stem
        shutil.move(out / "images" / split / name, out / "images" / "train" / name)
        shutil.move(out / "labels" / split / f"{stem}.txt", out / "labels" / "train" / f"{stem}.txt")
        final_split[name] = "train"
    moved = len(duplicates)

    # 4. Статистика, split.csv, dataset.yaml
    stats = {s: {"images": 0, "background": 0, "objects": Counter()} for s in SPLITS}
    with (out / "split.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "split", "photographer_id"])
        for name in sorted(final_split):
            split = final_split[name]
            label = out / "labels" / split / f"{Path(name).stem}.txt"
            ids = [int(x) for x in label.read_text(encoding="utf-8").split()[0::5]]
            stats[split]["images"] += 1
            stats[split]["background"] += 0 if ids else 1
            stats[split]["objects"].update(new_names[c] for c in ids)
            writer.writerow([name, split, photographer[name]])

    dataset_yaml = {
        "path": cfg["output_dir"],
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(new_names)},
    }
    with (PROJECT_ROOT / "configs" / "dataset.yaml").open("w", encoding="utf-8") as f:
        f.write("# Создано scripts/prepare_ppe_dataset.py - вручную не править\n")
        yaml.safe_dump(dataset_yaml, f, allow_unicode=True, sort_keys=False)

    total = sum(stats[s]["images"] for s in SPLITS)
    rows = ["| Часть | Изображений | Доля | Без объектов | " + " | ".join(new_names) + " |",
            "|---|---|---|---|" + "---|" * len(new_names)]
    for s in SPLITS:
        st = stats[s]
        rows.append(f"| {s} | {st['images']} | {st['images'] / total:.0%} | {st['background']} | "
                    + " | ".join(str(st["objects"][n]) for n in new_names) + " |")
    report = (
        "# Статистика набора PPE (создано scripts/prepare_ppe_dataset.py)\n\n"
        + "\n".join(rows)
        + f"\n\n- Исходных изображений: {len(images)}, пропущено (нет файла/разметки): {skipped}\n"
        + f"- Фотографов (групп для разбиения): {len(groups)}\n"
        + f"- Почти одинаковых изображений перенесено в train: {moved}\n"
        + f"- Размер изображений: длинная сторона не более {max_side} px\n"
    )
    (PROJECT_ROOT / "docs" / "dataset_stats.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print("Готово: configs/dataset.yaml обновлён, статистика в docs/dataset_stats.md")


if __name__ == "__main__":
    main()
