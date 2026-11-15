"""Набор для одной модели вместо трёх: люди и транспорт, каска и жилет, огонь и дым.

Запуск из корня проекта:  python -m scripts.prepare_merged_dataset [имя]
Параметры - раздел prepare_merged файла configs/training.yaml
(с именем, например merged2, - раздел prepare_merged2).

Беда объединения: в каждом наборе размечено только своё. На фото СИЗ люди есть,
но рамок «person» на них нет; на фото пожаров нет разметки касок и т. д. Если учить
как есть, модель запомнит неразмеченных людей как фон. Поэтому недостающие классы
размечают нынешние модели («учители»): yolo26n - люди и транспорт, ppe_E02 - каска
и жилет, fire_smoke - огонь и дым. Свои классы источника берутся из ручной разметки.

Снимки не копируются, а связываются жёсткой ссылкой (место на диске не тратится);
если не вышло - копируются.

Результат: datasets/merged (images/ и labels/ по train/val/test),
configs/dataset_merged.yaml, docs/dataset_stats_merged.md
"""
from __future__ import annotations

import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

from src.config import PROJECT_ROOT
from src.inference.detector import resolve_device, resolve_model_path

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")
BATCH = 32                          # снимков за один вызов учителя


def load_merged_config(section: str = "prepare_merged") -> dict:
    with (PROJECT_ROOT / "configs" / "training.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)[section]


def label_path_for(image: Path) -> Path:
    """Разметка YOLO лежит рядом: .../images/... -> .../labels/..., расширение .txt."""
    parts = list(image.parts)
    i = len(parts) - 1 - parts[::-1].index("images")      # последняя папка images в пути
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def line_to_box(values: list[float]) -> tuple[float, float, float, float] | None:
    """Строка разметки без номера класса -> рамка (xc, yc, w, h).
    4 числа - уже рамка; больше - многоугольник x1 y1 x2 y2 ..., берём охватывающую рамку."""
    if len(values) == 4:
        return values[0], values[1], values[2], values[3]
    if len(values) < 6 or len(values) % 2:
        return None
    xs, ys = values[0::2], values[1::2]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def read_gt(label_file: Path, gt: dict[int, str], names: list[str]) -> list[str]:
    """Ручная разметка источника в номера классов новой модели; чужие классы отбрасываются."""
    if not label_file.is_file():
        return []
    lines = []
    for raw in label_file.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if not parts or int(float(parts[0])) not in gt:
            continue
        box = line_to_box([float(v) for v in parts[1:]])
        if box:
            lines.append(format_line(names.index(gt[int(float(parts[0]))]), box))
    return lines


def format_line(cls: int, box: tuple[float, float, float, float]) -> str:
    return f"{cls} " + " ".join(f"{min(max(v, 0.0), 1.0):.6f}" for v in box)


def teacher_lines(boxes: list[tuple[str, float, tuple]], conf: dict[str, float], names: list[str]) -> list[str]:
    """Находки учителя (имя класса, уверенность, рамка xc yc w h) -> строки разметки.
    Берутся только классы из conf и только с уверенностью не ниже порога."""
    return [format_line(names.index(name), box) for name, score, box in boxes
            if name in conf and score >= conf[name]]


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)


def pick_images(source: dict, seed: int) -> dict[str, list[Path]]:
    """Снимки источника по частям. Если две части берут из одной папки (COCO),
    папка перемешивается один раз и части идут подряд - без пересечения."""
    if "groups" in source:
        return pick_groups(source, seed)
    pools: dict[Path, list[Path]] = {}
    used: Counter = Counter()
    picked = {}
    for split in SPLITS:
        spec = source.get(split)
        if not spec or int(spec["count"]) <= 0:
            picked[split] = []
            continue
        folder = PROJECT_ROOT / spec["images"]
        if folder not in pools:
            if not folder.is_dir():
                sys.exit(f"Нет папки {folder} (источник {source['name']}, {split})")
            pool = list_images(folder)
            random.Random(seed).shuffle(pool)
            pools[folder] = pool
        start = used[folder]
        picked[split] = pools[folder][start:start + int(spec["count"])]
        used[folder] = start + len(picked[split])
    return picked


def group_key(image: Path) -> str:
    """Имя исходного фото. Roboflow сохраняет копии одного фото (повороты, искажения)
    как <имя>_jpg.rf.<хеш>.jpg - у всех копий одно <имя>_jpg."""
    return re.sub(r"\.rf\.[0-9a-f]+$", "", image.stem)


def pick_groups(source: dict, seed: int) -> dict[str, list[Path]]:
    """Снимки из всех папок источника делятся на части по исходным фото: все копии
    одного фото попадают только в одну часть (иначе test проверял бы на виденных фото).
    fractions - доля исходных фото в каждой части, max_per_group - сколько копий брать."""
    spec = source["groups"]
    groups: dict[str, list[Path]] = {}
    for folder in spec["folders"]:
        path = PROJECT_ROOT / folder
        if not path.is_dir():
            sys.exit(f"Нет папки {path} (источник {source['name']})")
        for image in list_images(path):
            groups.setdefault(group_key(image), []).append(image)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    picked, start = {}, 0
    for split in SPLITS:
        part = keys[start:start + round(float(spec["fractions"].get(split, 0)) * len(keys))]
        start += len(part)
        limit = int(spec["max_per_group"].get(split, 1))
        picked[split] = [image for key in part for image in sorted(groups[key])[:limit]]
    return picked


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class Teacher:
    """Модель-учитель: размечает свои классы на снимках, где их нет в ручной разметке."""

    def __init__(self, spec: dict, device: str, image_size: int):
        from ultralytics import YOLO
        self.model = YOLO(str(resolve_model_path(spec["model"])))
        self.conf = {str(k): float(v) for k, v in spec["conf"].items()}
        self.device, self.image_size = device, image_size
        missing = set(self.conf) - set(self.model.names.values())
        if missing:
            sys.exit(f"В {spec['model']} нет классов {sorted(missing)}")

    def label(self, images: list[Path]) -> list[list[tuple[str, float, tuple]]]:
        results = self.model.predict([str(p) for p in images], conf=min(self.conf.values()),
                                     imgsz=self.image_size, device=self.device, verbose=False)
        out = []
        for r in results:
            out.append([(r.names[int(c)], float(s), tuple(float(v) for v in b))
                        for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xywhn.tolist())])
        return out


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "merged"
    cfg = load_merged_config(f"prepare_{name}")
    names: list[str] = list(cfg["names"])
    out = PROJECT_ROOT / cfg["output_dir"]
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} уже не пустая. Укажите другую output_dir в configs/training.yaml")
    seed = int(cfg["seed"])
    device = resolve_device("auto")
    teachers = [Teacher(t, device, int(cfg["image_size"])) for t in cfg["teachers"]]
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats: dict[str, Counter] = {s: Counter() for s in SPLITS}
    images_count: Counter = Counter()
    for source in cfg["sources"]:
        gt = {int(k): str(v) for k, v in (source.get("gt") or {}).items()}
        # учитель нужен, только если хотя бы один его класс не размечен вручную
        active = [t for t in teachers if set(t.conf) - set(gt.values())]
        for split, images in pick_images(source, seed).items():
            print(f"{source['name']} / {split}: {len(images)} снимков")
            for i in range(0, len(images), BATCH):
                chunk = images[i:i + BATCH]
                found = [t.label(chunk) for t in active]
                for k, image in enumerate(chunk):
                    lines = read_gt(label_path_for(image), gt, names) if gt else []
                    for t, per_image in zip(active, found):
                        own = {c: v for c, v in t.conf.items() if c not in gt.values()}
                        lines += teacher_lines(per_image[k], own, names)
                    stem = f"{source['name']}_{image.stem}"
                    link_or_copy(image, out / "images" / split / f"{stem}{image.suffix.lower()}")
                    (out / "labels" / split / f"{stem}.txt").write_text(
                        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                    stats[split].update(names[int(line.split()[0])] for line in lines)
                print(f"  {min(i + BATCH, len(images))}/{len(images)}", end="\r")
            print()
            images_count[(source["name"], split)] = len(images)

    data_yaml = {"path": cfg["output_dir"], "train": "images/train", "val": "images/val",
                 "test": "images/test", "names": dict(enumerate(names))}
    with (PROJECT_ROOT / cfg.get("data_yaml", "configs/dataset_merged.yaml")).open("w", encoding="utf-8") as f:
        f.write("# Создано scripts/prepare_merged_dataset.py - вручную не править.\n")
        yaml.safe_dump(data_yaml, f, allow_unicode=True, sort_keys=False)

    rows = [f"# Набор для одной модели ({cfg['output_dir']})\n",
            "Свои классы источника - ручная разметка, остальные - авторазметка моделями-учителями.\n",
            "| Источник | " + " | ".join(SPLITS) + " |", "|---|" + "---|" * len(SPLITS)]
    for source in cfg["sources"]:
        rows.append(f"| {source['name']} | " + " | ".join(str(images_count[(source['name'], s)]) for s in SPLITS) + " |")
    rows += ["", "| Класс | " + " | ".join(SPLITS) + " |", "|---|" + "---|" * len(SPLITS)]
    rows += [f"| {n} | " + " | ".join(str(stats[s][n]) for s in SPLITS) + " |" for n in names]
    report = "\n".join(rows) + "\n"
    (PROJECT_ROOT / cfg.get("stats", "docs/dataset_stats_merged.md")).write_text(report, encoding="utf-8")
    print("\n" + report)
    print("Дальше: python -m scripts.train merged")


if __name__ == "__main__":
    main()
