"""Тесты одной модели вместо трёх: сборка набора и разделение классов в Detector."""
from pathlib import Path

import cv2
import pytest

from scripts.prepare_merged_dataset import (label_path_for, line_to_box, pick_images, read_gt,
                                            teacher_lines)
from src.config import PROJECT_ROOT

NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "helmet", "vest", "fire", "smoke"]


def test_label_path_for_both_layouts():
    assert label_path_for(Path("d/ppe2/images/train/a.jpg")) == Path("d/ppe2/labels/train/a.txt")
    assert label_path_for(Path("d/train/images/b.png")) == Path("d/train/labels/b.txt")


def test_line_to_box_box_and_polygon():
    assert line_to_box([0.5, 0.5, 0.2, 0.4]) == (0.5, 0.5, 0.2, 0.4)
    xc, yc, w, h = line_to_box([0.1, 0.2, 0.3, 0.2, 0.3, 0.6, 0.1, 0.6])
    assert (round(xc, 6), round(yc, 6), round(w, 6), round(h, 6)) == (0.2, 0.4, 0.2, 0.4)
    assert line_to_box([0.1, 0.2, 0.3]) is None


def test_read_gt_maps_and_drops_foreign(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.3 0.1 0.3 0.3\n5 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    lines = read_gt(label, {0: "fire", 1: "smoke"}, NAMES)
    assert [ln.split()[0] for ln in lines] == ["8", "9"]          # класс 5 источника отброшен
    assert read_gt(tmp_path / "нет.txt", {0: "fire"}, NAMES) == []


def test_teacher_lines_threshold_and_classes():
    boxes = [("person", 0.9, (0.5, 0.5, 0.1, 0.3)), ("person", 0.2, (0.1, 0.1, 0.1, 0.1)),
             ("dog", 0.9, (0.5, 0.5, 0.1, 0.1))]
    lines = teacher_lines(boxes, {"person": 0.4}, NAMES)
    assert lines == ["0 0.500000 0.500000 0.100000 0.300000"]


def test_pick_images_same_folder_no_overlap(tmp_path, monkeypatch):
    folder = tmp_path / "coco"
    folder.mkdir()
    for i in range(10):
        (folder / f"{i}.jpg").write_bytes(b"x")
    monkeypatch.setattr("scripts.prepare_merged_dataset.PROJECT_ROOT", tmp_path)
    source = {"name": "coco", "train": {"images": "coco", "count": 6}, "val": {"images": "coco", "count": 6}}
    picked = pick_images(source, seed=1)
    assert len(picked["train"]) == 6 and len(picked["val"]) == 4 and picked["test"] == []
    assert not set(picked["train"]) & set(picked["val"])
    assert pick_images(source, seed=1) == picked                    # повторяемо


def street_frame():
    cap = cv2.VideoCapture(str(PROJECT_ROOT / "data" / "videos" / "street.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 300)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def test_detector_moves_side_classes_out_of_tracking():
    """yolo26n как «объединённая» модель: person уходит в side, машины остаются основными."""
    from src.inference.detector import Detector
    frame = street_frame()
    if frame is None or not (PROJECT_ROOT / "models" / "yolo26n.pt").is_file():
        pytest.skip("нет street.mp4 или yolo26n.pt")
    plain = Detector("models/yolo26n.pt", confidence=0.4, classes=[0, 2])
    expected_people = sum(d.class_name == "person" for d in plain.predict(frame))
    if expected_people == 0:
        pytest.skip("на кадре нет людей")

    det = Detector("models/yolo26n.pt", confidence=0.4, classes=[0, 2], keep_confidence=0.1,
                   side_confidence={"person": 0.4})
    for _ in range(3):                                   # трек подтверждается не с первого кадра
        main = det.track(frame)
    assert all(d.class_name != "person" for d in main)
    assert sum(d.class_name == "person" for d in det.side) == expected_people
    assert all(d.track_id is None for d in det.side)     # побочные классы трекер не видел


def test_build_eval_set_two_numberings(tmp_path):
    """Одни и те же рамки - с номерами объединённой модели и с номерами старой."""
    from scripts.evaluate_merged import build_eval_set
    src = tmp_path / "src" / "images"
    src.mkdir(parents=True)
    (src / "a.jpg").write_bytes(b"x")
    (tmp_path / "src" / "labels").mkdir()
    (tmp_path / "src" / "labels" / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    gt = {0: "helmet", 1: "vest"}
    build_eval_set(tmp_path / "new", [src / "a.jpg"], gt, NAMES)
    build_eval_set(tmp_path / "old", [src / "a.jpg"], gt, ["helmet", "vest"])
    assert (tmp_path / "new" / "labels" / "test" / "a.txt").read_text(encoding="utf-8").split()[0] == "7"
    assert (tmp_path / "old" / "labels" / "test" / "a.txt").read_text(encoding="utf-8").split()[0] == "1"
    assert (tmp_path / "new" / "images" / "test" / "a.jpg").is_file()


def test_group_split_keeps_copies_together(tmp_path, monkeypatch):
    """Копии одного фото (Roboflow: <имя>_jpg.rf.<хеш>) попадают только в одну часть."""
    from scripts.prepare_merged_dataset import group_key
    assert group_key(Path("a_jpg.rf.0fe9.jpg")) == "a_jpg"
    for folder in ("train", "test"):
        (tmp_path / folder).mkdir()
    for i in range(20):
        for h in ("aa", "bb", "cc"):
            (tmp_path / ("train" if i % 2 else "test") / f"p{i}_jpg.rf.{h}.jpg").write_bytes(b"x")
    monkeypatch.setattr("scripts.prepare_merged_dataset.PROJECT_ROOT", tmp_path)
    source = {"name": "spill", "groups": {"folders": ["train", "test"],
                                          "fractions": {"train": 0.8, "val": 0.1, "test": 0.1},
                                          "max_per_group": {"train": 2, "val": 1, "test": 1}}}
    picked = pick_images(source, seed=1)
    assert [len(picked[s]) for s in ("train", "val", "test")] == [32, 2, 2]
    keys = {s: {group_key(p) for p in picked[s]} for s in picked}
    assert not keys["train"] & keys["test"] and not keys["train"] & keys["val"]


def test_spill_by_model_needs_merged_model():
    from src.config import load_config
    from src.inference.detector import DetectorError
    from src.pipeline import build
    config = load_config()
    config["inference"]["merged_model"] = ""
    config["spill"].update(enabled=True, method="model")
    with pytest.raises(DetectorError):
        build(config)
