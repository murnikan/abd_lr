"""Запуск на одноплатном компьютере: правки конфигурации local.yaml и экспортированные модели."""
from __future__ import annotations

import yaml

from src.config import load_config, merge_config
from src.inference.detector import exported_metadata


def test_merge_config_keeps_other_keys():
    base = {"inference": {"model": "a.pt", "image_size": 640}, "video": {"frame_step": 2}}
    merge_config(base, {"inference": {"model": "a_rknn_model"}, "new": 1})
    assert base == {"inference": {"model": "a_rknn_model", "image_size": 640},
                    "video": {"frame_step": 2}, "new": 1}


def test_load_config_applies_local_file(tmp_path):
    main = tmp_path / "configuration.yaml"
    main.write_text(yaml.safe_dump({"video": {"source": "a.mp4", "frame_step": 2},
                                    "inference": {"model": "a.pt"}, "logging": {}}), encoding="utf-8")
    local = tmp_path / "local.yaml"
    local.write_text(yaml.safe_dump({"inference": {"model": "a_rknn_model"}}), encoding="utf-8")
    assert load_config(main)["inference"]["model"] == "a.pt"          # без local - как было
    config = load_config(main, local=local)
    assert config["inference"]["model"] == "a_rknn_model"
    assert config["video"] == {"source": "a.mp4", "frame_step": 2}    # остальное не тронуто


def test_exported_metadata_only_for_model_folder(tmp_path):
    folder = tmp_path / "m_rknn_model"
    folder.mkdir()
    (folder / "metadata.yaml").write_text(
        yaml.safe_dump({"task": "segment", "names": {0: "oil"}}), encoding="utf-8")
    assert exported_metadata(folder) == {"task": "segment", "names": {0: "oil"}}
    weights = tmp_path / "m.pt"
    weights.write_bytes(b"")
    assert exported_metadata(weights) is None
