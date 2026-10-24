"""Тесты REST API (T-18) на временных папках событий и runtime."""
import time

import numpy as np
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.runtime import OverridesWatcher, read_overrides, write_status
from src.events.event_engine import EventEngine
from src.events.storage import EventStorage


def make_client(tmp_path):
    storage_root = tmp_path / "events"
    runtime_dir = tmp_path / "runtime"
    engine = EventEngine("cam_01", EventStorage(storage_root))
    client = TestClient(create_app(storage_root=storage_root, runtime_dir=runtime_dir))
    return client, engine, runtime_dir


def test_t18_health(tmp_path):
    client, _, _ = make_client(tmp_path)
    response = client.get("/health")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_status_stopped_and_running(tmp_path):
    client, _, runtime_dir = make_client(tmp_path)
    assert client.get("/status").json()["pipeline"] == "stopped"     # конвейер не запущен
    write_status({"pipeline": "running", "camera": "connected", "fps": 17.5,
                  "updated_at": time.time()}, runtime_dir)
    data = client.get("/status").json()
    assert data["pipeline"] == "running" and data["fps"] == 17.5
    assert client.get("/cameras").json()[0]["status"] == "connected"


def test_events_list_filter_and_by_id(tmp_path):
    client, engine, _ = make_client(tmp_path)
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    fire = engine.emit("fire_detected", 0.8, None, {"x1": 0.1, "y1": 0.1, "x2": 0.2, "y2": 0.2}, frame)
    engine.emit("person_detected", 0.9, 3, {"x": 0.5, "y": 0.5})

    assert len(client.get("/events").json()) == 2
    only_fire = client.get("/events", params={"event_type": "fire_detected"}).json()
    assert [e["event_id"] for e in only_fire] == [fire.event_id]
    assert client.get(f"/events/{fire.event_id}").json()["event_type"] == "fire_detected"
    assert client.get("/events/no-such-id").status_code == 404           # отсутствующий ID
    snapshot = client.get(f"/events/{fire.event_id}/snapshot")
    assert snapshot.status_code == 200 and snapshot.headers["content-type"] == "image/jpeg"


def test_thresholds_validation_and_override(tmp_path):
    client, _, runtime_dir = make_client(tmp_path)
    assert client.post("/config/thresholds", json={"inference_confidence": 1.5}).status_code == 422
    assert client.post("/config/thresholds", json={}).status_code == 422
    watcher = OverridesWatcher(runtime_dir)
    ok = client.post("/config/thresholds", json={"inference_confidence": 0.45})
    assert ok.status_code == 200
    assert read_overrides(runtime_dir)["thresholds"] == {"inference_confidence": 0.45}
    assert watcher.check()["thresholds"]["inference_confidence"] == 0.45   # конвейер увидит изменение
    assert watcher.check() is None                                        # повторно - нет изменений


def test_zones_validation(tmp_path):
    client, _, runtime_dir = make_client(tmp_path)
    bad = {"zones": {"z": {"classes": ["person"], "polygon": [[0, 0], [2, 0], [1, 1]]}}}
    assert client.post("/config/zones", json=bad).status_code == 422
    good = {"zones": {"z": {"classes": ["person"], "polygon": [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]}}}
    assert client.post("/config/zones", json=good).status_code == 200
    assert "z" in read_overrides(runtime_dir)["zones"]
