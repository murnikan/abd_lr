"""Тесты Event Engine, хранилища событий, person_detected и событий камеры (T-16, T-17, T-20)."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.analytics.presence import PresenceMonitor
from src.analytics.zone_monitor import ZoneEvent
from src.events.event_engine import EventEngine
from src.events.storage import EventStorage
from src.inference.types import Detection
from tests.test_video_capture import FakeCapture, FakeSource


def make_engine(tmp_path) -> EventEngine:
    return EventEngine("cam_01", EventStorage(tmp_path / "events"))


def test_event_json_and_snapshot_saved(tmp_path):
    engine = make_engine(tmp_path)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    zone_event = ZoneEvent("person_in_restricted_zone", "restricted_01", 15, "person", 0.91, (0.42, 0.78), 0.0)
    event = engine.from_analytics(zone_event, frame)

    folder = engine.storage.event_dir(event)
    day = datetime.fromisoformat(event.timestamp)
    assert folder.parts[-4:-1] == (f"{day:%Y}", f"{day:%m}", f"{day:%d}")   # events/ГГГГ/ММ/ДД/<id>
    assert (folder / "snapshot.jpg").is_file()
    data = json.loads((folder / "event.json").read_text(encoding="utf-8"))
    for key in ("event_id", "event_type", "timestamp", "camera_id", "confidence",
                "track_id", "coordinates", "snapshot", "status"):
        assert key in data                                   # поля из п. 13.3 методички
    assert data["coordinates"] == {"x": 0.42, "y": 0.78}
    assert data["details"]["zone"] == "restricted_01"
    assert data["status"] == "new"


def test_event_ids_are_unique(tmp_path):
    engine = make_engine(tmp_path)
    ids = {engine.emit("smoke_detected", 0.8, None, {}).event_id for _ in range(20)}
    assert len(ids) == 20


def test_unknown_event_type_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_engine(tmp_path).emit("alien_detected", 0.9, None, {})


def test_storage_load_and_get(tmp_path):
    engine = make_engine(tmp_path)
    event = engine.emit("fire_detected", 0.7, None, {"x1": 0.1, "y1": 0.1, "x2": 0.3, "y2": 0.3})
    assert engine.storage.get(event.event_id)["event_type"] == "fire_detected"
    assert engine.storage.get("no-such-id") is None
    assert len(engine.storage.load_all()) == 1


def test_retention_removes_old_days(tmp_path):
    storage = EventStorage(tmp_path / "events", retention_days=30)
    old = storage.root / "2020" / "01" / "01" / "x"
    old.mkdir(parents=True)
    (old / "event.json").write_text("{}", encoding="utf-8")
    assert storage.cleanup(now=datetime.now(timezone.utc)) == 1
    assert not old.exists()
    fresh_day = datetime.now(timezone.utc) - timedelta(days=1)
    fresh = storage.root / f"{fresh_day:%Y}" / f"{fresh_day:%m}" / f"{fresh_day:%d}"
    fresh.mkdir(parents=True)
    assert storage.cleanup() == 0 and fresh.exists()


def test_t16_t17_camera_lost_and_restored_events(tmp_path):
    engine = make_engine(tmp_path)
    source = FakeSource([FakeCapture(frames=3), FakeCapture(opened=False), FakeCapture()],
                        reconnect_attempts=5)
    source.on_event = engine.camera_event
    for _ in range(6):
        source.read()
    types = [e["event_type"] for e in engine.storage.load_all()]
    assert sorted(types) == ["camera_stream_lost", "camera_stream_restored"]


def test_person_detected_once_per_track():
    monitor = PresenceMonitor(n=3, m=5)
    person = Detection(0, "person", 0.9, 10, 10, 50, 150, track_id=7)
    events = []
    for _ in range(30):
        events += monitor.update([person], 640, 480)
    assert [e.track_id for e in events] == [7]
