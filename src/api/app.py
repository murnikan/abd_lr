"""REST API модуля технического зрения (п. 14.2 методички).

Запуск из корня проекта (в отдельном терминале, параллельно с конвейером):
    uvicorn src.api.app:app --host 127.0.0.1 --port 8000
Документация и проверка запросов в браузере: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from src.api.runtime import RUNTIME_DIR, read_status, write_overrides
from src.config import PROJECT_ROOT, load_config
from src.events.storage import EventStorage

STATUS_MAX_AGE_SEC = 15   # статус старше - конвейер считаем остановленным


class ThresholdsUpdate(BaseModel):
    """Новые пороги confidence. Передавать можно любые из полей."""
    inference_confidence: float | None = Field(None, ge=0.0, le=1.0)
    ppe_confidence: float | None = Field(None, ge=0.0, le=1.0)
    fire_confidence: float | None = Field(None, ge=0.0, le=1.0)
    smoke_confidence: float | None = Field(None, ge=0.0, le=1.0)


class ZoneModel(BaseModel):
    classes: list[str] = Field(min_length=1)
    polygon: list[list[float]] = Field(min_length=3)

    @field_validator("polygon")
    @classmethod
    def check_points(cls, polygon: list[list[float]]) -> list[list[float]]:
        for point in polygon:
            if len(point) != 2 or not all(0.0 <= v <= 1.0 for v in point):
                raise ValueError("каждая точка - [x, y] в диапазоне 0..1")
        return polygon


class ZonesUpdate(BaseModel):
    zones: dict[str, ZoneModel] = Field(min_length=1)


def create_app(storage_root: str | Path | None = None, runtime_dir: Path = RUNTIME_DIR) -> FastAPI:
    config = load_config()
    storage = EventStorage(storage_root or config["storage"]["root"])
    camera_id = config["video"].get("camera_id", "cam_01")
    app = FastAPI(title="Industrial Vision API", version=config["project"]["version"])

    def current_status() -> dict:
        status = read_status(runtime_dir)
        if status is None or time.time() - status.get("updated_at", 0) > STATUS_MAX_AGE_SEC:
            return {"pipeline": "stopped", "camera": "unknown", "camera_id": camera_id}
        return status

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/status")
    def status() -> dict:
        data = current_status()
        data["events_total"] = len(storage.load_all())
        return data

    @app.get("/cameras")
    def cameras() -> list[dict]:
        data = current_status()
        return [{"camera_id": camera_id, "source": str(config["video"]["source"]),
                 "status": data.get("camera", "unknown")}]

    @app.get("/events")
    def events(event_type: str | None = None, limit: int = Query(50, ge=1, le=1000)) -> list[dict]:
        items = storage.load_all()
        if event_type:
            items = [e for e in items if e["event_type"] == event_type]
        return items[:limit]

    @app.get("/events/{event_id}")
    def event_by_id(event_id: str) -> dict:
        item = storage.get(event_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Event not found")
        return item

    @app.get("/events/{event_id}/snapshot")
    def event_snapshot(event_id: str):
        item = storage.get(event_id)
        if item is None or not item.get("snapshot"):
            raise HTTPException(status_code=404, detail="Snapshot not found")
        path = PROJECT_ROOT / item["snapshot"]
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Snapshot file missing")
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/config/thresholds")
    def update_thresholds(payload: ThresholdsUpdate) -> dict:
        values = payload.model_dump(exclude_none=True)
        if not values:
            raise HTTPException(status_code=422, detail="Не передано ни одного порога")
        write_overrides({"thresholds": values}, runtime_dir)
        return {"updated": values, "applied": "конвейер применит в течение 1 с"}

    @app.post("/config/zones")
    def update_zones(payload: ZonesUpdate) -> dict:
        zones = {name: zone.model_dump() for name, zone in payload.zones.items()}
        write_overrides({"zones": zones}, runtime_dir)
        return {"updated": list(zones), "applied": "конвейер применит в течение 1 с"}

    return app


app = create_app()
