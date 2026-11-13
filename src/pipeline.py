"""Сборка компонентов конвейера из конфигурации.

Используется основным конвейером (scripts/run_pipeline.py), проверкой фото
(scripts/run_photo.py) и замером производительности (scripts/benchmark.py),
чтобы они работали одинаково.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.analytics.fire_smoke import FireSmokeMonitor
from src.analytics.line_monitor import LineMonitor
from src.analytics.ppe import PPEMonitor
from src.analytics.presence import PresenceMonitor
from src.analytics.zone_monitor import ZoneMonitor
from src.inference.detector import Detector
from src.inference.drawing import (draw_detections, draw_fire_smoke, draw_lines, draw_points,
                                   draw_ppe_items, draw_ppe_status, draw_zones)
from src.tracking.appearance import make_appearance
from src.zones.geometry import bottom_center, to_pixels
from src.zones.zones import Line, Zone, load_lines, load_zones


@dataclass
class Components:
    detector: Detector
    ppe_detector: Detector | None
    fs_detector: Detector | None
    zones: list[Zone]
    zone_monitor: ZoneMonitor
    presence: PresenceMonitor | None
    ppe_monitor: PPEMonitor | None
    fs_monitor: FireSmokeMonitor | None
    fire_cls: str
    smoke_cls: str
    lines: list[Line] = field(default_factory=list)
    line_monitor: LineMonitor | None = None
    merged: bool = False            # одна модель на всё: СИЗ и огонь/дым берутся из detector.side
    ppe_classes: tuple[str, ...] = ()


def make_detector(model: str, confidence: float, inf_cfg: dict, classes=None,
                  keep_confidence: float | None = None, appearance=None,
                  side_confidence: dict[str, float] | None = None) -> Detector:
    return Detector(model_path=model, confidence=confidence,
                    iou=float(inf_cfg["iou_threshold"]), image_size=int(inf_cfg["image_size"]),
                    device=str(inf_cfg["device"]), classes=classes, keep_confidence=keep_confidence,
                    appearance=appearance, side_confidence=side_confidence)


def make_zone_monitor(zones: list[Zone], events_cfg: dict) -> ZoneMonitor:
    return ZoneMonitor(zones, n=int(events_cfg["confirmation_n"]), m=int(events_cfg["confirmation_m"]),
                       cooldown_sec=float(events_cfg["cooldown_sec"]))


def build(config: dict) -> Components:
    """Создаёт модели и модули аналитики. Ошибки моделей - DetectorError."""
    inf_cfg, events_cfg = config["inference"], config["events"]
    ppe_cfg, fs_cfg = config["ppe"], config["fire_smoke"]
    cooldown = float(events_cfg["cooldown_sec"])
    fire_cls, smoke_cls = fs_cfg["fire_class"].lower(), fs_cfg["smoke_class"].lower()

    keep = config["tracking"].get("keep_confidence")   # гистерезис tracking, None - выключен
    merged_model = inf_cfg.get("merged_model")          # одна модель вместо трёх, пусто - три модели
    ppe_classes = (ppe_cfg["helmet_class"].lower(), ppe_cfg["vest_class"].lower())
    side = {}
    if merged_model:
        if ppe_cfg["enabled"]:
            side.update({c: float(ppe_cfg["confidence_threshold"]) for c in ppe_classes})
        if fs_cfg["enabled"]:
            side.update({fire_cls: float(fs_cfg["fire_confidence"]),
                         smoke_cls: float(fs_cfg["smoke_confidence"])})
    detector = make_detector(merged_model or inf_cfg["model"], float(inf_cfg["confidence_threshold"]),
                             inf_cfg, None if merged_model else inf_cfg.get("classes"),
                             keep_confidence=None if keep is None else float(keep),
                             appearance=make_appearance(config["tracking"].get("appearance"),
                                                        int(config["video"].get("frame_step", 1))),
                             side_confidence=side or None)
    if merged_model:
        detector.require_classes(list(side))
    ppe_detector = (make_detector(ppe_cfg["model"], float(ppe_cfg["confidence_threshold"]), inf_cfg)
                    if ppe_cfg["enabled"] and not merged_model else None)
    fs_detector = None
    if fs_cfg["enabled"] and not merged_model:
        fs_detector = make_detector(fs_cfg["model"], min(float(fs_cfg["fire_confidence"]),
                                                         float(fs_cfg["smoke_confidence"])), inf_cfg)
        fs_detector.require_classes([fire_cls, smoke_cls])

    zones = load_zones(config["zones"]["configuration_file"]) if config["zones"]["enabled"] else []
    lines = load_lines(config["zones"]["configuration_file"]) if config["zones"]["enabled"] else []
    line_monitor = (LineMonitor(lines, confirm_frames=int(events_cfg.get("line_confirm_frames", 3)))
                    if lines else None)
    presence = (PresenceMonitor(n=int(events_cfg["confirmation_n"]), m=int(events_cfg["confirmation_m"]))
                if events_cfg.get("person_detected", False) else None)
    ppe_monitor = PPEMonitor(
        n=int(ppe_cfg["confirmation_n"]), m=int(ppe_cfg["confirmation_m"]), cooldown_sec=cooldown,
        min_person_height=int(ppe_cfg["min_person_height"]), helmet_region=float(ppe_cfg["helmet_region"]),
        helmet_class=ppe_cfg["helmet_class"], vest_class=ppe_cfg["vest_class"],
        min_person_confidence=float(ppe_cfg.get("min_person_confidence", 0.0)),
        edge_margin=int(ppe_cfg.get("edge_margin", 0)),
    ) if ppe_cfg["enabled"] else None
    fs_monitor = FireSmokeMonitor(
        classes={fire_cls: "fire_detected", smoke_cls: "smoke_detected"},
        n=int(fs_cfg["confirmation_n"]), m=int(fs_cfg["confirmation_m"]), cooldown_sec=cooldown,
        min_confidence={fire_cls: float(fs_cfg["fire_confidence"]), smoke_cls: float(fs_cfg["smoke_confidence"])},
        min_area=float(fs_cfg["min_area"]),
    ) if fs_cfg["enabled"] else None

    return Components(detector, ppe_detector, fs_detector, zones, make_zone_monitor(zones, events_cfg),
                      presence, ppe_monitor, fs_monitor, fire_cls, smoke_cls,
                      lines=lines, line_monitor=line_monitor, merged=bool(merged_model),
                      ppe_classes=ppe_classes)


def detect(c: Components, frame, tracking: bool, tracker: str):
    """Шаг 1 конвейера: все модели на одном кадре."""
    detections = c.detector.track(frame, tracker=tracker) if tracking else c.detector.predict(frame)
    if c.merged:
        side = c.detector.side
        ppe_items = [d for d in side if d.class_name.lower() in c.ppe_classes] if c.ppe_monitor else []
        fs_items = ([d for d in side if d.class_name.lower() in (c.fire_cls, c.smoke_cls)]
                    if c.fs_monitor else [])
        return detections, ppe_items, fs_items
    ppe_items = c.ppe_detector.predict(frame) if c.ppe_detector else []
    fs_items = c.fs_detector.predict(frame) if c.fs_detector else []
    return detections, ppe_items, fs_items


def analyze(c: Components, detections, ppe_items, fs_items, w: int, h: int, now: float,
            video_time: float | None):
    """Шаг 2 конвейера: аналитика -> кандидаты в события и статусы СИЗ для отрисовки."""
    found = c.zone_monitor.update(detections, w, h, now)
    if c.line_monitor:
        found += c.line_monitor.update(detections, w, h, now)
    if c.presence:
        found += c.presence.update(detections, w, h)
    ppe_statuses = {}
    if c.ppe_monitor:
        ppe_events, ppe_statuses = c.ppe_monitor.update(detections, ppe_items, w, h, now)
        found += ppe_events
    if c.fs_monitor:
        found += c.fs_monitor.update(fs_items, w, h, now, video_time=video_time)
    return found, ppe_statuses


def draw(c: Components, frame, detections, ppe_items, fs_items, ppe_statuses,
         flashing: set[str] | None = None) -> None:
    """Шаг 3 конвейера: зоны, линии, рамки, СИЗ, дым/огонь на кадре.
    flashing - линии, которые только что пересекли (подсвечиваются)."""
    h, w = frame.shape[:2]
    draw_zones(frame, {z.name: to_pixels(z.polygon, w, h) for z in c.zones}, c.zone_monitor.occupied)
    if c.line_monitor:
        draw_lines(frame, {ln.name: tuple(to_pixels(ln.points, w, h)) for ln in c.lines},
                   c.line_monitor.counts, flashing)
    draw_detections(frame, detections)
    draw_points(frame, [bottom_center(d) for d in detections])
    draw_ppe_items(frame, ppe_items)
    for index, status in ppe_statuses.items():
        if status.checked:
            draw_ppe_status(frame, detections[index], status.helmet, status.vest,
                            status.helmet_violation or status.vest_violation)
    draw_fire_smoke(frame, fs_items, c.fire_cls, c.smoke_cls)
