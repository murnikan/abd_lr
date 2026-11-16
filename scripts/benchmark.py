"""Этап 9: замер производительности (п. 14.4-14.6 методички).

Запуск из корня проекта:  python -m scripts.benchmark
Параметры - раздел benchmark в configs/configuration.yaml.

Часть 1. Полный конвейер без окна (все модели + аналитика + события):
задержка по стадиям - среднее, P95, максимум.
Часть 2. Основной детектор в разных форматах: PyTorch GPU, PyTorch CPU,
ONNX Runtime CPU (если есть models/*.onnx после scripts.export_onnx).
Результат - docs/benchmark.md (с inference.merged_model - docs/benchmark_merged.md)
"""
from __future__ import annotations

import platform
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from src.capture.video_capture import VideoSource
from src.config import PROJECT_ROOT, load_config
from src.events.event_engine import EventEngine
from src.events.storage import EventStorage
from src.inference.detector import Detector, resolve_model_path
from src.pipeline import analyze, build, side_items

STAGES = ["capture", "preprocess", "inference", "postprocess", "events", "total"]
STAGE_NAMES = {"capture": "Capture (чтение кадра)", "preprocess": "Preprocessing",
               "inference": "Inference (все модели)", "postprocess": "Postprocessing (NMS, tracker, Detection)",
               "events": "Event processing (аналитика + event.json)", "total": "Total pipeline"}


def stats(values: list[float]) -> tuple[float, float, float]:
    """Среднее, 95-й процентиль и максимум, мс."""
    arr = np.array(values)
    return float(arr.mean()), float(np.percentile(arr, 95)), float(arr.max())


def detector_time(detector: Detector, call) -> tuple[list, dict]:
    """Запускает детектор и делит время на preprocess / inference / postprocess.
    preprocess и inference - из замеров ultralytics, postprocess - всё остальное
    время вызова (NMS, tracker, перевод в Detection)."""
    t0 = time.perf_counter()
    result = call()
    wall = (time.perf_counter() - t0) * 1000
    pre = detector.last_speed.get("preprocess") or 0.0
    inf = detector.last_speed.get("inference") or 0.0
    return result, {"preprocess": pre, "inference": inf, "postprocess": max(wall - pre - inf, 0.0)}


def bench_pipeline(config: dict, frames: int, warmup: int) -> dict[str, list[float]]:
    c = build(config)
    track_cfg = config["tracking"]
    # события пишутся во временную папку, чтобы не засорять events/
    engine = EventEngine("benchmark", EventStorage(Path(tempfile.mkdtemp()) / "events"))
    source = VideoSource(config["benchmark"]["video"], reconnect_attempts=1, reconnect_interval=1)
    source.open()
    times = {s: [] for s in STAGES}
    for i in range(frames + warmup):
        t_start = time.perf_counter()
        frame = source.read()
        t_capture = (time.perf_counter() - t_start) * 1000
        h, w = frame.shape[:2]

        parts = []
        if track_cfg["enabled"]:
            detections, p = detector_time(c.detector, lambda: c.detector.track(frame, tracker=track_cfg["tracker"]))
        else:
            detections, p = detector_time(c.detector, lambda: c.detector.predict(frame))
        parts.append(p)
        ppe_items, fs_items = [], []
        if c.merged:     # одна модель: СИЗ, огонь/дым и разлив уже найдены тем же вызовом
            ppe_items, fs_items = side_items(c)
        if c.ppe_detector:
            ppe_items, p = detector_time(c.ppe_detector, lambda: c.ppe_detector.predict(frame))
            parts.append(p)
        if c.fs_detector:
            fs_items, p = detector_time(c.fs_detector, lambda: c.fs_detector.predict(frame))
            parts.append(p)
        if c.spill_detector:     # spill.method seg - отдельная модель сегментации разлива
            spill_items, p = detector_time(c.spill_detector, lambda: c.spill_detector.predict(frame))
            fs_items = fs_items + spill_items
            parts.append(p)

        t0 = time.perf_counter()
        found, _ = analyze(c, detections, ppe_items, fs_items, w, h, time.monotonic(), source.position_sec)
        for item in found:
            engine.from_analytics(item, frame)
        t_events = (time.perf_counter() - t0) * 1000
        t_total = (time.perf_counter() - t_start) * 1000

        if i >= warmup:   # первые кадры медленные (загрузка CUDA) - не учитываем
            times["capture"].append(t_capture)
            for key in ("preprocess", "inference", "postprocess"):
                times[key].append(sum(p[key] for p in parts))
            times["events"].append(t_events)
            times["total"].append(t_total)
    source.close()
    return times


def bench_model(model_path: Path, device: str, config: dict, frames: int, warmup: int) -> dict:
    inf = config["inference"]
    detector = Detector(model_path, confidence=float(inf["confidence_threshold"]), iou=float(inf["iou_threshold"]),
                        image_size=int(inf["image_size"]), device=device, classes=inf.get("classes"))
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    cap = cv2.VideoCapture(str(PROJECT_ROOT / config["benchmark"]["video"]))
    latencies = []
    for i in range(frames + warmup):
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        t0 = time.perf_counter()
        detector.predict(frame)
        if i >= warmup:
            latencies.append((time.perf_counter() - t0) * 1000)
    cap.release()
    mean, p95, worst = stats(latencies)
    memory = (f"{torch.cuda.max_memory_allocated() / 1024 ** 2:.0f} МБ GPU" if device.startswith("cuda")
              else f"{psutil.Process().memory_info().rss / 1024 ** 2:.0f} МБ RAM (процесс)")
    return {"mean": mean, "p95": p95, "max": worst, "fps": 1000 / mean,
            "size": model_size(model_path) / 1024 ** 2, "memory": memory}


def model_size(model_path: Path) -> int:
    """Размер модели в байтах: файл весов или все файлы папки экспортированной модели."""
    if model_path.is_dir():
        return sum(f.stat().st_size for f in model_path.rglob("*") if f.is_file())
    return model_path.stat().st_size


def exported_format(model_path: Path) -> str | None:
    """Формат экспортированной модели по имени папки: rknn, ncnn. Для файла .pt - None."""
    for fmt in ("rknn", "ncnn"):
        if model_path.name.endswith(f"_{fmt}_model"):
            return fmt
    return None


def main() -> None:
    config = load_config()
    bcfg = config["benchmark"]
    frames, warmup = int(bcfg["frames"]), int(bcfg["warmup"])
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "нет"

    print(f"Часть 1: полный конвейер, {frames} кадров ...")
    times = bench_pipeline(config, frames, warmup)
    rows1 = ["| Компонент | Среднее, мс | P95, мс | Максимум, мс |", "|---|---|---|---|"]
    for stage in STAGES:
        mean, p95, worst = stats(times[stage])
        rows1.append(f"| {STAGE_NAMES[stage]} | {mean:.1f} | {p95:.1f} | {worst:.1f} |")
    total_mean = stats(times["total"])[0]

    print("Часть 2: форматы основного детектора ...")
    merged = config["inference"].get("merged_model")     # одна модель вместо трёх
    pt = resolve_model_path(merged or config["inference"]["model"])
    variants = []
    fmt = exported_format(pt)
    if fmt:
        # одноплатный компьютер: модель экспортирована (RKNN - нейроускоритель NPU, NCNN - процессор);
        # для сравнения - исходные веса .pt на процессоре, если они лежат рядом
        variants.append((f"{fmt.upper()} ({pt.name})", pt, "cpu", "NPU" if fmt == "rknn" else "CPU"))
        source_pt = pt.with_name(pt.name.replace(f"_{fmt}_model", ".pt"))
        if source_pt.is_file():
            variants.append(("PyTorch (.pt)", source_pt, "cpu", "CPU"))
    else:
        if torch.cuda.is_available():
            variants.append(("PyTorch (.pt)", pt, "cuda:0", f"GPU {gpu}, FP32"))
        variants.append(("PyTorch (.pt)", pt, "cpu", "CPU"))
        onnx = pt.with_suffix(".onnx")
        if onnx.is_file():
            variants.append(("ONNX Runtime (.onnx)", onnx, "cpu", "CPU"))
    rows2 = ["| Формат | Устройство | Размер, МБ | Среднее, мс | P95, мс | Максимум, мс | FPS | Память |",
             "|---|---|---|---|---|---|---|---|"]
    for name, path, device, device_text in variants:
        print(f"  {name} на {device} ...")
        r = bench_model(path, device, config, frames, warmup)
        rows2.append(f"| {name} | {device_text} | {r['size']:.1f} | {r['mean']:.1f} | {r['p95']:.1f} | "
                     f"{r['max']:.1f} | {r['fps']:.1f} | {r['memory']} |")

    report = (
        "# Benchmark\n\n"
        f"Видео: `{bcfg['video']}`, {frames} кадров (+{warmup} кадров прогрева не учитываются).\n"
        f"Железо: GPU {gpu}, CPU {platform.processor() or platform.machine()}, "
        f"RAM {psutil.virtual_memory().total / 1024 ** 3:.0f} ГБ. "
        f"torch {torch.__version__}, OpenCV {cv2.__version__}.\n\n"
        "## Полный конвейер по стадиям\n\n"
        + (f"Одна модель `{merged}` (люди, транспорт, СИЗ, дым/огонь)" if merged
           else "Модели: детектор + PPE + дым/огонь")
        + (f" + разлив `{config['spill']['model']}` (сегментация)"
           if config["spill"].get("enabled") and config["spill"].get("method") == "seg" else "")
        + ", tracking, аналитика и сохранение событий; без вывода окна.\n\n"
        + "\n".join(rows1)
        + f"\n\nEnd-to-end: **{1000 / total_mean:.1f} FPS** (среднее время кадра {total_mean:.1f} мс).\n\n"
        "## Основной детектор: исходный формат и ONNX\n\n"
        + "\n".join(rows2)
        + ("\n" if fmt else
           "\n\nTensorRT не использовался: на Windows без отдельной установки TensorRT SDK он недоступен. "
           "ONNX Runtime запускался на CPU (пакет onnxruntime).\n")
    )
    # у объединённой модели свой отчёт, чтобы не затереть замер трёх моделей;
    # у экспортированной (одноплатный компьютер) - свой, по формату: docs/benchmark_rknn.md
    out = PROJECT_ROOT / "docs" / (f"benchmark_{fmt}.md" if fmt
                                    else "benchmark_merged.md" if merged else "benchmark.md")
    out.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Сохранено в {out}")


if __name__ == "__main__":
    main()
