# Benchmark

Видео: `data/videos/worker-zone-detection.mp4`, 300 кадров (+20 кадров прогрева не учитываются).
Железо: GPU NVIDIA GeForce GTX 1660, CPU Intel64 Family 6 Model 158 Stepping 10, GenuineIntel, RAM 32 ГБ. torch 2.14.1+cu132, OpenCV 5.0.0.

## Полный конвейер по стадиям

Одна модель `models/merged_M03.pt` (люди, транспорт, СИЗ, дым/огонь) + разлив `models/spill_seg.pt` (сегментация), tracking, аналитика и сохранение событий; без вывода окна.

| Компонент | Среднее, мс | P95, мс | Максимум, мс |
|---|---|---|---|
| Capture (чтение кадра) | 3.1 | 3.3 | 5.9 |
| Preprocessing | 2.8 | 3.2 | 5.0 |
| Inference (все модели) | 22.4 | 25.0 | 47.5 |
| Postprocessing (NMS, tracker, Detection) | 6.0 | 9.5 | 37.7 |
| Event processing (аналитика + event.json) | 0.1 | 0.1 | 8.9 |
| Total pipeline | 34.5 | 39.6 | 66.0 |

End-to-end: **29.0 FPS** (среднее время кадра 34.5 мс).

## Основной детектор: исходный формат и ONNX

| Формат | Устройство | Размер, МБ | Среднее, мс | P95, мс | Максимум, мс | FPS | Память |
|---|---|---|---|---|---|---|---|
| PyTorch (.pt) | GPU NVIDIA GeForce GTX 1660, FP32 | 5.2 | 14.1 | 17.0 | 20.0 | 70.8 | 77 МБ GPU |
| PyTorch (.pt) | CPU | 5.2 | 32.1 | 34.2 | 101.5 | 31.1 | 1369 МБ RAM (процесс) |

TensorRT не использовался: на Windows без отдельной установки TensorRT SDK он недоступен. ONNX Runtime запускался на CPU (пакет onnxruntime).
