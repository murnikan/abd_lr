# Benchmark

Видео: `data/videos/worker-zone-detection.mp4`, 300 кадров (+20 кадров прогрева не учитываются).
Железо: GPU NVIDIA GeForce GTX 1660, CPU Intel64 Family 6 Model 158 Stepping 10, GenuineIntel, RAM 32 ГБ. torch 2.14.1+cu132, OpenCV 5.0.0.

## Полный конвейер по стадиям

Одна модель `models/merged_M02.pt` (люди, транспорт, СИЗ, дым/огонь), tracking, аналитика и сохранение событий; без вывода окна.

| Компонент | Среднее, мс | P95, мс | Максимум, мс |
|---|---|---|---|
| Capture (чтение кадра) | 3.6 | 3.9 | 6.3 |
| Preprocessing | 1.4 | 1.7 | 2.0 |
| Inference (все модели) | 10.2 | 12.5 | 14.9 |
| Postprocessing (NMS, tracker, Detection) | 3.8 | 5.6 | 12.9 |
| Event processing (аналитика + event.json) | 0.1 | 0.0 | 9.2 |
| Total pipeline | 19.2 | 22.6 | 29.4 |

End-to-end: **52.2 FPS** (среднее время кадра 19.2 мс).

## Основной детектор: исходный формат и ONNX

| Формат | Устройство | Размер, МБ | Среднее, мс | P95, мс | Максимум, мс | FPS | Память |
|---|---|---|---|---|---|---|---|
| PyTorch (.pt) | GPU NVIDIA GeForce GTX 1660, FP32 | 5.2 | 14.6 | 17.8 | 78.1 | 68.3 | 68 МБ GPU |
| PyTorch (.pt) | CPU | 5.2 | 29.8 | 32.1 | 91.3 | 33.5 | 1348 МБ RAM (процесс) |

TensorRT не использовался: на Windows без отдельной установки TensorRT SDK он недоступен. ONNX Runtime запускался на CPU (пакет onnxruntime).
