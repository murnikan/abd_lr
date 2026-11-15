# Benchmark

Видео: `data/videos/worker-zone-detection.mp4`, 300 кадров (+20 кадров прогрева не учитываются).
Железо: GPU NVIDIA GeForce GTX 1660, CPU Intel64 Family 6 Model 158 Stepping 10, GenuineIntel, RAM 32 ГБ. torch 2.14.1+cu132, OpenCV 5.0.0.

## Полный конвейер по стадиям

Одна модель `models/merged_M03.pt` (люди, транспорт, СИЗ, дым/огонь), tracking, аналитика и сохранение событий; без вывода окна.

| Компонент | Среднее, мс | P95, мс | Максимум, мс |
|---|---|---|---|
| Capture (чтение кадра) | 3.6 | 4.2 | 4.8 |
| Preprocessing | 1.5 | 1.7 | 2.2 |
| Inference (все модели) | 10.5 | 12.8 | 14.2 |
| Postprocessing (NMS, tracker, Detection) | 4.1 | 6.0 | 14.8 |
| Event processing (аналитика + event.json) | 0.1 | 0.1 | 9.4 |
| Total pipeline | 19.9 | 23.6 | 31.1 |

End-to-end: **50.4 FPS** (среднее время кадра 19.9 мс).

## Основной детектор: исходный формат и ONNX

| Формат | Устройство | Размер, МБ | Среднее, мс | P95, мс | Максимум, мс | FPS | Память |
|---|---|---|---|---|---|---|---|
| PyTorch (.pt) | GPU NVIDIA GeForce GTX 1660, FP32 | 5.2 | 14.7 | 16.7 | 42.1 | 68.1 | 68 МБ GPU |
| PyTorch (.pt) | CPU | 5.2 | 31.8 | 32.7 | 39.6 | 31.4 | 1351 МБ RAM (процесс) |

TensorRT не использовался: на Windows без отдельной установки TensorRT SDK он недоступен. ONNX Runtime запускался на CPU (пакет onnxruntime).
