# Benchmark

Видео: `data/videos/worker-zone-detection.mp4`, 300 кадров (+20 кадров прогрева не учитываются).
Железо: GPU NVIDIA GeForce GTX 1660, CPU Intel64 Family 6 Model 158 Stepping 10, GenuineIntel, RAM 32 ГБ. torch 2.14.1+cu132, OpenCV 5.0.0.

## Полный конвейер по стадиям

Модели: детектор + PPE + дым/огонь, tracking, аналитика и сохранение событий; без вывода окна.

| Компонент | Среднее, мс | P95, мс | Максимум, мс |
|---|---|---|---|
| Capture (чтение кадра) | 3.0 | 3.3 | 4.3 |
| Preprocessing | 4.1 | 4.4 | 14.0 |
| Inference (все модели) | 31.1 | 34.3 | 39.0 |
| Postprocessing (NMS, tracker, Detection) | 5.9 | 8.3 | 27.8 |
| Event processing (аналитика + event.json) | 0.1 | 0.1 | 9.2 |
| Total pipeline | 44.3 | 49.4 | 65.8 |

End-to-end: **22.6 FPS** (среднее время кадра 44.3 мс).

## Основной детектор: исходный формат и ONNX

| Формат | Устройство | Размер, МБ | Среднее, мс | P95, мс | Максимум, мс | FPS | Память |
|---|---|---|---|---|---|---|---|
| PyTorch (.pt) | GPU NVIDIA GeForce GTX 1660, FP32 | 5.3 | 14.3 | 17.0 | 18.5 | 70.1 | 78 МБ GPU |
| PyTorch (.pt) | CPU | 5.3 | 32.6 | 34.0 | 73.1 | 30.7 | 1332 МБ RAM (процесс) |
| ONNX Runtime (.onnx) | CPU | 9.5 | 105.9 | 152.0 | 233.8 | 9.4 | 1423 МБ RAM (процесс) |

TensorRT не использовался: на Windows без отдельной установки TensorRT SDK он недоступен. ONNX Runtime запускался на CPU (пакет onnxruntime).
