# Model Card: ppe_E01

| Поле | Значение |
|---|---|
| **Модель** | YOLO26n (Ultralytics 8.4.183), исходный checkpoint `yolo26n.pt` (COCO), дообучение (fine-tuning). Веса: `models/ppe_E01.pt` (в Git не хранятся, получить: `python -m scripts.train`) |
| **Задача** | Object detection (bbox), 4 класса: person, helmet, vest, head |
| **Вход** | Изображение BGR (OpenCV), letterbox до 640×640 внутри ultralytics |
| **Данные** | `docs/dataset_card.md`, статистика `docs/dataset_stats.md` |
| **Обучение** | epochs=50, batch=16, imgsz=640, patience=15 (ранняя остановка не сработала), optimizer и learning rate - auto (ultralytics), augmentation - стандартная ultralytics (mosaic, flip, HSV). FP32: AMP автоматически отключён ultralytics для GTX 16xx. Время обучения 2 ч 5 мин. Полная конфигурация: `runs/ppe/E01/args.yaml` |
| **Метрики (test)** | mAP@0.5 = 0.634, mAP@0.5:0.95 = 0.447, P = 0.717, R = 0.602, F1 = 0.655. По классам mAP@0.5: person 0.869, head 0.846, helmet 0.507, vest 0.313. P и R - в точке порога confidence с максимальным F1. Подробно: `docs/metrics_E01.md` |
| **Производительность** | NVIDIA GeForce GTX 1660 6 ГБ, FP32: preprocess 0.6 мс, inference 3.6 мс, postprocess 1.1 мс на изображение при пакетной оценке (batch 16) |
| **Ограничения** | Слабые классы helmet (Recall 0.46) и vest (mAP@0.5 0.31) из-за малого числа примеров в train (636 и 385). Каски на фото часто мелкие. Test ниже val на ~0.1 mAP@0.5 (новые фотографы и сцены). Обучена на фотографиях, а не на кадрах видеопотока камеры |
| **Применение** | Контроль СИЗ: проверка наличия каски и жилета у обнаруженного человека |