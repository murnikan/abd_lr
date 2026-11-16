# Industrial Vision

Программный модуль технического зрения для промышленного мобильного роботизированного
комплекса. Анализирует видеопоток с камеры и формирует события: человек или транспорт
в опасной зоне, работник без каски или жилета, дым и огонь, потеря видеосигнала.
События сохраняются в JSON со снимком-доказательством и доступны через REST API.

## Возможности

| Функция | Реализация |
|---|---|
| Видеопоток | Файл, USB-камера, RTSP/HTTP; переподключение при потере, события `camera_stream_lost` / `camera_stream_restored` |
| Люди и транспорт | YOLO26n (COCO) + tracking ByteTrack (Track ID) |
| Опасные зоны | Многоугольники в `configs/zones.yaml`; подтверждение 3 из 5 кадров, cooldown 10 с |
| Каска и жилет | Собственная дообученная модель `ppe_E01.pt` (набор SH17) + правило сопоставления с человеком |
| Дым и огонь | Готовая модель YOLO26n (FASDD), подтверждение 15 из 25 кадров |
| Разлив | Исследовательский метод (вычитание фона), в конвейер не включён |
| События | `events/ГГГГ/ММ/ДД/<id>/event.json` + `snapshot.jpg` |
| REST API | FastAPI: `/health`, `/status`, `/events`, `/cameras`, изменение порогов и зон без перезапуска |
| Журналы | `logs/`: application, camera, ai_events, monitoring (CPU, RAM, GPU, температура, FPS); ротация |

Производительность на GTX 1660: весь конвейер (3 модели, tracking, события) — 22,6 FPS
(`docs/benchmark.md`).

## Требования

- Windows 10/11, **Python 3.13** (та же версия, что указана в `requirements.txt`).
- Видеокарта NVIDIA с драйвером, поддерживающим **CUDA 13.2** (проверка: `nvidia-smi`,
  поле `CUDA Version` должно быть не ниже 13.2). Без видеокарты всё работает на CPU, но медленнее.
- ~3 ГБ на диске для окружения (PyTorch с CUDA весит ~2 ГБ).

## Установка

```powershell
git clone https://github.com/murnikan/abd_lr.git
cd abd_lr
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Если PowerShell не даёт активировать окружение («выполнение сценариев отключено»), один раз выполнить
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` и повторить активацию.

`requirements.txt` содержит строку `--extra-index-url https://download.pytorch.org/whl/cu132`,
поэтому PyTorch ставится сразу в версии с CUDA. Проверка:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Должно быть `2.14.1+cu132 True`.

## Модели и видео

Веса моделей и видео не хранятся в Git (`.gitignore`), их нужно положить вручную.

| Файл | Откуда взять |
|---|---|
| `models/yolo26n.pt` | `python -m scripts.download_model` (скачивает официальные веса Ultralytics) |
| `models/ppe_E01.pt` | Скопировать с компьютера, где проводилось обучение, или обучить заново (см. «Обучение») |
| `models/fire_smoke.pt` | [weslleyskah/fire_smoke_box](https://huggingface.co/weslleyskah/fire_smoke_box) → `weights/best.pt`, переименовать. SHA-256: `d2b0be214f45fa01d2044b960c3cb4da4bf65c06a89cf0a1967b0d40e8db4b98` (проверка: `certutil -hashfile models\fire_smoke.pt sha256`) |
| `data/videos/*.mp4` | [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos): `worker-zone-detection.mp4`, `person-bicycle-car-detection.mp4`, `people-detection.mp4` (CC-BY-4.0) |
| `data/videos/fire_smoke/*.mp4` | Ролики с Pexels: огонь и дым, туман, фары, сварка (для `scripts.test_fire_smoke`) |

## Запуск

Все команды выполняются **из корня проекта** с активированным окружением.

**Основной конвейер** (окно с видео; выход — Esc или закрыть окно):

```powershell
python -m scripts.run_pipeline
```

Источник видео задаётся в `configs/configuration.yaml` → `video.source`:
путь к файлу, номер камеры (`"0"`) или адрес потока (`"rtsp://..."`, `"http://..."`).

**REST API** — во втором терминале, параллельно с конвейером:

```powershell
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Документация и проверка запросов: http://127.0.0.1:8000/docs. Пример изменения порога без
перезапуска конвейера — `POST /config/thresholds` с телом `{"inference_confidence": 0.7}`.

**Разметка опасной зоны мышкой** на кадре видео (координаты печатаются в консоль,
их нужно вставить в `configs/zones.yaml`):

```powershell
python -m scripts.pick_zone
```

**Тесты:**

```powershell
python -m pytest -v
```

## Испытания и замеры

| Команда | Что делает | Результат |
|---|---|---|
| `python -m scripts.evaluate_thresholds` | Precision, Recall, F1 детектора людей при разных порогах | `docs/thresholds_person.md` |
| `python -m scripts.evaluate` | Метрики PPE-модели на test | `docs/metrics_E01.md` |
| `python -m scripts.evaluate_ppe` | Точность контроля каски и жилета, включая Balanced accuracy | `docs/ppe_metrics.md` |
| `python -m scripts.test_fire_smoke` | Испытания дыма и огня, hard negatives, задержка события | `docs/fire_smoke_tests.md` |
| `python -m scripts.spill_research` | Исследование разлива | `docs/spill_tests.md` |
| `python -m scripts.export_onnx` | Экспорт детектора в ONNX (нужны `onnx`, `onnxslim`, `onnxruntime`) | `models/yolo26n.onnx` |
| `python -m scripts.benchmark` | Задержка по стадиям (среднее, P95, максимум), сравнение PyTorch GPU/CPU и ONNX | `docs/benchmark.md` |

## Одноплатный компьютер (Orange Pi 5B)

Модели переводятся в формат RKNN и работают на нейроускорителе платы, переобучение не нужно.
Порядок: экспорт `scripts/export_board.sh` (в WSL), архив `python -m scripts.make_board_bundle`,
установка на плате `bash scripts/board_setup.sh`. Подробно - [docs/orangepi.md](docs/orangepi.md).

## Обучение PPE-модели

1. Скачать набор [SH17](https://www.kaggle.com/datasets/mugheesahmad/sh17-dataset-for-ppe-detection)
   (Kaggle, CC BY-NC-SA 4.0) и распаковать в `datasets/raw/sh17/`.
2. `python -m scripts.prepare_ppe_dataset` — 4 класса, разбиение 70/15/15 по фотографам,
   проверка дубликатов, `configs/dataset.yaml`.
3. `python -m scripts.train` — дообучение `yolo26n.pt`, лучшие веса копируются в `models/ppe_E01.pt`
   (на GTX 1660 ~2 ч).

Параметры — `configs/training.yaml`. Описание данных и модели — `docs/dataset_card.md`,
`docs/model_card.md`, журнал экспериментов — `docs/experiments.md`.

## Конфигурация

Основной файл — `configs/configuration.yaml`:

| Раздел | Назначение |
|---|---|
| `video` | Источник, переподключение, ограничение частоты показа `target_fps` |
| `inference` | Основной детектор: модель, порог confidence (0.4), классы COCO |
| `tracking` | Включение и конфигурация трекера |
| `zones` | Файл зон `configs/zones.yaml` |
| `ppe` | Модель СИЗ, порог, минимальный рост человека, подтверждение N из M, отступ от края кадра |
| `fire_smoke` | Модель, пороги огня и дыма, минимальная площадь, подтверждение, тестовые видео |
| `spill` | Параметры исследовательского метода разлива |
| `events` | Подтверждение N из M и cooldown для событий зон, `person_detected` |
| `storage` | Папка событий, срок хранения, сохранение снимков |
| `api`, `logging`, `monitoring`, `reliability` | API, журналы, мониторинг ресурсов, число попыток переподключения |

## Структура проекта

```
configs/      конфигурация (configuration.yaml, zones.yaml, training.yaml, dataset.yaml)
src/capture/  получение видео и переподключение
src/inference/ детектор, формат Detection, отрисовка
src/zones/    геометрия и загрузка зон
src/analytics/ правила событий: зоны, присутствие, СИЗ, дым/огонь, разлив
src/events/   Event Engine и хранилище событий
src/api/      REST API и обмен с конвейером
src/logging/, src/monitoring/  журналы, FPS, ресурсы
src/pipeline.py  сборка компонентов конвейера
scripts/      точки запуска
tests/        автоматические тесты (pytest)
docs/         архитектура, карточки данных и модели, результаты испытаний
```

## Частые проблемы

| Проблема | Решение |
|---|---|
| `torch.cuda.is_available()` = `False` | Установлена CPU-версия torch или старый драйвер. Обновить драйвер NVIDIA; переустановить: `pip uninstall -y torch torchvision`, затем `pip install -r requirements.txt` |
| `nvidia-smi` показывает CUDA ниже 13.2 | Обновить драйвер или поставить torch под CUDA 12.x с [pytorch.org](https://pytorch.org/get-started/locally/) и поменять адрес в первой строке `requirements.txt` |
| `Файл весов не найден` | Положить веса в `models/` (см. «Модели и видео») |
| Ultralytics сам ставит `onnxruntime-gpu` | Не должно происходить; если случилось — `pip uninstall -y onnxruntime-gpu onnxruntime`, затем `pip install onnxruntime` |
| `No module named scripts...` | Запускать из корня проекта через `python -m scripts.<имя>` |

## Лицензии данных и моделей

SH17 — CC BY-NC-SA 4.0 (только некоммерческое использование); модель дыма и огня
weslleyskah/fire_smoke_box — CC-BY-4.0; видео Intel sample-videos — CC-BY-4.0;
Ultralytics YOLO — AGPL-3.0.

## Архитектура

Схема компонентов — `docs/architecture.md`.
