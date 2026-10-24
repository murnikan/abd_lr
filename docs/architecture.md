# Архитектура Industrial Vision

Схема соответствует фактическому коду (модули `src/`, точка запуска `scripts/run_pipeline.py`).

```mermaid
flowchart TD
    SRC["Видеоисточник<br/>файл / USB / RTSP, HTTP"] --> CAP["Video Capture<br/>src/capture/video_capture.py"]

    CAP --> DET["Детектор + ByteTrack<br/>yolo26n.pt (COCO)"]
    CAP --> PPEM["PPE-модель<br/>ppe_E01.pt"]
    CAP --> FSM["Модель дыма и огня<br/>fire_smoke.pt"]

    DET --> ZONE["ZoneMonitor<br/>зоны configs/zones.yaml"]
    DET --> PRES["PresenceMonitor<br/>person_detected"]
    DET --> PPE["PPEMonitor<br/>каска / жилет"]
    PPEM --> PPE
    FSM --> FS["FireSmokeMonitor<br/>дым / огонь"]

    ZONE --> EE["Event Engine<br/>src/events/event_engine.py"]
    PRES --> EE
    PPE --> EE
    FS --> EE
    CAP -. "camera_stream_lost / restored" .-> EE

    EE --> ST["Хранилище<br/>events/ГГГГ/ММ/ДД/id/<br/>event.json + snapshot.jpg"]
    ST --> API["REST API (FastAPI)<br/>src/api/app.py"]
    EE <-. "runtime/status.json<br/>runtime/overrides.json" .-> API

    CAP -.-> LOG["Журналы logs/<br/>application, camera,<br/>ai_events, monitoring"]
    EE -.-> LOG
    MON["SystemMonitor<br/>CPU, RAM, GPU, t°, FPS"] -.-> LOG
```

## Назначение компонентов

| Компонент | Файл | Назначение |
|---|---|---|
| Video Capture | `src/capture/video_capture.py` | Чтение кадров, таймауты, переподключение, события потери/восстановления потока |
| Detector | `src/inference/detector.py` | Обёртка над YOLO: detect/track, единый формат `Detection` |
| Зоны | `src/zones/` | Загрузка полигонов, точка «ноги», проверка попадания |
| Аналитика | `src/analytics/` | Правила событий с подтверждением N из M (`TemporalConfirm`) и cooldown |
| Event Engine | `src/events/event_engine.py` | event_id, время UTC, единый JSON-формат события |
| Хранилище | `src/events/storage.py` | Локальное сохранение событий и снимков, срок хранения |
| REST API | `src/api/app.py` | health, status, events, cameras, изменение порогов и зон |
| Сборка конвейера | `src/pipeline.py` | Создание моделей и аналитики из конфигурации |
| Журналы и мониторинг | `src/logging/`, `src/monitoring/` | Четыре журнала с ротацией, ресурсы, FPS |

## Отказоустойчивость

- Потеря видеопотока: ошибка в `logs/camera.log`, событие `camera_stream_lost`, повтор подключения
  `reliability.reconnect_attempts` раз, при успехе — `camera_stream_restored`.
- Ошибка загрузки или работы модели: понятное исключение `DetectorError`, запись в журнал, остановка
  с сообщением CRITICAL.
- Недоступность API: конвейер и API — разные процессы, события сохраняются локально независимо от API.
- Неверные данные в API (порог вне 0..1, некорректная зона): ответ 422, конвейер не затрагивается.
