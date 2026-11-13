# Испытания дыма и огня

Модель: `models/merged_M02.pt`, пороги: fire 0.5, smoke 0.4, min_area 0.001, подтверждение 15 из 25 кадров.
Задержка = секунда события минус секунда, с которой признак хорошо виден (visible_from). Hard negative (expected none) проходит, если событий нет.

| Видео | Ожидается | Кадров с огнём | Кадров с дымом | События (секунда видео) | Задержка, с | Результат |
|---|---|---|---|---|---|---|
| fire_smoke.mp4 | smoke | 351/3132 | 3046/3132 | smoke_detected @ 0.8, smoke_detected @ 28.4, smoke_detected @ 43.0, fire_detected @ 65.1, fire_detected @ 92.3 | 0.8 | PASS |
| fire_smoke.mp4 | fire | 351/3132 | 3046/3132 | smoke_detected @ 0.8, smoke_detected @ 28.4, smoke_detected @ 43.0, fire_detected @ 65.1, fire_detected @ 92.3 | 24.1 | PASS |
| fog.mp4 | none | 0/1234 | 0/1234 | нет | - | PASS |
| headlights_fog.mp4 | none | 0/357 | 0/357 | нет | - | PASS |
| welding.mp4 | none | 0/341 | 0/341 | нет | - | PASS |
