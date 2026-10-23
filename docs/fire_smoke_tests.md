# Испытания дыма и огня

Модель: `models/fire_smoke.pt`, пороги: fire 0.5, smoke 0.4, min_area 0.001, подтверждение 15 из 25 кадров.
Задержка = секунда события минус секунда, с которой признак хорошо виден (visible_from). Hard negative (expected none) проходит, если событий нет.

| Видео | Ожидается | Кадров с огнём | Кадров с дымом | События (секунда видео) | Задержка, с | Результат |
|---|---|---|---|---|---|---|
| fire_smoke.mp4 | smoke | 1128/3132 | 3121/3132 | smoke_detected @ 0.8, fire_detected @ 45.2, fire_detected @ 92.2 | 0.8 | PASS |
| fire_smoke.mp4 | fire | 1128/3132 | 3121/3132 | smoke_detected @ 0.8, fire_detected @ 45.2, fire_detected @ 92.2 | 4.2 | PASS |
| fog.mp4 | none | 0/1234 | 0/1234 | нет | - | PASS |
| headlights_fog.mp4 | none | 0/357 | 0/357 | нет | - | PASS |
| welding.mp4 | none | 24/341 | 10/341 | нет | - | PASS |
