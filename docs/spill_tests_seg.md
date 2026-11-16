# Испытания разлива моделью (method seg)

Модель: `models/spill_seg.pt`, класс oil, порог 0.5, min_area 0.005, только пол (ниже 0.4 высоты кадра), подтверждение 15 из 25 кадров.

| Видео | Ожидается | Кадров с разливом | События (секунда видео) | Результат |
|---|---|---|---|---|
| oil_spill.mp4 | spill | 0/478 | нет | FAIL |
| spill_flood.mp4 | spill | 0/934 | нет | FAIL |
| puddle.mp4 | spill | 4/155 | нет | FAIL |
| water_tube.mp4 | spill | 45/331 | нет | FAIL |
| blue_spill.mp4 | spill | 0/466 | нет | FAIL |
| no_spill.mp4 | none | 0/631 | нет | PASS |
| dataset_demo.mp4 | spill | 884/2850 | spill_detected @ 4.6, spill_detected @ 21.6, spill_detected @ 34.6, spill_detected @ 59.6, spill_detected @ 75.6, spill_detected @ 86.6, spill_detected @ 101.6, spill_detected @ 113.6 | PASS |
| oil_spill_real.mp4 | spill | 796/922 | spill_detected @ 11.9 | PASS |
| oil_spill_drops.mp4 | spill | 53/199 | spill_detected @ 9.1 | PASS |
