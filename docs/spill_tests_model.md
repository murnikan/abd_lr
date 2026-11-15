# Испытания разлива моделью

Модель: `models/merged_M03.pt`, класс spill, порог 0.4, min_area 0.005, подтверждение 15 из 25 кадров.

| Видео | Ожидается | Кадров с разливом | События (секунда видео) | Результат |
|---|---|---|---|---|
| oil_spill.mp4 | spill | 0/478 | нет | FAIL |
| spill_flood.mp4 | spill | 0/934 | нет | FAIL |
| puddle.mp4 | spill | 0/155 | нет | FAIL |
| water_tube.mp4 | spill | 0/331 | нет | FAIL |
| blue_spill.mp4 | spill | 0/466 | нет | FAIL |
| no_spill.mp4 | none | 0/631 | нет | PASS |
| dataset_demo.mp4 | spill | 2603/2850 | spill_detected @ 1.6, spill_detected @ 32.6, spill_detected @ 59.6, spill_detected @ 95.6, spill_detected @ 105.6 | PASS |
