# Одна модель M03 против отдельных моделей на test

Веса: `models/merged_M03.pt`, imgsz=640. Снимки и рамки одни и те же, только ручная разметка источников.

| Источник | Класс | Модель | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|---|
| ppe | helmet | ppe_E02.pt | 0.620 | 0.628 | 0.624 | 0.582 | 0.356 |
| ppe | helmet | merged_M03.pt | 0.594 | 0.575 | 0.584 | 0.589 | 0.374 |
| ppe | vest | ppe_E02.pt | 0.608 | 0.387 | 0.473 | 0.403 | 0.272 |
| ppe | vest | merged_M03.pt | 0.730 | 0.422 | 0.535 | 0.445 | 0.303 |
| fire | fire | fire_smoke.pt | 0.355 | 0.468 | 0.404 | 0.350 | 0.190 |
| fire | fire | merged_M03.pt | 0.485 | 0.434 | 0.458 | 0.424 | 0.226 |
| fire | smoke | fire_smoke.pt | 0.508 | 0.344 | 0.410 | 0.317 | 0.120 |
| fire | smoke | merged_M03.pt | 0.587 | 0.630 | 0.608 | 0.615 | 0.336 |
| fasdd | fire | fire_smoke.pt | 0.911 | 0.800 | 0.852 | 0.901 | 0.621 |
| fasdd | fire | merged_M03.pt | 0.863 | 0.736 | 0.795 | 0.830 | 0.537 |
| fasdd | smoke | fire_smoke.pt | 0.936 | 0.779 | 0.850 | 0.910 | 0.716 |
| fasdd | smoke | merged_M03.pt | 0.850 | 0.680 | 0.756 | 0.800 | 0.523 |
| spill | spill | merged_M03.pt | 0.921 | 0.808 | 0.861 | 0.867 | 0.645 |

Precision и Recall - в точке порога, где F1 максимален (как в scripts.evaluate).

Люди и транспорт не сравниваются: ручной разметки для них в наборе нет.

Время сети на снимок (ultralytics, inference):

- ppe_E02.pt: 3.5 мс
- merged_M03.pt на ppe: 4.1 мс
- fire_smoke.pt: 5.3 мс
- merged_M03.pt на fire: 5.2 мс
- fire_smoke.pt: 3.7 мс
- merged_M03.pt на fasdd: 3.8 мс
- merged_M03.pt на spill: 7.1 мс
