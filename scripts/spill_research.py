"""Этап 8: исследовательский эксперимент по разливу (T-14, T-15).

Запуск из корня проекта:  python -m scripts.spill_research
Видео - раздел spill.test_videos в configs/configuration.yaml.
Для каждого ролика: доля площади устойчивого пятна по времени, секунда первого
срабатывания и кадр с наложенной маской в docs/spill/<имя>.jpg.
"""
from __future__ import annotations

import cv2

from src.analytics.spill import SpillDetector
from src.config import PROJECT_ROOT, load_config


def main() -> None:
    cfg = load_config()["spill"]
    out_dir = PROJECT_ROOT / "docs" / "spill"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = ["| Видео | Ожидается | Макс. площадь пятна | Первое срабатывание, с | Результат |",
            "|---|---|---|---|---|"]

    for item in cfg["test_videos"]:
        path = PROJECT_ROOT / item["path"]
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"Не удалось открыть {path}, пропускаю")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        detector = SpillDetector(
            background_frames=int(cfg["background_frames"]), diff_threshold=int(cfg["diff_threshold"]),
            min_area=float(cfg["min_area"]), persist_frames=int(float(cfg["persist_seconds"]) * fps),
            align=bool(cfg.get("align", False)), edge_threshold=float(cfg.get("edge_threshold", 0)),
            floor_from=float(cfg.get("floor_from", 0.0)),
        )
        print(f"Видео {path.name} ...")
        frame_index, max_area, first_hit, best_view = 0, 0.0, None, None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            mask, area = detector.update(frame)
            frame_index += 1
            if mask is None:
                continue
            if detector.is_spill(area) and first_hit is None:
                first_hit = frame_index / fps
            if area >= max_area:
                max_area = area
                overlay = frame.copy()
                overlay[mask > 0] = (0, 0, 255)
                best_view = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
        cap.release()
        if best_view is not None:
            cv2.imwrite(str(out_dir / f"{path.stem}.jpg"), best_view)

        expected = item["expected"]            # spill / none
        hit = first_hit is not None
        passed = hit if expected == "spill" else not hit
        rows.append(f"| {path.name} | {expected} | {max_area:.1%} | "
                    f"{'-' if first_hit is None else f'{first_hit:.1f}'} | {'PASS' if passed else 'FAIL'} |")

    report = ("# Исследование: разлив (фон + устойчивое изменение)\n\n"
              f"Порог разницы {cfg['diff_threshold']}, пятно держится >= {cfg['persist_seconds']} с, "
              f"срабатывание при площади >= {float(cfg['min_area']):.1%} кадра. "
              "Маски наложены на кадры в docs/spill/.\n\n" + "\n".join(rows) + "\n")
    (PROJECT_ROOT / "docs" / "spill_tests.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
