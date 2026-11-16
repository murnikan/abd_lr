"""Сборка архива проекта для переноса на одноплатный компьютер (Orange Pi 5B).

Запуск из корня проекта:  python -m scripts.make_board_bundle
Результат: runs/board/abd_lr_board.tar (переносится на плату флешкой или по сети, см. docs/orangepi.md).

В архив попадают:
- код и конфигурация - все файлы проекта, кроме перечисленных в .gitignore;
- модели для платы (RKNN, NCNN) и исходные .pt для сравнения скорости;
- тестовые видео data/videos.
Наборы данных, окружение .venv и события в архив не идут.
"""
from __future__ import annotations

import io
import subprocess
import tarfile
from pathlib import Path

from src.config import PROJECT_ROOT

ROOT_NAME = "abd_lr"                      # имя папки проекта внутри архива
MODELS = ["merged_M03_rknn_model", "spill_seg_rknn_model", "merged_M03_ncnn_model", "spill_seg_ncnn_model",
          "merged_M03.pt", "spill_seg.pt"]


def project_files() -> list[Path]:
    """Файлы проекта, которые видит git: отслеживаемые и новые, без игнорируемых."""
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=PROJECT_ROOT,
                         capture_output=True, check=True).stdout.decode("utf-8")
    return [PROJECT_ROOT / name for name in out.split("\0") if name and (PROJECT_ROOT / name).is_file()]


def add_file(tar: tarfile.TarFile, path: Path) -> None:
    """Кладёт файл в архив. У скриптов .sh окончания строк приводятся к LF, иначе Linux их не запустит."""
    name = f"{ROOT_NAME}/{path.relative_to(PROJECT_ROOT).as_posix()}"
    if path.suffix == ".sh":
        data = path.read_bytes().replace(b"\r\n", b"\n")
        info = tarfile.TarInfo(name)
        info.size, info.mode, info.mtime = len(data), 0o755, int(path.stat().st_mtime)
        tar.addfile(info, io.BytesIO(data))
    else:
        tar.add(path, arcname=name)


def main() -> None:
    files = project_files()
    missing = []
    for model in MODELS:
        path = PROJECT_ROOT / "models" / model
        if path.is_dir():
            files += [f for f in path.rglob("*") if f.is_file()]
        elif path.is_file():
            files.append(path)
        else:
            missing.append(model)
    files += [f for f in (PROJECT_ROOT / "data" / "videos").rglob("*") if f.is_file()]

    out = PROJECT_ROOT / "runs" / "board" / "abd_lr_board.tar"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w") as tar:      # без сжатия: видео и модели почти не сжимаются
        for path in files:
            add_file(tar, path)
    print(f"Файлов: {len(files)}, размер {out.stat().st_size / 1024 ** 2:.0f} МБ")
    if missing:
        print(f"Нет в models/ (не попали в архив): {missing}. RKNN и NCNN делает scripts/export_board.sh")
    print(f"Сохранено в {out}")


if __name__ == "__main__":
    main()
