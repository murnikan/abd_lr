"""Окно запуска: выбор видео или фото, повтор видео по кругу, пауза и стоп.

Запуск из корня проекта:  python -m scripts.gui

Видео обрабатывается в отдельном процессе scripts.run_pipeline (своё окно OpenCV),
фото - в scripts.run_photo. Окно запуска передаёт конвейеру паузу, повтор и стоп
через файл runtime/control.json: конвейер проверяет его на каждом кадре.
"""
from __future__ import annotations

import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from src.api.runtime import RUNTIME_DIR, write_control
from src.capture.video_capture import parse_source
from src.config import PROJECT_ROOT, load_config

CONTROL_FILE = RUNTIME_DIR / "control.json"
VIDEO_TYPES = [("Видео", "*.mp4 *.avi *.mkv *.mov"), ("Все файлы", "*.*")]
PHOTO_TYPES = [("Фото", "*.jpg *.jpeg *.png *.bmp"), ("Все файлы", "*.*")]
STOP_WAIT_MS = 5000     # сколько ждать, пока конвейер закроется сам, потом - принудительно


class Launcher:
    def __init__(self, root: tk.Tk):
        self.root = root
        video_cfg = load_config()["video"]
        default = Path(str(parse_source(video_cfg["source"])))
        self.path: Path | None = default if default.is_file() else None
        self.kind = "video"         # что выбрано
        self.run_kind = "video"     # что запущено (можно выбрать другой файл, пока идёт текущий)
        self.process: subprocess.Popen | None = None
        self.paused = False
        self.stop_requested = False
        self.loop = tk.BooleanVar(value=bool(video_cfg.get("loop", True)))

        root.title("Industrial Vision")
        root.resizable(False, False)
        pad = {"padx": 8, "pady": 4}
        self.file_label = tk.Label(root, width=60, anchor="w")
        self.file_label.grid(row=0, column=0, columnspan=3, sticky="w", **pad)
        tk.Button(root, text="Выбрать видео...", width=18, command=self.choose_video).grid(row=1, column=0, **pad)
        tk.Button(root, text="Выбрать фото...", width=18, command=self.choose_photo).grid(row=1, column=1, **pad)
        tk.Checkbutton(root, text="Повторять видео по кругу", variable=self.loop,
                       command=self.loop_changed).grid(row=1, column=2, sticky="w", **pad)
        self.start_button = tk.Button(root, text="Запуск", width=18, command=self.start)
        self.start_button.grid(row=2, column=0, **pad)
        self.pause_button = tk.Button(root, text="Пауза", width=18, command=self.toggle_pause)
        self.pause_button.grid(row=2, column=1, **pad)
        self.stop_button = tk.Button(root, text="Стоп", width=18, command=self.stop)
        self.stop_button.grid(row=2, column=2, **pad)
        self.status = tk.Label(root, anchor="w", fg="gray30")
        self.status.grid(row=3, column=0, columnspan=3, sticky="w", **pad)

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        self.poll()

    def choose_video(self) -> None:
        self.choose("video", VIDEO_TYPES, PROJECT_ROOT / "data" / "videos")

    def choose_photo(self) -> None:
        self.choose("photo", PHOTO_TYPES, PROJECT_ROOT / "data")

    def choose(self, kind: str, types: list, folder: Path) -> None:
        name = filedialog.askopenfilename(filetypes=types, initialdir=folder if folder.is_dir() else PROJECT_ROOT)
        if name:
            self.path, self.kind = Path(name), kind
            self.refresh()

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self) -> None:
        if self.path is None or self.running():
            return
        if self.kind == "video":
            # видео по пути с русскими буквами OpenCV может не открыть - лучше сказать сразу
            if not str(self.path).isascii():
                messagebox.showwarning("Видео", "В пути к видео есть русские буквы - OpenCV может его "
                                                "не открыть. Если окно видео не появится, переложите "
                                                "файл в data/videos.")
            write_control({"paused": False, "loop": self.loop.get(), "stop": False}, CONTROL_FILE)
            args = ["scripts.run_pipeline", "--source", str(self.path), "--control", str(CONTROL_FILE)]
            if not self.loop.get():
                args.append("--once")
        else:
            args = ["scripts.run_photo", str(self.path)]
        self.process = subprocess.Popen([sys.executable, "-m", *args], cwd=PROJECT_ROOT)
        self.run_kind = self.kind
        self.paused = self.stop_requested = False
        self.refresh()

    def toggle_pause(self) -> None:
        if self.running() and self.run_kind == "video":
            self.paused = not self.paused
            write_control({"paused": self.paused}, CONTROL_FILE)
            self.refresh()

    def loop_changed(self) -> None:
        if self.running() and self.run_kind == "video":
            write_control({"loop": self.loop.get()}, CONTROL_FILE)   # меняется на ходу

    def stop(self) -> None:
        if not self.running():
            return
        if self.run_kind == "video":
            write_control({"stop": True}, CONTROL_FILE)   # конвейер закроется сам и сохранит статус
            self.stop_requested = True
            self.root.after(STOP_WAIT_MS, self.kill_if_running)
        else:
            self.process.terminate()

    def kill_if_running(self) -> None:
        if self.running():
            self.process.terminate()

    def close(self) -> None:
        self.stop()
        self.root.destroy()

    def poll(self) -> None:
        """Раз в 0.3 с: не закрылось ли окно видео или фото."""
        self.refresh()
        self.root.after(300, self.poll)

    def refresh(self) -> None:
        kind = "Видео" if self.kind == "video" else "Фото"
        self.file_label.config(text=f"{kind}: {self.path}" if self.path else "Файл не выбран")
        running = self.running()
        if not running:
            self.paused = self.stop_requested = False
        video_running = running and self.run_kind == "video"
        self.start_button.config(state="disabled" if running or self.path is None else "normal")
        self.pause_button.config(state="normal" if video_running else "disabled",
                                 text="Продолжить" if self.paused else "Пауза")
        self.stop_button.config(state="normal" if running else "disabled")
        if self.stop_requested and running:
            text = "Останавливается..."
        elif video_running:
            text = "Пауза" if self.paused else "Идёт обработка видео (Esc в окне видео - выход)"
        elif running:
            text = "Фото обработано: закройте окно фото или нажмите любую клавишу в нём"
        else:
            text = "Готово к запуску"
        self.status.config(text=text)


def main() -> None:
    root = tk.Tk()
    Launcher(root)
    root.mainloop()


if __name__ == "__main__":
    main()
