#!/usr/bin/env bash
# Установка проекта на Orange Pi 5B (RK3588S, Ubuntu 22.04/24.04 arm64 с ядром Rockchip).
# Запуск из корня проекта:  bash scripts/board_setup.sh
# Что делает: ставит системные пакеты, создаёт .venv, ставит зависимости, кладёт библиотеку
# нейроускорителя librknnrt.so нужной версии и создаёт configs/local.yaml с моделями RKNN.
# Повторный запуск безопасен: готовые шаги пропускаются.
set -e

RKNN_VERSION="2.3.2"      # версия rknn-toolkit2, которой экспортированы модели (scripts/export_rknn.sh)
LIB="/usr/lib/librknnrt.so"

cd "$(dirname "$0")/.."

echo "== 1/5 Системные пакеты =="
sudo apt-get update
# build-essential и python3-dev - на случай, если какой-то пакет Python придётся собирать на плате;
# библиотеки libxcb - для окна OpenCV (иначе «Could not load the Qt platform plugin xcb»)
sudo apt-get install -y python3-venv python3-pip python3-tk python3-dev build-essential \
    libgl1 libglib2.0-0 v4l-utils wget \
    libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
    libxcb-render-util0 libxcb-xinerama0 libxcb-shape0

echo "== 2/5 Окружение Python и зависимости =="
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-board.txt

echo "== 3/5 Библиотека нейроускорителя librknnrt.so $RKNN_VERSION =="
if grep -a -q "librknnrt version: $RKNN_VERSION" "$LIB" 2>/dev/null; then
    echo "Уже стоит нужная версия."
else
    wget -O /tmp/librknnrt.so \
        "https://github.com/airockchip/rknn-toolkit2/raw/v$RKNN_VERSION/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so"
    # прежняя библиотека не удаляется, а сохраняется рядом
    [ -f "$LIB" ] && sudo cp "$LIB" "$LIB.before_$RKNN_VERSION"
    sudo cp /tmp/librknnrt.so "$LIB"
    sudo ldconfig
fi
# доступ к нейроускорителю без sudo (вступает в силу после повторного входа в систему)
sudo usermod -aG video,render "$USER" || true

echo "== 4/5 configs/local.yaml: модели RKNN вместо .pt =="
if [ -f configs/local.yaml ]; then
    echo "configs/local.yaml уже есть, не трогаю."
else
    cat > configs/local.yaml <<'EOF'
# Правки конфигурации для этой платы; накладываются поверх configuration.yaml (см. src/config.py)
inference:
  merged_model: "models/merged_M03_rknn_model"   # одна модель на нейроускорителе (NPU)
spill:
  model: "models/spill_seg_rknn_model"
EOF
    echo "Создан configs/local.yaml"
fi

echo "== 5/5 Проверка =="
echo -n "Драйвер нейроускорителя: "
sudo cat /sys/kernel/debug/rknpu/version 2>/dev/null || echo "не найден (нужен образ с ядром Rockchip)"
python - <<'EOF'
import numpy as np
from src.config import load_config
from src.inference.detector import Detector
config = load_config()
model = config["inference"]["merged_model"]
detector = Detector(model, confidence=0.4, image_size=int(config["inference"]["image_size"]))
detector.predict(np.zeros((480, 640, 3), np.uint8))
print(f"Модель {model} загружена и отработала кадр: {detector.last_speed}")
EOF
echo
echo "Готово. Дальше:"
echo "  source .venv/bin/activate"
echo "  python -m scripts.benchmark                       # скорость на плате -> docs/benchmark_rknn.md"
echo "  python -m scripts.run_pipeline --source data/videos/street.mp4"
