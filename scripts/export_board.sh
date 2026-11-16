#!/usr/bin/env bash
# Экспорт моделей для одноплатного компьютера. Запускается на ПК в Linux x86 (WSL), не на плате:
#   bash scripts/export_board.sh            # RKNN - нейроускоритель Rockchip RK3588/RK3588S
#   bash scripts/export_board.sh ncnn       # NCNN - запасной вариант, процессор ARM
# Результат: папки models/<имя>_rknn_model (или _ncnn_model) рядом с исходными .pt.
# Переобучение не нужно: это те же веса в другом формате (RKNN - с точностью FP16).
# У yolo26 при таком экспорте отключается ветка «без NMS» - рамки отбирает обычный NMS.
set -e

FORMAT="${1:-rknn}"
MODELS="merged_M03 spill_seg"
VENV="${RKNN_VENV:-$HOME/rknn_export}"

cd "$(dirname "$0")/.."

if [ ! -d "$VENV" ]; then
    echo "== Окружение для экспорта: $VENV =="
    python3 -m venv "$VENV"
    . "$VENV/bin/activate"
    pip install --upgrade pip
    # версии - как требует ultralytics для экспорта RKNN (rknn-toolkit2 работает с torch до 2.4)
    pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu
    pip install "ultralytics==8.4.183" "rknn-toolkit2>=2.3.2,<2.5" "onnx>=1.16.1,<1.19.0" "setuptools<82" \
        onnxslim onnxruntime
else
    . "$VENV/bin/activate"
fi

# экспорт идёт во временной папке, чтобы в models/ не оставались промежуточные .onnx
WORK="$(mktemp -d)"
for name in $MODELS; do
    echo "== $name -> $FORMAT =="
    cp "models/$name.pt" "$WORK/"
    if [ "$FORMAT" = "rknn" ]; then
        (cd "$WORK" && yolo export model="$name.pt" format=rknn name=rk3588 imgsz=640)
    else
        (cd "$WORK" && yolo export model="$name.pt" format="$FORMAT" imgsz=640)
    fi
    cp -r "$WORK/${name}_${FORMAT}_model" models/
    echo "Готово: models/${name}_${FORMAT}_model"
done
