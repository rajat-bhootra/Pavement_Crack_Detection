#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

DATA=datasets/dcombined_rigid_mix/data.yaml
PROJECT=runs/pavement
EPOCHS=40
MODELS=(
  yolov8n_960-2
  yolov8n_960_crosscountry90
  yolov8n_960_india90
  yolov8n_960_multicountry
  yolov8n_baseline-2
  yolov8n_bev_finetune-2
  yolov8n_hard_negative_v1
  yolov8s_960
)

for source_name in "${MODELS[@]}"; do
  source_checkpoint="runs/detect/runs/pavement/${source_name}/weights/best.pt"
  run_dir="runs/detect/runs/pavement/${source_name}_rigidmix-ft"

  if [ ! -f "$source_checkpoint" ]; then
    echo "SKIP missing checkpoint: $source_checkpoint"
    continue
  fi

  if [ -d "$run_dir" ]; then
    rm -rf "$run_dir"
  fi

  echo "TRAIN ${source_name} -> ${source_name}_rigidmix-ft"
  .venv-sam/bin/yolo detect train \
    data="$DATA" \
    model="$source_checkpoint" \
    epochs="$EPOCHS" \
    patience=15 \
    batch=2 \
    imgsz=960 \
    device=0 \
    workers=0 \
    project="$PROJECT" \
    name="${source_name}_rigidmix-ft" \
    exist_ok=false \
    pretrained=true \
    seed=42 \
    deterministic=true \
    amp=true \
    optimizer=auto \
    lr0=0.0005 \
    lrf=0.01 \
    mosaic=0.3 \
    close_mosaic=5 \
    hsv_h=0.01 \
    hsv_s=0.3 \
    hsv_v=0.3 \
    degrees=5 \
    translate=0.05 \
    scale=0.3 \
    fliplr=0.5 \
    flipud=0.2 \
    copy_paste=0
done
