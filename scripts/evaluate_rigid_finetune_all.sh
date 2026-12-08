#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

DATA=datasets/dcombined_rigid_mix/data.yaml
RIGID_DATA=datasets/dcombined_rigid_mix/data_rigid_eval.yaml
ROOT=$(pwd)

for run_dir in runs/detect/runs/pavement/*_rigidmix-ft; do
  checkpoint="$run_dir/weights/best.pt"
  if [ ! -f "$checkpoint" ]; then
    echo "SKIP missing checkpoint: $checkpoint"
    continue
  fi

  name=$(basename "$run_dir")
  echo "EVAL combined: $name"
  .venv-sam/bin/yolo detect val \
    data="$DATA" \
    model="$checkpoint" \
    imgsz=960 \
    device=0 \
    batch=2 \
    workers=0 \
    split=val \
    project="$ROOT/$run_dir" \
    name=eval_combined \
    exist_ok=true \
    plots=false

  echo "EVAL rigid: $name"
  .venv-sam/bin/yolo detect val \
    data="$RIGID_DATA" \
    model="$checkpoint" \
    imgsz=960 \
    device=0 \
    batch=2 \
    workers=0 \
    split=val \
    project="$ROOT/$run_dir" \
    name=eval_rigid \
    exist_ok=true \
    plots=false

  echo "PREDICT rigid: $name"
  .venv-sam/bin/yolo detect predict \
    model="$checkpoint" \
    source=datasets/dcombined_rigid \
    conf=0.25 \
    iou=0.7 \
    imgsz=960 \
    device=0 \
    project="$ROOT/$run_dir" \
    name=predictions_rigid \
    exist_ok=true \
    save_txt=true \
    save_conf=true
done
