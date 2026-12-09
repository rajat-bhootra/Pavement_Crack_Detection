#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Fetch Git LFS assets (datasets/pavement.zip) when available.
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  if git lfs version >/dev/null 2>&1; then
    git lfs pull || echo "WARN: git lfs pull failed; pavement.zip may be a pointer file" >&2
  else
    echo "WARN: git-lfs is not installed. Install it and run 'git lfs pull' if" >&2
    echo "      datasets/pavement.zip is only a few hundred bytes." >&2
  fi
fi

# Unzip any dataset archive whose folder is missing or empty.
for name in pavement new_ds_prepared homographed campus_dataset; do
  archive="datasets/${name}.zip"
  target="datasets/${name}"
  if [ ! -f "$archive" ]; then
    echo "SKIP missing archive: $archive"
  elif [ -d "$target" ] && [ -n "$(find "$target" -type f -print -quit)" ]; then
    echo "exists  $target"
  else
    echo "unzip   $archive"
    unzip -q "$archive" -d datasets/
  fi
done

# Sanity-check the files the app needs to run.
missing=0
for file in \
  models/mobile_sam.pt \
  runs/detect/runs/pavement/yolov8n_960_crosscountry90_rigidmix-ft/weights/best.pt; do
  if [ ! -f "$file" ]; then
    echo "MISSING $file" >&2
    missing=1
  fi
done

if [ "$missing" -ne 0 ]; then
  echo "Required model files are missing." >&2
  exit 1
fi

echo "Datasets and default model are ready."
