#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-${PAVEMENT_PORT:-8000}}"
export PAVEMENT_PORT="$PORT"

if [ "${PAVEMENT_DOWNLOAD_SAM:-1}" = "1" ]; then
  python scripts/download_models.py --sam || echo "WARN: MobileSAM download failed; set MOBILESAM_URL or provide models/mobile_sam.pt"
fi

if [ -n "${PAVEMENT_DEFAULT_MODEL_URL:-}" ]; then
  python scripts/download_models.py --yolo-url "$PAVEMENT_DEFAULT_MODEL_URL" ${PAVEMENT_DEFAULT_MODEL_DEST:+--yolo-dest "$PAVEMENT_DEFAULT_MODEL_DEST"} || echo "WARN: YOLO model download failed"
fi

exec uvicorn backend.app.main:app --host "${PAVEMENT_HOST:-0.0.0.0}" --port "$PORT"
