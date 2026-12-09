---
title: Pavement AI
sdk: docker
app_port: 8000
pinned: false
---
# Pavement AI — Crack Detection, Segmentation & Measurement

Pavement AI is a local-first web app and CV pipeline for road-surface inspection. It takes a road image, rectifies the road plane into a bird’s-eye view (BEV), detects pavement distress with YOLOv8, segments each detection with MobileSAM, and estimates physical measurements when calibration is provided.

It is designed to work in two ways:

- **Use the hosted demo site** (recommended for quick try-out): upload an image and get the output without installing dependencies.
- **Clone and run locally** (recommended for development/research): full control, your own GPU/CPU, your own models and datasets.

> Public demo note: free CPU hosting is for demonstration and will be slower than a local GPU setup. For best performance and private data, run locally.

## What it does

**Pipeline**

```text
Road image
  -> Manual/automatic homography (BEV)
  -> YOLOv8 detection (D00/D10/D20/D40)
  -> MobileSAM box-prompt segmentation
  -> Skeleton + measurement
  -> Visual results + CSV/JSON report
```

**Classes (RDD-style)**

| ID | Class | Typical measurement |
|---|---|---|
| D00 | Longitudinal crack | length / width / area |
| D10 | Transverse crack | length / width / area |
| D20 | Alligator crack | area / network extent |
| D40 | Pothole | area / equivalent diameter |

## Use the hosted demo (no install)

If a public demo is deployed (Hugging Face Space / Docker host), open the site URL and:

1. Upload a road image (or use a sample image if provided).
2. Set homography (manual 4-point is the reliable mode).
3. Run detection, segmentation, and measurement.
4. Download CSV/JSON report.

The hosted demo is intended for lightweight evaluation. It may have upload/rate limits, CPU-only speed, and temporary storage.

## Run locally (clone from GitHub)

### Prerequisites

- Python 3.10+ (3.12 recommended)
- Node.js 20+ (for frontend dev/build)
- Git
- Optional: NVIDIA GPU + CUDA-compatible PyTorch for faster inference

### 1. Clone

```bash
git clone <your-repo-url>
cd Pavement_Crack_Detection
```

### 2. Python environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

For development/tests:

```bash
pip install -e ".[dev]"
```

GPU note: if you need CUDA, install the correct PyTorch build for your system first, then install the project.

### 3. Download model weights (not stored in git)

MobileSAM checkpoint:

```bash
python scripts/download_models.py --sam
```

YOLO checkpoint (default model): place the trained `best.pt` at the expected path, or download from a release/model URL.

```bash
python scripts/download_models.py --yolo-url "<direct-url-to-best.pt>"
```

Expected default path:

```text
runs/detect/runs/pavement/yolov8n_960_crosscountry90_rigidmix-ft/weights/best.pt
```

You can also point to another model with env vars:

```bash
export PAVEMENT_DEFAULT_MODEL=yolov8n_960_crosscountry90_rigidmix-ft
export PAVEMENT_MODEL_DIR=runs/detect/runs/pavement
```

### 4. Run backend

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Run frontend

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173.

### Production-style local run (single server)

```bash
cd frontend && npm ci && npm run build && cd ..
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

FastAPI serves `frontend/dist` automatically when present.

## Configuration

Copy `.env.example` values into your shell/`.env` (or host platform settings):

| Variable | Default | Purpose |
|---|---:|---|
| `PAVEMENT_HOST` | `0.0.0.0` | bind host |
| `PAVEMENT_PORT` | `8000` | bind port |
| `PAVEMENT_DATA_DIR` | `backend/data` | analysis storage |
| `PAVEMENT_DEFAULT_MODEL` | `yolov8n_960_crosscountry90_rigidmix-ft` | default YOLO model |
| `PAVEMENT_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:0` |
| `PAVEMENT_MAX_UPLOAD_MB` | `25` | upload size limit |
| `PAVEMENT_RETENTION_DAYS` | `30` | auto-cleanup for old analyses |
| `PAVEMENT_CORS_ORIGINS` | local dev origins | comma-separated allowed origins |
| `PAVEMENT_PUBLIC_DEMO` | `false` | enable demo-safe behavior |

## API (main endpoints)

- `GET /api/health` — device/model/SAM status
- `GET /api/models` — available models
- `POST /api/upload` — upload image
- `POST /api/analysis/{id}/homography/manual` — manual 4-point BEV
- `POST /api/analysis/{id}/homography/automatic` — automatic lane-based BEV
- `POST /api/analysis/{id}/detection` — YOLO detection
- `POST /api/analysis/{id}/segmentation` — MobileSAM segmentation
- `POST /api/analysis/{id}/measurement` — build results
- `POST /api/analysis/{id}/run` — full pipeline
- `GET /api/analysis/{id}/report/csv` — CSV report
- `GET /api/analysis/{id}/report/json` — JSON report

## Models and datasets

- **Model weights are not committed** (`*.pt` ignored). Use `scripts/download_models.py` or your own release/model storage.
- **Datasets/images are not committed** (`datasets/**/images`, `datasets/**/labels`, zips ignored). See `datasets/README.md`.
- Keep only small metadata/fixtures in git.

## Project structure

```text
backend/                    FastAPI app, routes, services, storage
frontend/                   React + Vite + Tailwind/shadcn UI
crack_analysis/             Core CV pipeline (YOLO/SAM/measurement/reporting)
src/automatic_homography_tool/  Automatic lane homography
scripts/                    Training/evaluation/model-download helpers
docs/                       Deployment and project docs
models/                     Local model weights (gitignored)
datasets/                   Local datasets (images/labels ignored)
```

## Training / evaluation (optional)

These commands are for local research/training environments with datasets and GPU available.

```bash
# fine-tune all configured models
bash scripts/train_rigid_finetune_all.sh

# evaluate fine-tuned runs
bash scripts/evaluate_rigid_finetune_all.sh

# single model prediction
.venv-sam/bin/yolo detect predict \
  model=runs/pavement/<name>_rigidmix-ft/weights/best.pt \
  source=datasets/dcombined_rigid_mix/images/val \
  conf=0.25 iou=0.7 imgsz=960 device=0
```

## Free deployment (recommended)

Use a single **Hugging Face Docker Space (CPU Basic)** for a free public demo:

- Build frontend and serve it from FastAPI in one container.
- Download required model weights during build/startup (or mount secrets/artifacts).
- Set `PAVEMENT_DEVICE=cpu`, low upload limits, and retention cleanup.
- Expect slower inference than local GPU.

See `docs/deployment.md` for the deployment checklist and Docker notes.

## Important limitations

- Homography assumes a planar road region; bad corners or strong distortion reduce measurement accuracy.
- Physical measurements require correct real-world calibration (width/length). Uncalibrated results should be treated as pixel measurements.
- MobileSAM is used as a pretrained promptable segmenter (not crack-mask fine-tuned).
- Small/rare classes and domain shift can reduce detection quality.
- The rigid holdout evaluation set is small; treat reported gains as indicative, not definitive.

## Development checks

```bash
pytest backend/tests -q
cd frontend && npm run build
```

## License / data note

Use only road images and datasets you have rights to share. Do not commit private datasets, secrets, or large model binaries to the repository.
