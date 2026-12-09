# Pavement AI — Crack Detection, Segmentation & Measurement

Pavement AI is a local-first web app and computer-vision pipeline for road-surface
inspection. It takes a road image, rectifies the road plane into a bird's-eye view
(BEV), detects pavement distress with YOLOv8, segments each detection with MobileSAM,
and estimates physical measurements when calibration is provided.

The intended way to use this project is to **clone the repository and run it
locally**. Trained model weights and dataset archives are stored in the repository
(via Git LFS), so a fresh clone is self-contained.

## Quick start (Linux/macOS)

> Windows: use **WSL2 (Ubuntu)** and run the same commands.

```bash
# 1. System tools (Ubuntu/Debian)
sudo apt-get update
sudo apt-get install -y git git-lfs python3 python3-venv python3-pip unzip libgl1 libglib2.0-0

# 2. Node.js 20+ (Ubuntu/Debian, NodeSource)
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt-get install -y nodejs

# 3. Clone with Git LFS enabled
git lfs install
git clone https://github.com/rajat-bhootra/Pavement_Crack_Detection.git
cd Pavement_Crack_Detection
git lfs pull

# 4. Unzip the bundled datasets
bash scripts/setup_from_clone.sh

# 5. Python environment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"

# 6. Terminal A: backend
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# 7. Terminal B: frontend
cd frontend
npm ci
npm run dev
```

Open **http://localhost:5173**.

For a single-server run (frontend built once and served by FastAPI):

```bash
cd frontend && npm ci && npm run build && cd ..
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**.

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

## Requirements

| Tool | Version | Why |
|---|---|---|
| Git | any recent | clone + installs `mobile_sam` from a git URL |
| Git LFS | any recent | required to download model weights and `datasets/pavement.zip` |
| Python | 3.10–3.12 (3.12 recommended) | backend + CV pipeline |
| Node.js + npm | 20+ | frontend build/dev server |
| unzip | any | restore bundled datasets |
| libgl1 / libglib2.0-0 | system | OpenCV runtime (Linux) |

Disk: allow ~2–3 GB (Python environment, models, extracted datasets).
RAM: 2 GB+ for CPU inference. An NVIDIA GPU is optional and only speeds things up.

### Install the tools by OS

**Ubuntu / Debian**

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs python3 python3-venv python3-pip unzip libgl1 libglib2.0-0

# Node.js 20
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt-get install -y nodejs
```

**macOS (Homebrew)**

```bash
brew install git git-lfs python node unzip
```

**Windows**

Install WSL2 with Ubuntu, then run the Ubuntu commands above inside WSL.

## Step-by-step setup

### 1. Install Git LFS

```bash
git lfs install
```

This is required. Without Git LFS, the model weights and `datasets/pavement.zip`
are downloaded as small pointer files and the app will not work.

### 2. Clone the repository

```bash
git clone https://github.com/rajat-bhootra/Pavement_Crack_Detection.git
cd Pavement_Crack_Detection
```

If Git LFS is installed before cloning, the large files are fetched
automatically. To fetch them explicitly (or repair an older clone):

```bash
git lfs pull
```

### 3. Restore datasets

```bash
bash scripts/setup_from_clone.sh
```

This pulls LFS assets and unzips any missing dataset folder. The manual
equivalent is:

```bash
cd datasets
unzip pavement.zip
unzip new_ds_prepared.zip
unzip homographed.zip
unzip campus_dataset.zip
cd ..
```

The archives extract to `datasets/<name>/`. Do **not** unzip into a nested
`datasets/datasets/` directory.

### 4. Create the Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

This installs FastAPI, PyTorch, Ultralytics (YOLOv8), OpenCV, and MobileSAM.
It needs internet access and may take several minutes.

GPU (optional): install the CUDA build of PyTorch for your driver **before**
`pip install -e .`:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

CPU-only (Linux): to avoid downloading large CUDA wheels, install CPU wheels first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### 5. Model weights

No download step is needed. The repository contains:

- `models/mobile_sam.pt`
- every trained model at `runs/detect/runs/pavement/<model>/weights/best.pt`

The default model is:

```text
runs/detect/runs/pavement/yolov8n_960_crosscountry90_rigidmix-ft/weights/best.pt
```

To use another trained model, set environment variables before starting the
backend:

```bash
export PAVEMENT_DEFAULT_MODEL=yolov8n_960_crosscountry90_rigidmix-ft
export PAVEMENT_MODEL_DIR=runs/detect/runs/pavement
```

### 6. Run the backend

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Verify it is healthy:

```bash
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool
```

Look for `"status": "ok"`, `"checkpoint_present": true`, and at least one model
with `"has_checkpoint": true`.

### 7. Run the frontend (development)

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open **http://localhost:5173**. The Vite dev server proxies `/api` and `/files`
to `http://127.0.0.1:8000`.

### 8. Production-style single server (optional)

```bash
cd frontend
npm ci
npm run build
cd ..
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

FastAPI serves `frontend/dist` automatically when it exists. Open
**http://localhost:8000**.

## Using the app

1. Upload a road image.
2. Set the road plane with the 4-point manual homography (most reliable mode), or
   try automatic lane-based homography.
3. Run YOLO detection.
4. Run MobileSAM segmentation.
5. Build results (skeleton + measurements).
6. Download the CSV or JSON report.

The first detection on CPU is slower because the model is loaded lazily; keep the
backend process running for subsequent requests.

## Verify files after cloning

```bash
# Large files should be real sizes, not ~130-byte pointers
ls -lh models/mobile_sam.pt
ls -lh datasets/pavement.zip
ls -lh runs/detect/runs/pavement/yolov8n_960_crosscountry90_rigidmix-ft/weights/best.pt

# List LFS-managed files
git lfs ls-files | head
```

If any file is only a few hundred bytes, Git LFS did not fetch it. Run:

```bash
git lfs install
git lfs pull
```

## Configuration

The backend reads plain environment variables. `.env.example` is a template; uvicorn
does **not** load it automatically. Export variables in your shell or load them:

```bash
set -a
source .env
set +a
```

| Variable | Default | Purpose |
|---|---:|---|
| `PAVEMENT_HOST` | `0.0.0.0` | bind host |
| `PAVEMENT_PORT` | `8000` | bind port |
| `PAVEMENT_DATA_DIR` | `backend/data` | analysis storage |
| `PAVEMENT_DEFAULT_MODEL` | `yolov8n_960_crosscountry90_rigidmix-ft` | default YOLO model |
| `PAVEMENT_MODEL_DIR` | `runs/detect/runs/pavement` | model directory |
| `PAVEMENT_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:0` |
| `PAVEMENT_MAX_UPLOAD_MB` | `25` | upload size limit |
| `PAVEMENT_RETENTION_DAYS` | `30` | cleanup for old analyses |
| `PAVEMENT_CORS_ORIGINS` | local dev origins | comma-separated allowed origins |

## Troubleshooting

| Problem | Fix |
|---|---|
| `git-lfs: command not found` | install Git LFS, then `git lfs install` |
| Model files or `pavement.zip` are ~130 bytes | `git lfs install && git lfs pull` |
| `ERROR: Unable to find git` during `pip install` | install Git; `mobile_sam` is installed from a git URL |
| `ImportError: libGL.so.1` | `sudo apt-get install libgl1` |
| `ModuleNotFoundError: mobile_sam` | activate the venv and rerun `pip install -e .` with internet access |
| `npm: command not found` | install Node.js 20+ |
| `Address already in use` on port 8000 | stop the old server or use the built-in single-server mode on another port |
| Model list is empty / `checkpoint_missing` | run `git lfs pull`; confirm `PAVEMENT_DEFAULT_MODEL` matches a folder under `runs/detect/runs/pavement/` |
| Dataset not found | run `bash scripts/setup_from_clone.sh` |
| CUDA out of memory | set `PAVEMENT_DEVICE=cpu` or lower the inference size in Settings |
| Very slow inference | expected on CPU; a CUDA GPU or smaller `imgsz` helps |

## What is stored with Git LFS

Git LFS is used for the large assets:

- all `*.pt` model weights (`models/mobile_sam.pt` and every `best.pt`)
- `datasets/pavement.zip` (~419 MB)

The other three dataset zips are regular git files. The free GitHub LFS quota is
1 GB of storage and 1 GB of downloads per month, so each fresh clone downloads
about 590 MB. Avoid repeated full re-clones in the same month if you are close to
the quota.

## Project structure

```text
backend/                    FastAPI app, routes, services, storage
frontend/                   React + Vite + Tailwind/shadcn UI
crack_analysis/             Core CV pipeline (YOLO/SAM/measurement/reporting)
src/automatic_homography_tool/  Automatic lane homography
scripts/                    Training/evaluation/setup helpers
docs/                       Reference docs and legacy requirements
models/                     MobileSAM checkpoint (Git LFS)
runs/detect/runs/pavement/  Trained YOLO models + metadata (weights via Git LFS)
datasets/                   Dataset archives (zips) and restored data
```

## API (main endpoints)

- `GET /api/health` — device/model/SAM status
- `GET /api/models` — available trained models
- `POST /api/upload` — upload an image
- `POST /api/analysis/{id}/homography/manual` — manual 4-point BEV
- `POST /api/analysis/{id}/homography/automatic` — automatic lane-based BEV
- `POST /api/analysis/{id}/detection` — YOLO detection
- `POST /api/analysis/{id}/segmentation` — MobileSAM segmentation
- `POST /api/analysis/{id}/measurement` — build results
- `POST /api/analysis/{id}/run` — full pipeline
- `GET /api/analysis/{id}/report/csv` — CSV report
- `GET /api/analysis/{id}/report/json` — JSON report

FastAPI also exposes interactive docs at `http://localhost:8000/docs`.

## Models and datasets

- Trained weights are committed via Git LFS at
  `runs/detect/runs/pavement/*/weights/best.pt`, plus `models/mobile_sam.pt`.
- Dataset archives are committed as `datasets/*.zip`; `datasets/pavement.zip` is
  also on Git LFS. Restore with `bash scripts/setup_from_clone.sh`.
- `last.pt` checkpoints and generated training plots/logs are not committed; only
  `best.pt` and small metadata (`args.yaml`, `results.csv`) are kept.
- Each `data.yaml` omits `path`, so Ultralytics resolves the dataset root from the
  YAML file's own directory and the data works after cloning anywhere.

## Training / evaluation (optional)

Training requires a CUDA GPU and additional prepared datasets. The scripts expect
`datasets/dcombined_rigid_mix/`, which you must build first with
`scripts/prepare_dcombined_rigid_mix.py`; adjust `data=` paths if you use a
different layout.

```bash
# fine-tune all configured models
bash scripts/train_rigid_finetune_all.sh

# evaluate fine-tuned runs
bash scripts/evaluate_rigid_finetune_all.sh
```

## Development checks

```bash
pytest backend/tests -q
cd frontend && npm run build
```

## Important limitations

- Homography assumes a planar road region; bad corners or strong distortion reduce
  measurement accuracy.
- Physical measurements require correct real-world calibration (width/length).
  Uncalibrated results should be treated as pixel measurements.
- MobileSAM is used as a pretrained promptable segmenter (not crack-mask fine-tuned).
- Small/rare classes and domain shift can reduce detection quality.
- The rigid holdout evaluation set is small; treat reported gains as indicative,
  not definitive.

## License / data note

Use only road images and datasets you have the rights to share. Do not commit
private datasets, secrets, or large model binaries outside Git LFS.
