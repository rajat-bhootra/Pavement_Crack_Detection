# Pavement Crack and Pothole Detection

A research‑oriented project for pavement/road defect detection using phone‑camera images or videos.

---

## Project overview

The planned pipeline is:

```text
Phone camera image/video
  → YOLO defect detection + defect‑type classification
  → SAM / SAM2 crack segmentation
  → Camera / road‑plane calibration
  → Crack / pothole measurement
  → Severity analysis
```

**Current completed stages:**
- YOLO dataset preparation (bounding-box YOLO data).
- Local YOLO environment validation and 1-epoch smoke test.
- HPC/Slurm GPU environment setup and verification.
- HPC YOLOv8n smoke test and AutoBatch benchmark.
- **100-epoch YOLOv8n baseline training on an NVIDIA A30.**
- Visual inference on 20 validation images using the trained `best.pt` checkpoint.

**Stages not yet implemented:** SAM/SAM2 segmentation, camera/road-plane calibration, physical measurement, severity estimation.

---

## Repository structure (relative to the cloned root)

```
Pavement_Crack_Detection/
├── README.md                # this file
├── .gitignore               # git ignore patterns
├── .python-version          # pins Python 3.12.14
├── datasets/
│   └── pavement/            # processed YOLO dataset – generated locally, ignored by Git
│       ├── data.yaml
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       └── labels/
│           ├── train/
│           └── val/
├── models/
│   └── .gitkeep             # placeholder – model weights not committed
├── scripts/
│   └── .gitkeep             # placeholder – utility scripts
└── tools/
    └── voc_to_yolo.py       # VOC → YOLO conversion script
```

*The raw RDD2022 dataset is **not** part of this repository (see “Dataset acquisition” below).*

---

## Required software

| Component | Minimum version / note |
|-----------|------------------------|
| **Python** | 3.12.14 (managed by pyenv) |
| **pyenv** | used to select Python 3.12.14 |
| **virtual environment** | `.venv` (created with `python -m venv .venv`) |
| **PyTorch** | 2.11.0 + cu128 (runtime CUDA 12.8) |
| **NVIDIA driver** | 595.84 |
| **Ultralytics YOLO** | 8.4.122 |

---

## Environment setup from a fresh clone

```bash
# 1. Clone the repository
git clone <repository-url>
cd Pavement_Crack_Detection

# 2. Set the Python version
pyenv local 3.12.14       # or rely on the .python-version file

# 3. Create and activate the virtual environment
python -m venv .venv
source .venv/bin/activate

# 4. Upgrade pip
pip install --upgrade pip

# 5. Install the required Python packages
pip install ultralytics==8.4.122          # YOLOv5/v8 interface
pip install torch==2.11.0+cu128 torchvision --extra-index-url https://download.pytorch.org/whl/cu128

# 5. Verify the environment
python -c "import ultralytics; print(ultralytics.__version__)"
# Should print “8.4.122”

# 6. (Optional) Check GPU availability
python -c "import torch; print('CUDA available:', torch.cuda.is_available())
print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## Dataset acquisition

- **RDD2022** (Road Damage Dataset 2022) is the source dataset.
  - Official Figshare location: <https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547>
  - The **full archive** is **≈ 13.26 GB** and **is intentionally NOT committed to Git**.
- The **India subset** was extracted from the archive and is referenced only for preprocessing; it lives outside the repository.
  - Generic layout (chosen by the user):
    ```
    <workspace>/
    ├── Pavement_Crack_Detection/          # this Git repo
    └── datasets/
        └── RDD2022/
            ├── RDD2022_released_through_CRDDC2022.zip   # ≈13.26 GB
            ├── India.zip                               # extracted subset
            └── extracted/
                └── India/
                    ├── train/
                    │   ├── images/
                    │   └── annotations/
                    │       └── xmls/
                    └── test/
                        └── images/
  ```
- The user must place the downloaded archive under a `datasets/RDD2022/` directory **outside** the cloned repository and then run the conversion script, pointing it at that location.

> **Why the raw dataset is outside Git:** committing a ∼13 GB ZIP would make the repository unwieldy and violate typical Git best practices. Users should keep it in a sibling directory and adjust script paths accordingly.

---

## Dataset preprocessing

1. **Pascal VOC XML annotations** – the India subset provides XML files in Pascal‑VOC format.
2. **Run the conversion script** (requires the raw RDD2022 data to be available locally):

   ```bash
   source .venv/bin/activate
   python tools/voc_to_yolo.py \
       --rdd2022-root <path-to-datasets/RDD2022>
   ```

   The script:
   - Reads each XML file, maps the RDD2022 damage codes to the four YOLO classes,
   - Converts bounding boxes to normalised YOLO format (`class_id x_center y_center width height`),
   - Performs a class‑aware train/validation split (ensuring at least one transverse‑crack image in validation),
   - Writes `.txt` label files into `datasets/pavement/labels/train/` and `.../val/`,
   - Generates `datasets/pavement/data.yaml`.

3. **Resulting dataset layout** (tracked in Git):

   ```
   datasets/pavement/
       data.yaml
       images/
           train/   (6 944 images)
           val/     (762 images)
       labels/
           train/   (6 944 .txt files)
           val/     (762 .txt files)
   ```

4. **data.yaml** (portable – no absolute paths):

   ```yaml
   path: datasets/pavement          # relative to repo root
   train: images/train
   val: images/val

   nc: 4

   names:
     0: longitudinal_crack
     1: transverse_crack
     2: alligator_crack
     3: pothole
   ```

---

## Current YOLO classes

| YOLO class ID | Class name |
|---------------|------------|
| 0 | `longitudinal_crack` |
| 1 | `transverse_crack` |
| 2 | `alligator_crack` |
| 3 | `pothole` |

Other RDD2022 labels (D01, D11, D43, D44, D50, D0w0) are **intentionally ignored** for the current four‑class detector.

---

## Dataset validation results (India subset)

| Metric | Value |
|--------|-------|
| XML files | 7 706 |
| Total annotated objects (before filtering) | 8 203 |
| Valid target objects (the four YOLO classes) | 7 055 |
| Ignored objects (D43, D44, D50, D0w0) | 1 148 |
| Validation errors | 0 |
| **Processed train images** | **6 944** |
| **Processed validation images** | **762** |
| Class‑wise object counts (valid) | pothole: 3 187, longitudinal_crack: 1 734, alligator_crack: 2 021, transverse_crack: 113 |
| **Note** | Transverse‑crack is strongly under‑represented; class‑imbalance should be kept in mind. |

The processed train/validation counts come from running the conversion script on the India subset; the raw numbers (8 203 objects, 1 148 ignored) come from the original XML annotations.

---

## Intended future pipeline

```text
Phone camera image/video
  → YOLO defect detection + defect‑type classification
  → SAM / SAM2 crack segmentation
  → Camera / road‑plane calibration
  → Crack / pothole measurement
  → Severity analysis
  → Final testing on phone‑video
```

Each stage will depend on the successful completion of the previous one. At present the YOLO detection pipeline is ready for experimentation: the dataset has been prepared and the local training/validation pipeline has passed a 1-epoch smoke test. Full training and the later segmentation/measurement stages remain to be completed.

---

## Training

### Local environment status

The local CUDA/PyTorch issue has been resolved sufficiently for YOLO execution.

Verified locally:

- **GPU:** NVIDIA GeForce RTX 2050 (4 GB VRAM)
- **NVIDIA driver:** 610.43.02
- **CUDA UMD version reported by `nvidia-smi`:** 13.3
- **PyTorch:** 2.11.0+cu128
- **PyTorch CUDA runtime:** 12.8
- **Torchvision:** 0.26.0+cu128
- **Ultralytics:** 8.4.122
- `torch.cuda.is_available()` → `True`
- YOLO detects the RTX 2050 successfully.

The earlier SIGBUS problem was traced to a corrupted/incomplete `libcusparseLt.so.0` in the Python environment. Reinstalling the cuSPARSELt package replaced the damaged 42 MB library with a valid ~432 MB library. PyTorch can now be imported and CUDA is available.

### Local YOLO smoke test — completed

A conservative 1-epoch smoke test was successfully run on the RTX 2050 using:

```bash
yolo detect train \
    data=datasets/pavement/data.yaml \
    model=yolov8n.pt \
    epochs=1 \
    imgsz=320 \
    batch=1 \
    workers=0 \
    device=0 \
    project=runs/pavement \
    name=smoke_test-2
```

The run completed:

- Training images scanned: **6,944**
- Validation images scanned: **762**
- Corrupt images: **0**
- Epochs: **1/1**
- Training time: **~11 min 54 sec**
- Validation time: **~24.6 sec**
- GPU memory reported by Ultralytics: **~0.152 GB**
- Validation mAP50: **0.0211**
- Validation mAP50-95: **0.00641**

Class-wise validation results:

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| longitudinal_crack | 112 | 156 | 0.00461 | 0.423 | 0.00832 | 0.00233 |
| transverse_crack | 1 | 1 | 0.00000 | 0.000 | 0.00000 | 0.00000 |
| alligator_crack | 168 | 199 | 0.00847 | 0.794 | 0.0678 | 0.0211 |
| pothole | 148 | 300 | 0.00464 | 0.417 | 0.00823 | 0.00219 |
| **all** | **762** | **656** | **0.00443** | **0.408** | **0.0211** | **0.00641** |

This is **only a smoke test**, not the final model. One epoch with `imgsz=320` is useful for verifying the complete training/validation pipeline, but the resulting metrics are not representative of final model performance.

### Smoke-test artifacts

The completed run was saved under:

```text
runs/detect/runs/pavement/smoke_test-2/
```

Important artifacts include:

```text
runs/detect/runs/pavement/smoke_test-2/
├── labels.jpg
├── weights/
│   ├── best.pt
│   └── last.pt
└── ...
```

`labels.jpg` contains a visualization of the **ground-truth dataset bounding boxes and labels** generated during training setup. It is not model prediction output.

To view it:

```bash
xdg-open runs/detect/runs/pavement/smoke_test-2/labels.jpg
```

The checkpoint from this smoke test can be used for a quick inference test, but it should **not** be treated as a final trained model.

### Full YOLOv8n baseline training — completed

The first complete baseline experiment was trained manually through a Slurm interactive GPU allocation on `node002` using one NVIDIA A30.

GPU allocation:

```bash
srun --partition=gpu02 \
     --gres=gpu:1 \
     --ntasks=1 \
     --cpus-per-task=4 \
     --mem=16G \
     --time=23:00:00 \
     --pty bash
```

On the compute node:

```bash
source /home/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate pavement
cd ~/Pavement_Crack_Detection

export YOLO_CONFIG_DIR="$HOME/.config/Ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"
```

Full training command:

```bash
yolo detect train \
    data=datasets/pavement/data.yaml \
    model=models/yolov8n.pt \
    epochs=100 \
    imgsz=640 \
    batch=-1 \
    device=0 \
    workers=4 \
    project=runs/pavement \
    name=yolov8n_baseline-2 \
    pretrained=true \
    seed=0 \
    deterministic=true \
    amp=true
```

Training completed successfully in approximately **1.035 hours**.

Final validation of the best checkpoint:

| Metric | Result |
|---|---:|
| Precision | **0.505** |
| Recall | **0.617** |
| mAP50 | **0.599** |
| mAP50-95 | **0.255** |

Per-class results:

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| longitudinal_crack | 112 | 156 | 0.487 | 0.385 | 0.360 | 0.169 |
| transverse_crack | 1 | 1 | 0.398 | 1.000 | 0.995 | 0.398 |
| alligator_crack | 168 | 199 | 0.583 | 0.633 | 0.601 | 0.290 |
| pothole | 148 | 300 | 0.552 | 0.450 | 0.441 | 0.162 |
| **all** | **762** | **656** | **0.505** | **0.617** | **0.599** | **0.255** |

**Important:** the transverse-crack validation set contains only one instance, so its per-class metrics are not statistically meaningful.

Best checkpoint:

```text
~/Pavement_Crack_Detection/runs/detect/runs/pavement/yolov8n_baseline-2/weights/best.pt
```

### HPC environment used

| Component | Verified value |
|---|---|
| Compute node | `node002` |
| GPU partition | `gpu02` |
| GPU | NVIDIA A30 |
| GPU VRAM | 24 GB |
| Driver | 530.30.02 |
| Cluster CUDA | 12.1 |
| Python | 3.12.14 |
| PyTorch | 2.5.1+cu121 |
| Torchvision | 0.20.1+cu121 |
| Ultralytics | 8.4.122 |
| CUDA available | `True` |

The compute node has no external DNS/internet access. Therefore, the compatible PyTorch and Python dependency wheels were prepared locally, transferred to HPC, and installed offline. The working PyTorch stack uses CUDA 12.1 wheels; incompatible/newer CUDA 13 wheels were not installed.

### HPC environment setup

The dedicated Conda environment was created from the cluster's Anaconda installation:

```bash
source /home/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda create -n pavement python=3.12.14 -y
conda activate pavement
```

PyTorch/torchvision cu121 wheels were transferred from the local machine and installed without internet access:

```bash
pip install --no-index /path/to/torch-2.5.1+cu121.whl
pip install --no-index /path/to/torchvision-0.20.1+cu121.whl
```

Ultralytics and its non-PyTorch dependencies were similarly transferred as wheels and installed offline.

Verification:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
yolo checks
```

Working result:

```text
PyTorch: 2.5.1+cu121
CUDA build: 12.1
CUDA available: True
GPU: NVIDIA A30
```

### HPC dataset verification

The processed dataset on HPC was checked as:

```text
Train images: 6945
Val images:   763
Test images:  1
Train labels: 6945
Val labels:   763
Test labels:  1
```

Per-split image/label stem matching showed zero missing labels and zero orphan labels.

Ultralytics reports 762 validation images / 656 instances during training while the filesystem contains 763 validation image files. This one-image discrepancy is recorded for later investigation and did not prevent training.

### HPC inference and visual results

Twenty validation images were sampled deterministically:

```bash
python -c "from pathlib import Path; import random; p=Path('datasets/pavement/images/val'); files=sorted(p.glob('*')); random.seed(0); print('\n'.join(str(x) for x in random.sample(files, min(20,len(files)))))" > /tmp/val20.txt
```

The trained best checkpoint was then used for inference:

```bash
yolo detect predict \
    model=runs/detect/runs/pavement/yolov8n_baseline-2/weights/best.pt \
    source=/tmp/val20.txt \
    imgsz=640 \
    conf=0.25 \
    device=0 \
    project=runs/pavement \
    name=baseline_predictions \
    save=True \
    save_txt=True
```

Outputs were saved under:

```text
~/Pavement_Crack_Detection/runs/detect/runs/pavement/baseline_predictions/
```

The generated JPEGs are **qualitative outputs of the trained model**. They show predicted bounding boxes, class names, and confidence scores. These images can be shown to a mentor as visual evidence of the detection stage, together with the quantitative validation metrics.

The predictions were copied to the local machine with:

```bash
scp -r rajatb@192.168.1.133:~/Pavement_Crack_Detection/runs/detect/runs/pavement/baseline_predictions/ \
~/IIT_PKD/Pavement_Crack_Detection/predictions/
```

### Important usage rule

The login/master node must **not** be used for GPU jobs or training. GPU work must be submitted/run through Slurm on a GPU node. Jobs accidentally run on the master node may be killed by the cluster administrators.

Example interactive GPU allocation:

```bash
srun --partition=gpu01 --gres=gpu:1 --ntasks=1 --pty bash
```

After allocation, the shell runs on a compute node and GPU commands such as `nvidia-smi` are valid.

### Verified GPU partitions

The following GPU partitions were tested successfully:

| Partition | Node | GPU(s) | VRAM per GPU | Time limit |
|---|---|---|---:|---|
| `gpu01` | `node001` | 2 × NVIDIA A30 | 24 GB | 1 day |
| `gpu02` | `node002` | 2 × NVIDIA A30 | 24 GB | 1 day |
| `gpu03` | `node003` | 2 × NVIDIA A30 | 24 GB | 5 days |
| `gpu04` | `node004` | 2 × NVIDIA L40 | ~46 GB | 1 day |

The cluster currently reports NVIDIA driver **530.30.02** and CUDA **12.1** on these compute nodes.

`nvidia-smi` was successfully verified on all four GPU partitions.

The master node itself does not expose a usable NVIDIA GPU to the user, which is expected for a login/master node.

### Recommended HPC strategy

For final YOLO experiments:

1. Clone the repository on the HPC.
2. Set up the Python environment on a compute node or using the cluster's supported software modules.
3. Keep the raw RDD2022 archive and generated dataset outside Git.
4. Run preprocessing if the processed dataset is not already available.
5. Start with `gpu01`/`gpu02`/`gpu03` using an A30 (24 GB).
6. Prefer `gpu04` if an L40 allocation is available and larger experiments are required.
7. Use Slurm for all training jobs; do not train on `master`.
8. Save checkpoints and training results under `runs/`, which remains ignored by Git.

The final training configuration (model size, `imgsz`, batch size, epochs, workers, and augmentation) should be selected after a short HPC benchmark because the A30 and L40 have substantially more VRAM than the local RTX 2050.

A typical future Slurm/YOLO command will be based on:

```bash
yolo detect train \
    data=datasets/pavement/data.yaml \
    model=yolov8n.pt \
    epochs=<planned-epochs> \
    imgsz=<planned-image-size> \
    batch=<batch-size> \
    device=0 \
    project=runs/pavement \
    name=<experiment-name>
```

The exact values should be finalized after the first HPC smoke test.



---

## Inference

Once a trained checkpoint exists (e.g. `runs/pavement/<run-name>/weights/best.pt`), it can be used for inference:

```python
from ultralytics import YOLO
model = YOLO("runs/pavement/<run-name>/weights/best.pt")
results = model('path/to/image.jpg')   # or a video file / directory
```

The project currently does **not** have a trained checkpoint; inference can be set up after training finishes.

---

## Current local hardware

- **CPU:** 12th Gen Intel Core i5-12450H, 12 logical CPUs
- **GPU:** NVIDIA GeForce RTX 2050 (4 GB VRAM)
- **System RAM:** approximately 8 GB
- **OS:** Kubuntu / Ubuntu-based Linux (amd64)
- **NVIDIA driver:** 610.43.02
- **System CUDA toolkit:** 13.3
- **PyTorch CUDA runtime:** 12.8

---

## Important project limitations

- The current YOLO dataset uses **bounding boxes**, not segmentation masks.
- **Transverse‑crack** is strongly under‑represented compared with the other classes.
- RDD2022 is useful for initial defect detection but does **not** by itself provide all information required for physical crack measurement or severity estimation.
- SAM / SAM2 will require additional segmentation‑oriented data / validation.
- Real‑world measurement / calibration will eventually require our own phone‑camera data and a dedicated calibration methodology.
- The local RTX 2050 has only **4 GB VRAM**.
- The previous local PyTorch SIGBUS issue has been resolved, and the local YOLO/CUDA stack is now working.
- Despite this, the HPC GPU cluster is the preferred environment for full training because its A30/L40 GPUs provide substantially more VRAM.

---

*End of README*

---

## Experiment summary — 2026-09-03

**Baseline:** YOLOv8n object detector trained on the processed RDD2022 India subset.

**Task:** Detect pavement defects with bounding boxes and classify them into four classes:
`longitudinal_crack`, `transverse_crack`, `alligator_crack`, `pothole`.

**Training:** 100 epochs, 640px input, AutoBatch, NVIDIA A30, approximately 1.035 hours.

**Best checkpoint:** `runs/detect/runs/pavement/yolov8n_baseline-2/weights/best.pt`

**Validation:** Precision 0.505, Recall 0.617, mAP50 0.599, mAP50-95 0.255.

**Qualitative output:** 20 validation images were run through the trained model and saved with predicted bounding boxes/class labels/confidences.

**Interpretation:** The first detection baseline is working, but it is not the final pavement measurement system. Thin cracks, class imbalance, false positives/overlapping boxes, and the very small transverse-crack validation sample are limitations. The next major research stage is defect segmentation, followed by camera/road-plane calibration and physical measurement.

_________________________________________________________________________________

# Pavement AI — Crack Detection & Measurement

A local-first web application for road-defect analysis. It combines the project's
existing YOLOv8 checkpoints, MobileSAM, automatic/manual homography, skeletonization
and calibrated pixel-to-metre measurement in one FastAPI + React workflow.

The app never modifies the uploaded original. Every analysis gets a UUID directory
under `backend/data/analyses/` containing derived images, masks, skeletons, overlays,
JSON metadata and CSV/JSON reports.

---

## Current status

- FastAPI backend: complete.
- React/TypeScript frontend: complete and production-buildable.
- Backend tests: **41 passed**.
- Frontend check: `tsc -b && vite build` passes.
- CUDA verified locally: torch `2.15.0+cu132`, Ultralytics `8.4.212`,
  NVIDIA GeForce RTX 2050 (4 GB), `cuda_available=True`.
- Real end-to-end inference verified on both potholes and cracks.

---

## Quick start

From the repository root:

```bash
# 1. Backend (existing CUDA environment)
.venv-sam/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

# 2. Frontend, in another terminal
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The dev server proxies `/api` and `/files` to
`http://127.0.0.1:8000`.

For a single-server production-style run:

```bash
cd frontend && npm run build && cd ..
.venv-sam/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

When `frontend/dist` exists, FastAPI also serves the built React app at `/`.

If npm blocked the esbuild install script, allow/rebuild it:

```bash
npm approve scripts -y
npm rebuild esbuild
```

---

## Python environment

This workspace already contains `.venv-sam`. It includes the CUDA PyTorch stack,
Ultralytics, MobileSAM, OpenCV, scikit-image and the API packages
(`fastapi`, `uvicorn`, `pydantic`, `python-multipart`).

Useful checks:

```bash
.venv-sam/bin/python -c \
  "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```

The repository also contains `requirements.txt` (minimal OpenCV/NumPy) and
`sam_requirements.txt` (the pinned local SAM/CUDA stack). Those files record the
environment used in this workspace; prefer the existing `.venv-sam` for running the app.

---

## Repository layout

```text
Pavement_Crack_Detection/
├── backend/
│   ├── app/
│   │   ├── api/routes.py               # HTTP endpoints
│   │   ├── services/                   # orchestration + CV service wrappers
│   │   │   ├── analysis_service.py     # upload → homography → detection → results
│   │   │   ├── homography_service.py   # manual/automatic BEV + calibration
│   │   │   ├── yolo_service.py         # model discovery/cache/inference
│   │   │   ├── sam_service.py          # MobileSAM + mask selection
│   │   │   ├── skeleton_service.py     # skeleton images + overlays
│   │   │   └── measurement_service.py  # pixel/metric summaries + reports
│   │   ├── config.py                   # paths, runtime settings, limits
│   │   ├── storage.py                  # UUID analysis directories
│   │   ├── schemas.py                  # request validation
│   │   └── main.py                     # app, CORS, errors, /files, frontend mount
│   └── tests/                          # backend test suite
├── frontend/
│   ├── src/
│   │   ├── App.tsx                     # stepper + view routing
│   │   ├── components/                 # upload, homography, canvas selector, results
│   │   ├── services/api.ts             # typed fetch client
│   │   ├── types.ts                    # API/domain types
│   │   └── styles.css                  # design system
│   └── dist/                           # generated by npm run build
├── crack_analysis/src/                 # proven CV logic reused by the backend
├── src/automatic_homography_tool/      # lane-paint detector + trapezium warper
├── datasets/homographed/               # local BEV corpus (2 integration fixtures tracked)
├── models/mobile_sam.pt                # MobileSAM checkpoint
├── runs/detect/runs/pavement/          # YOLO training directories/checkpoints
├── input/                              # raw road photos
└── backend/data/                       # generated analyses + settings.json
```

---

## Web workflow

The UI uses six explicit steps:

1. **Upload** — validate and store the original image.
2. **Homography** — choose manual four-point selection or automatic lane detection.
3. **Bird's-eye view** — review the rectified image and pixel/metric calibration.
4. **Detection** — run a selected YOLOv8 checkpoint on the BEV image.
5. **Segmentation** — run MobileSAM for each YOLO box, select the best mask, skeletonize.
6. **Results** — per-detection measurements, visualizations, CSV/JSON reports.

### Manual homography

Click four points in order: top-left, top-right, bottom-right, bottom-left.
The canvas supports zoom, pan, point dragging, undo and clear. Input points are
converted from screen coordinates back to original image pixels using the current
zoom/pan transform.

Validation requires: exactly four points, in-bounds coordinates, correct ordering,
edge length ≥ 10 px, convexity, and quadrilateral area ≥ 1% of the image.

### Automatic homography

The lane detector builds a local-contrast white-paint mask, finds the nearest
left and right lane markings, measures their dashes, refines each side to the
inner paint edge, and builds a trapezium whose top and bottom edges are parallel.
It uses the end of the second dash by default and mirrors a missing boundary
about the image centre. The UI exposes `roi_top`, `contrast`, `v_min`, `s_max`,
`dash_index`, `inset` and `max_asym` when results need tuning.

A confidence score is shown for review along with the fitted boundaries, raw
detection overlay and white-paint mask. Low-confidence or failed detection does
not silently produce a BEV; the user can force generation or transfer the
proposed corners into manual mode.

The standalone CLI uses the same implementation:

```bash
.venv-sam/bin/python -m src.automatic_homography_tool.main road.jpg --debug --out_dir output/homography
```

### Physical calibration

Supply both real-world width and length to get metric results:

```text
scale_x = width_m  / bev_width_px
scale_y = length_m / bev_height_px
```

If either dimension is missing, the app reports pixels only and leaves metric fields
blank rather than inventing values. With both dimensions present but no explicit
output size, BEV height is derived from the physical aspect ratio. If both output
dimensions are supplied, that size is honoured; this matters when uploading an
already-rectified BEV image.

---

## Models and classes

Default YOLO checkpoint:

```text
runs/detect/runs/pavement/yolov8n_960_crosscountry90_rigidmix-ft/weights/best.pt
```

The web app lists only the eight fine-tuned `*rigidmix-ft` checkpoints, displayed
with their original model names (`yolov8n_960_crosscountry90`,
`yolov8n_960_india90`, `yolov8n_960_multicountry`, `yolov8n_baseline-2`,
`yolov8n_bev_finetune-2`, `yolov8n_hard_negative_v1`, `yolov8s_960` and
`yolov8n_960-2`). The original checkpoints remain on disk and are still
addressable by their original IDs, but they are hidden from the selection lists.

Classes:

| ID | Class |
|---:|---|
| 0 | `longitudinal_crack` |
| 1 | `transverse_crack` |
| 2 | `alligator_crack` |
| 3 | `pothole` |

MobileSAM uses `models/mobile_sam.pt` with `vit_t`. To fit the 4 GB GPU, the backend
keeps at most one YOLO detector and one MobileSAM instance in memory.

---

## Measurement semantics

- **Selected mask vs processed mask:** MobileSAM's selected mask is saved as the
  original mask. Small disconnected components and tiny holes are cleaned into a
  processed mask; both images are saved and linked in the UI/report, and all
  measurements are computed on the processed mask.
- **Longitudinal/transverse cracks:** `main_path_length_px` /
  `physical_main_path_m` are the primary single-crack length. `network_length_px`
  and `pruned_network_length_px` retain the full and spur-pruned skeleton network
  for diagnostics; they are not reported as a single crack length. Mean, median,
  min, max, p95 and trimmed-mean widths are sampled away from junctions.
- **Alligator cracks:** area is primary; network length is supplementary because the
  pattern is a network rather than a single line.
- **Potholes:** area, equivalent diameter, bbox and perimeter are primary.
  `skeleton_length_px` is intentionally `0` for potholes by design.
- **Calibration:** `scale_x` and `scale_y` are kept separate. Edge lengths use
  `hypot(scale_x, scale_y)` for diagonal skeleton steps; physical width uses the
  local crack-normal direction rather than an arithmetic mean of the two scales.
- **Validation:** suspicious coverage, excessive width, too many components or
  branches, and a main path longer than the slab diagonal produce
  `validation.status = needs_review` with human-readable warnings. Nothing is
  silently rejected; the artifacts are provided for inspection.
- Relevant thresholds and weights live in `crack_analysis/config/settings.yaml`
  under `sam.mask_selection` and `measurement`; they are configurable, not fixed in
  application code.

---

## API overview

Base prefix: `/api`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Device, CUDA, SAM, models, settings |
| GET | `/models`, `/models/{id}` | Model discovery/metadata |
| GET/POST | `/settings` | Read/update persisted defaults |
| POST | `/upload` | Upload original image |
| GET | `/analyses` | List saved analyses |
| GET/DELETE | `/analysis/{id}` | Read/delete one analysis |
| POST | `/analysis/{id}/homography/manual` | Manual BEV generation |
| POST | `/analysis/{id}/homography/automatic` | Automatic BEV proposal |
| POST | `/analysis/{id}/detection` | YOLO inference |
| POST | `/analysis/{id}/segmentation` | MobileSAM segmentation |
| POST | `/analysis/{id}/measurement` | Build results/reports |
| GET | `/analysis/{id}/results` | Fetch built results |
| GET | `/analysis/{id}/report/{csv\|json}` | Download report |
| POST | `/analysis/{id}/run` | Full pipeline in one call |

Path-based endpoints also have spec-style aliases such as `/detection` and
`/segmentation`. Derived files are served from `/files/{analysis_id}/...`.

---

## Settings and environment variables

Settings are stored at `backend/data/settings.json` and apply to new runs:
default model, confidence, IoU, inference size, device, output size and retention.

Supported environment variables:

| Variable | Default | Purpose |
|---|---:|---|
| `PAVEMENT_DATA_DIR` | `backend/data` | Analysis/settings root |
| `PAVEMENT_DEFAULT_MODEL` | `yolov8n_960_crosscountry90_rigidmix-ft` | Default YOLO directory name |
| `PAVEMENT_MAX_UPLOAD_MB` | `25` | Upload size limit |
| `PAVEMENT_RETENTION_DAYS` | `30` | Cleanup window |

---

## Tests and verification

```bash
# Backend
.venv-sam/bin/python -m pytest backend/tests -q
# 50 passed

# Frontend typecheck + production build
cd frontend && npm run build
```

Real API verification completed in this workspace:

- `datasets/homographed/img13_bev.jpg`, full-frame manual homography, 3 × 3 m
  calibration → 3 potholes detected, 3 masks segmented, all calibrated;
  areas `0.0881`, `0.0859`, `0.1940` m².
- `datasets/homographed/img32_bev.jpg`, `yolov8n_960_crosscountry90`, 4 × 6 m
  calibration → 1 transverse crack, skeleton length `182.21` px / `0.7289` m,
  mean width `81.8` mm.
- `datasets/campus_dataset/img13.jpeg`, automatic lane homography → success,
  confidence `0.88`, dashed/dashed boundaries, BEV and all three review images
  served successfully.
- `datasets/campus_dataset/img32.jpeg`, automatic lane homography → success,
  confidence `0.67`, right boundary detected and left mirrored, reported in the
  review reason.
- An already-rectified BEV uploaded to automatic homography fails cleanly with
  `status=failure`, no corners, and no BEV.
- Detection re-run with confidence `0.25` → 3 detections and confidence `0.80` →
  0 detections; each run returns a distinct versioned annotated-image URL, so
  the browser cannot show a cached stale overlay.
- Built frontend served successfully by FastAPI at `/`.
- `datasets/dcombined_rigid/img10_bev.jpg`, full-frame 3 × 2.75 m calibration with
  explicit `1000 × 1000` output → BEV stayed `1000 × 1000` with scales `0.003` and
  `0.00275` m/px. The old stored analysis reported detection 2 as `4.539 m` total
  network length and `97.4 mm` width on a `1000 × 917` BEV. The updated pipeline
  selects a slender mask and reports `0.504 m` main-path length, `0.778 m` network
  length and `32.8 mm` mean width with `validation.status = ok`. The other two
  detections are flagged `needs_review` for broad masks; this is a diagnostic
  warning, not a claim of ground-truth accuracy.
- Report CSV and the processed-mask, pruned-skeleton, main-path and diagnostic
  overlay URLs for that analysis all returned HTTP 200.

---

## Known limitations

- Automatic homography assumes a forward-facing camera near the lane centre and
  white lane paint. It is experimental; manual selection remains the reliable
  default. If it misbehaves, inspect the white-paint mask first, then tune
  `roi_top` and `contrast`.
- `datasets/new_ds_prepared/data.yaml` contains a stale absolute path from another
  user's workspace. Only its class names are used by the web backend; the app does
  not depend on the image paths.
- Many training directories under `runs/detect/runs/pavement/` have no checkpoint;
  only directories with `best.pt`/`last.pt` appear as available models.
- The model was trained on bounding boxes, not segmentation masks; MobileSAM mask
  quality depends on prompt-box quality and scene complexity.
- Transverse cracks are strongly under-represented in the dataset.
- No severity grading is implemented. The app reports geometric measurements, not
  repair priority or safety conclusions.
- The measurement fixes are geometric and diagnostic; there is no pixel-level
  ground truth for the rigid BEV images, so the reported numbers are not a validated
  estimate of physical crack width or severity.
- Pixel calibration assumes a planar road region and accurate four-point selection.
- 4 GB VRAM limits simultaneous model size and inference resolution.

---

## Rigid BEV fine-tune

The 10 manually homographed and labelled images in `datasets/dcombined_rigid`
were mixed with `datasets/new_ds_prepared` by
`scripts/prepare_dcombined_rigid_mix.py`. Two labelled rigid images
(`img2_bev.jpg`, `img8_bev.jpg`) were held out for validation; the two empty rigid
images were kept as negatives. All 8 existing checkpoints were fine-tuned at
960 px with `scripts/train_rigid_finetune_all.sh` and evaluated with
`scripts/evaluate_rigid_finetune_all.sh`.

Best rigid-holdout result: `yolov8n_960_crosscountry90_rigidmix-ft`, mAP50 `0.546`,
mAP50-95 `0.172`, versus the previous default `yolov8n_bev_finetune-2` at mAP50
`0.156`, mAP50-95 `0.036`. At confidence `0.25` on all 10 manual images, the new
default produced 14 crack detections versus 0 useful detections from the old
default. Alligator cracks remain under-detected because only two labelled rigid
examples exist; potholes are absent from these 10 images but retained in the
mixed dataset.

---

## Historical training summary

A YOLOv8n baseline was trained for 100 epochs at 640 px on the processed RDD2022
India subset using an NVIDIA A30. Best checkpoint:
`runs/detect/runs/pavement/yolov8n_baseline-2/weights/best.pt`.
Validation: precision `0.505`, recall `0.617`, mAP50 `0.599`, mAP50-95 `0.255`.
The single transverse-crack validation instance makes that class's metrics
statistically weak. These results motivated the later BEV fine-tuning and
cross-country checkpoints now used by the web app.
