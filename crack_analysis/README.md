# Pavement Damage Detection and Measurement

Offline YOLO + MobileSAM pipeline for the 64 manually homographed bird's-eye-view
(BEV) images in `datasets/homographed/`. It detects pavement damage with YOLO,
segments each detection with MobileSAM, and writes binary masks, overlays, and
pixel-level measurements. Physical units are reported only when an explicit
calibration is configured.

## Contents

- [Environment](#environment)
- [Inputs and outputs](#inputs-and-outputs)
- [Calibration](#calibration)
- [Usage](#usage)
- [Model inventory](#model-inventory)
- [Model comparison and recommendation](#model-comparison-and-recommendation)
- [Full pipeline results](#full-pipeline-results)
- [Measurements](#measurements)
- [Mask selection](#mask-selection)
- [Tests](#tests)
- [Limitations](#limitations)

## Environment

- Python 3.12 (developed in `.venv-sam`)
- CUDA GPU optional; the pipeline falls back to CPU when CUDA is unavailable
- Developed and timed on an NVIDIA GeForce RTX 2050 (4 GB VRAM)
- Checkpoints: `runs/detect/runs/pavement/<model>/weights/best.pt`
- MobileSAM checkpoint: `models/mobile_sam.pt` (`vit_t`)

Install the Python dependencies into the active environment:

```bash
pip install -r crack_analysis/requirements.txt
```

The requirements file expects a CUDA-enabled PyTorch build to already be
installed and installs MobileSAM from its pinned upstream commit. A compatible
MobileSAM checkpoint must exist at `models/mobile_sam.pt`, or be supplied with
`--sam-checkpoint`.

## Inputs and outputs

Inputs:

- `datasets/homographed/img1_bev.jpg` ... `img64_bev.jpg` (1000 x 1000 px)
- `datasets/new_ds_prepared/data.yaml` for the class mapping

Class mapping, identical in every YOLO checkpoint:

| ID | Class |
|---:|---|
| 0 | `longitudinal_crack` |
| 1 | `transverse_crack` |
| 2 | `alligator_crack` |
| 3 | `pothole` |

Default output root: `crack_analysis/outputs/`

```text
outputs/
  yolo/            annotated YOLO detections for all 64 images
  sam/             YOLO + MobileSAM segmentation overlays for all 64 images
  masks/<stem>/    per-detection binary masks and mask overlays
  measurements/    measurements.csv, measurements.json, image_report.csv,
                   summary.json, summary.md
  diagnostics/     per-image JSON and measurement audits
  model_inventory/ model_inventory.{json,csv,md}
  model_comparison/ comparison_summary.{json,csv,md}, recommendation.json,
                    predictions/<model>/, images/<model>/
```

No input image, dataset, checkpoint, or existing `segmentation_experiment/`
script is modified by the pipeline. All writes go under the output directory.

## Calibration

`crack_analysis/config/calibration.yaml` intentionally ships with **no physical
scale**. Measurements are therefore pixel-only:

- `calibration_status = not_calibrated`
- all `physical_*` fields are `null`
- no scale is ever inferred from an assumed default

To enable physical units, configure either a scale (`scale_m_per_px`, or
`scale_x_m_per_px` / `scale_y_m_per_px`) or the real-world extent of the BEV
image (`physical_width_m` / `physical_height_m`), globally or per image. Partial
calibration is reported as `partial` unless `assume_uniform_pixels: true` is
explicitly set. See the comments in that file for the exact schema.

## Usage

Run from the repository root with the environment's Python. Core modes:

```bash
# Inspect all YOLO checkpoints and write the inventory
python -m crack_analysis.src.main --mode inventory

# Compare the configured models on all input images
python -m crack_analysis.src.main --mode compare

# YOLO detection only
python -m crack_analysis.src.main --mode detect

# YOLO + MobileSAM + measurements
python -m crack_analysis.src.main --mode full
```

Useful options:

```text
--confidence N       YOLO confidence threshold (default 0.25)
--iou N              NMS IoU threshold (default 0.70)
--imgsz N            inference size (default 960)
--device auto|cpu|cuda|cuda:0|0
--model NAME_OR_PT   model directory name or checkpoint path
--classes ID [ID ...] only keep these class IDs (e.g. 0 1 2 for cracks only)
--input DIR          input image directory
--output DIR         output directory
--settings PATH      settings YAML
--calibration PATH   calibration YAML
--sam-checkpoint PT  MobileSAM checkpoint
--limit N            process only the first N images
--sample N           annotated comparison samples per model
--verbose            verbose Ultralytics output
```

Examples used for the final deliverables:

```bash
# 64-image full run with the recommended model
python -m crack_analysis.src.main --mode full \
  --model yolov8n_960_crosscountry90

# Quick validation subset
python -m crack_analysis.src.main --mode full \
  --model yolov8n_960_multicountry --limit 20 \
  --output crack_analysis/outputs/_sample_cracks

# Crack-only YOLO detection on the non-homographed campus images
python -m crack_analysis.src.main --mode detect \
  --input datasets/campus_dataset \
  --output crack_analysis/outputs/campus_cracks_yolo \
  --model yolov8n_960-2 --classes 0 1 2
```

The configured default (`detection.default_model`) is
`yolov8n_bev_finetune-2`. It was left unchanged because the recommendation below
is heuristic and not an accuracy measurement; pass `--model` to override, or
change the default after reviewing annotated samples.

## Model inventory

Generated by `--mode inventory` at
`crack_analysis/outputs/model_inventory/model_inventory.md`.

Eight checkpoints are usable (`best.pt`). Several directories contain only
evaluation outputs and have no checkpoint; `yolov8n_bev_finetune` in particular
has an empty `weights/` directory. Validation mAP below comes from each run's
own `results.csv` (training validation split), not from the 64 homographed
images.

| Model | Status | Architecture | imgsz | Epochs | Val mAP50-95 |
|---|---|---|---:|---:|---:|
| `yolov8n_960-2` | ok | yolov8n | 960 | 100 | 0.3447 |
| `yolov8n_960_crosscountry90` | ok | yolov8n | 960 | 100 | 0.3015 |
| `yolov8n_baseline-2` | ok | yolov8n | 640 | 100 | 0.2548 |
| `yolov8n_960_multicountry` | ok | yolov8n | 960 | 100 | 0.2081 |
| `yolov8n_960_india90` | ok | yolov8n | 960 | 100 | 0.1742 |
| `yolov8s_960` | ok | yolov8s | 960 | 100 | 0.1612 |
| `yolov8n_hard_negative_v1` | ok | yolov8n | 640 | 100 | 0.1563 |
| `yolov8n_bev_finetune-2` | ok | yolov8n | 960 | 35 | 0.0291 |
| `yolov8n_bev_finetune` | checkpoint_missing | - | 960 | - | - |

All usable checkpoints declare the same four-class mapping shown above.

## Model comparison and recommendation

Run at confidence 0.25, IoU 0.70, imgsz 960 on all 64 images. Timings exclude
per-model warm-up. Full report:
`crack_analysis/outputs/model_comparison/comparison_summary.md`.

| Model | Detections | Images with detection | Mean confidence | Avg time (s) | Val mAP50-95 |
|---|---:|---:|---:|---:|---:|
| `yolov8n_bev_finetune-2` | 28 | 18/64 | 0.348 | 0.0278 | 0.0291 |
| `yolov8n_960_crosscountry90` | 10 | 9/64 | 0.417 | 0.0239 | 0.3015 |
| `yolov8n_960_multicountry` | 11 | 8/64 | 0.378 | 0.0248 | 0.2081 |
| `yolov8n_960_india90` | 15 | 12/64 | 0.392 | 0.0247 | 0.1742 |
| `yolov8n_hard_negative_v1` | 4 | 4/64 | 0.342 | 0.0240 | 0.1563 |
| `yolov8n_bev_finetune` | skipped | - | - | - | - |

Detections by class:

- `yolov8n_bev_finetune-2`: 28 pothole
- `yolov8n_960_crosscountry90`: 9 pothole, 1 transverse crack
- `yolov8n_960_multicountry`: 7 pothole, 2 alligator, 1 longitudinal, 1 transverse
- `yolov8n_960_india90`: 6 pothole, 8 alligator, 1 longitudinal
- `yolov8n_hard_negative_v1`: 1 pothole, 3 alligator

**Provisional recommendation: `yolov8n_960_crosscountry90`.**
The ranking is a transparent heuristic, not an accuracy claim: 30% validation
mAP50-95, 25% image coverage, 15% mean confidence, 15% detection-density sanity,
15% BEV-finetune domain bonus. It scored 0.635; runners-up were
`yolov8n_960_india90` (0.455) and `yolov8n_960_multicountry` (0.451).
No mAP, precision, or recall can be computed on the homographed images because
they have no ground-truth labels.

## Full pipeline results

The final 64-image run used the recommended model:

```bash
python -m crack_analysis.src.main --mode full \
  --model yolov8n_960_crosscountry90
```

Summary (`crack_analysis/outputs/measurements/summary.md`):

- 64 images processed, 0 errors
- 9 images with detections, 55 without
- 10 detections: 9 pothole, 1 transverse crack
- Segmentation attempted 10, succeeded 10, failed 0
- Average YOLO inference: 0.061 s/image
- Average MobileSAM embedding + prompts: 0.207 s/image
- Calibration status: `not_calibrated` for all 64 images

The single detected transverse crack (`img32_bev`) measured 2773 px mask area,
186 x 24 px mask bounding box, 415.1 px perimeter, 1 connected component,
201.5 px skeleton length, and mean / median / p95 width of 13.9 / 14 / 20 px.

The full run produced YOLO overlays for all 64 images, MobileSAM overlays for
all 64 images, per-detection masks for every accepted segmentation, and the
CSV/JSON measurement and diagnostics files listed above.

## Measurements

For every successful segmentation the pipeline reports:

- YOLO box, confidence, and class; detection and SAM candidate metadata
- Mask area, bounding dimensions, contour perimeter
- Coverage of the YOLO box and mask-in-box ratio
- Connected components, skeleton length, and width statistics
  (mean, median, max, min, p95, trimmed mean)
- Equivalent diameter
- Calibration status/source and physical fields when calibrated

Class-aware emphasis:

- Cracks: skeleton length and width statistics are primary; skeleton/edge length
  decomposition is included.
- Alligator cracks: area, component count, and extent are primary.
- Potholes: area, perimeter, bounding dimensions, and equivalent diameter are
  primary.

All pixel measurements are computed on the selected MobileSAM mask, not on the
YOLO box.

## Mask selection

MobileSAM returns multiple candidates per box prompt. The selector scores each
candidate using predicted score, in-box ratio, box coverage, fragmentation, and
elongation, then applies class-aware rejection:

| Class family | Min coverage of YOLO box | Max components |
|---|---:|---:|
| crack | 0.0005 | 8 |
| `alligator_crack` | 0.005 | 20 |
| `pothole` | 0.03 | 4 |
| default | 0.001 | 8 |

Candidates with area below 30 px, area above 60% of the image, or in-box ratio
below 0.40 are rejected. Failed segmentations are recorded with an explicit
reason instead of producing a misleading mask. On the 20-image `multicountry`
validation subset, both alligator detections were rejected for these reasons
(one covered only 0.03% of its box; the other fragmented into 38 components),
which is the intended conservative behavior.

## Tests

```bash
python -m pytest crack_analysis/tests -q
```

Result: **31 passed**. Tests cover calibration edge cases, mask measurement,
mask-candidate selection and rejection, SAM prompt/result handling, YOLO
detection extraction and checkpoint metadata, inventory parsing, and pipeline
behavior with zero or multiple detections.

## Limitations

- No physical scale is configured, so all output is pixel-only until
  `calibration.yaml` is filled in.
- No ground-truth labels exist for the 64 homographed images, so model ranking is
  heuristic; the reported mAP values are from each model's own validation split.
- Anisotropic BEV scale must be supplied explicitly; the pipeline will not infer
  it.
- `yolov8n_bev_finetune` cannot be evaluated because its checkpoint is missing.
- Detection recall is limited by the YOLO checkpoint; on this BEV set, 55 of 64
  images produced no detection at confidence 0.25.
- Mask failures are reported rather than silently replaced with box masks.
