from pathlib import Path

import cv2
import numpy as np
import torch
from mobile_sam import sam_model_registry, SamPredictor

IMAGE = Path("datasets/new_ds_prepared/images/val/img0086_bev.jpg")
CHECKPOINT = Path("models/mobile_sam.pt")
OUT = Path("segmentation_experiment/outputs/img0086")
OUT.mkdir(parents=True, exist_ok=True)

if not IMAGE.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE}")
if not CHECKPOINT.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

image_bgr = cv2.imread(str(IMAGE))
if image_bgr is None:
    raise RuntimeError(f"Could not read image: {IMAGE}")

image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
height, width = image_bgr.shape[:2]

# Initial prompts based on the visible crack network.
# Format: x1, y1, x2, y2 in original-image pixels.
boxes = [
    [400, 450, 700, 850],
    [500, 600, 850, 1000],
    [650, 450, 950, 1000],
]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Image: {IMAGE} ({width}x{height})")
print(f"Device: {device}")

sam = sam_model_registry["vit_t"](checkpoint=str(CHECKPOINT))
sam.to(device)
sam.eval()
predictor = SamPredictor(sam)
predictor.set_image(image_rgb)

for box_index, box in enumerate(boxes, start=1):
    box = np.asarray(box, dtype=np.float32)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, width - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, height - 1)

    masks, scores, _ = predictor.predict(
        box=box,
        multimask_output=True,
    )

    for candidate_index, (mask, score) in enumerate(
        zip(masks, scores), start=1
    ):
        mask_u8 = mask.astype(np.uint8) * 255
        prefix = f"box{box_index}_candidate{candidate_index}"

        cv2.imwrite(str(OUT / f"{prefix}_mask.png"), mask_u8)

        overlay = image_bgr.copy()
        tint = np.zeros_like(overlay)
        tint[:] = (0, 255, 0)
        selected = mask.astype(bool)
        overlay[selected] = cv2.addWeighted(
            image_bgr, 0.45, tint, 0.55, 0
        )[selected]

        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.imwrite(str(OUT / f"{prefix}_overlay.jpg"), overlay)

        area = int(mask.sum())
        print(
            f"{prefix}: score={float(score):.4f}, "
            f"mask_area={area} px, "
            f"area_fraction={area / (width * height):.3%}"
        )

print(f"\nSaved candidate masks and overlays to: {OUT}")
