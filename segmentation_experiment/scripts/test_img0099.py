from pathlib import Path

import cv2
import numpy as np
import torch
from mobile_sam import sam_model_registry, SamPredictor

IMAGE = Path("datasets/new_ds_prepared/images/train/img0099_bev.jpg")
CHECKPOINT = Path("models/mobile_sam.pt")
OUT = Path("segmentation_experiment/outputs/img0099")
OUT.mkdir(parents=True, exist_ok=True)

if not IMAGE.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE}")

image_bgr = cv2.imread(str(IMAGE))
if image_bgr is None:
    raise RuntimeError(f"Could not read {IMAGE}")

height, width = image_bgr.shape[:2]
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# Approximate prompts based on the box in your screenshot.
# Coordinates: x1, y1, x2, y2.
boxes = [
    ("broad",  [665, 625, 815, 990]),
    ("medium", [690, 700, 780, 990]),
    ("tight",  [705, 760, 760, 990]),
]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Image: {IMAGE} ({width}x{height})")
print(f"Device: {device}")

sam = sam_model_registry["vit_t"](checkpoint=str(CHECKPOINT))
sam.to(device)
sam.eval()

predictor = SamPredictor(sam)
predictor.set_image(image_rgb)

for name, coords in boxes:
    box = np.array(coords, dtype=np.float32)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, width - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, height - 1)

    masks, scores, _ = predictor.predict(
        box=box,
        multimask_output=True,
    )

    for i, (mask, score) in enumerate(zip(masks, scores), start=1):
        prefix = f"{name}_candidate{i}"
        binary = mask.astype(np.uint8) * 255

        cv2.imwrite(str(OUT / f"{prefix}_mask.png"), binary)

        overlay = image_bgr.copy()
        tint = np.zeros_like(image_bgr)
        tint[:] = (0, 255, 0)
        blended = cv2.addWeighted(image_bgr, 0.45, tint, 0.55, 0)
        overlay[mask] = blended[mask]

        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)

        cv2.imwrite(str(OUT / f"{prefix}_overlay.jpg"), overlay)

        print(
            f"{prefix}: score={float(score):.4f}, "
            f"mask area={int(mask.sum())} pixels"
        )

print(f"\nOutputs saved to: {OUT.resolve()}")
