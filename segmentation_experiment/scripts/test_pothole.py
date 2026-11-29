from pathlib import Path
import csv

import cv2
import numpy as np
import torch
from mobile_sam import sam_model_registry, SamPredictor

IMAGE = Path("datasets/new_ds_prepared/images/train/img0081_bev.jpg")
CHECKPOINT = Path("models/mobile_sam.pt")
OUT = Path("segmentation_experiment/outputs/img0081")
OUT.mkdir(parents=True, exist_ok=True)

# Temporary assumption: image width represents 3 metres.
METRES_PER_PIXEL = 3.0 / 1000.0

if not IMAGE.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE}")

image = cv2.imread(str(IMAGE))
if image is None:
    raise RuntimeError(f"Cannot read image: {IMAGE}")

h, w = image.shape[:2]
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Approximate boxes based on the screenshot.
# Adjust these if your original image differs from the screenshot.
boxes = {
    "lower_left_damage": [100, 740, 470, 930],
    "middle_right_damage": [650, 550, 860, 750],
}

device = "cuda" if torch.cuda.is_available() else "cpu"
sam = sam_model_registry["vit_t"](checkpoint=str(CHECKPOINT))
sam.to(device)
sam.eval()

predictor = SamPredictor(sam)
predictor.set_image(rgb)

rows = []

for region, coords in boxes.items():
    box = np.array(coords, dtype=np.float32)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, w - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, h - 1)

    masks, scores, _ = predictor.predict(
        box=box,
        multimask_output=True,
    )

    for i, (mask, score) in enumerate(zip(masks, scores), start=1):
        prefix = f"{region}_candidate{i}"
        binary = mask.astype(np.uint8) * 255
        cv2.imwrite(str(OUT / f"{prefix}_mask.png"), binary)

        overlay = image.copy()
        tint = np.zeros_like(image)
        tint[:] = (0, 255, 0)
        blended = cv2.addWeighted(image, 0.45, tint, 0.55, 0)
        overlay[mask] = blended[mask]

        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.imwrite(str(OUT / f"{prefix}_overlay.jpg"), overlay)

        ys, xs = np.where(mask)
        area_px = int(mask.sum())

        if area_px:
            box_w_px = int(xs.max() - xs.min() + 1)
            box_h_px = int(ys.max() - ys.min() + 1)
            area_m2 = area_px * METRES_PER_PIXEL**2
            width_m = box_w_px * METRES_PER_PIXEL
            length_m = box_h_px * METRES_PER_PIXEL
        else:
            box_w_px = box_h_px = 0
            area_m2 = width_m = length_m = 0.0

        rows.append({
            "region": region,
            "candidate": i,
            "sam_score": float(score),
            "area_pixels": area_px,
            "area_m2_assuming_3m_width": area_m2,
            "bbox_width_m_assuming_3m_width": width_m,
            "bbox_height_m_assuming_3m_width": length_m,
        })

        print(
            f"{prefix}: score={score:.3f}, "
            f"area={area_m2:.4f} m², "
            f"bbox={width_m:.3f} x {length_m:.3f} m"
        )

with open(OUT / "measurements.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved masks, overlays and CSV to {OUT.resolve()}")
