from pathlib import Path
import csv

import cv2
import numpy as np
from skimage.morphology import skeletonize

BASE = Path("segmentation_experiment/outputs/img0099")
OUT = BASE / "measurements"
OUT.mkdir(parents=True, exist_ok=True)

# Temporary calibration assumption:
# 1000 pixels across the image = 3 metres.
METRES_PER_PIXEL = 3.0 / 1000.0

mask_paths = sorted(BASE.glob("*_mask.png"))

if not mask_paths:
    raise FileNotFoundError(
        f"No masks found in {BASE}. Run test_img0099.py first."
    )

results = []

for path in mask_paths:
    mask_img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask_img is None:
        print(f"Skipping unreadable mask: {path}")
        continue

    mask = mask_img > 127
    ys, xs = np.where(mask)

    if len(xs) == 0:
        print(f"Skipping empty mask: {path.name}")
        continue

    # Keep the largest connected component to reduce isolated noise.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = labels == largest

    # Pixel area.
    area_px = int(mask.sum())

    # Bounding-box dimensions.
    ys, xs = np.where(mask)
    bbox_width_px = int(xs.max() - xs.min() + 1)
    bbox_height_px = int(ys.max() - ys.min() + 1)

    # Skeleton and approximate 8-connected path length.
    skeleton = skeletonize(mask)
    sk_y, sk_x = np.where(skeleton)

    length_px = 0.0
    sk = skeleton.astype(np.uint8)

    # Count each undirected neighboring edge once.
    for dy, dx, weight in [
        (0, 1, 1.0),
        (1, -1, np.sqrt(2)),
        (1, 0, 1.0),
        (1, 1, np.sqrt(2)),
    ]:
        y0 = max(0, -dy)
        y1 = min(sk.shape[0], sk.shape[0] - dy)
        x0 = max(0, -dx)
        x1 = min(sk.shape[1], sk.shape[1] - dx)

        a = sk[y0:y1, x0:x1]
        b = sk[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        length_px += float(np.count_nonzero(a & b)) * weight

    # Width from the Euclidean distance transform at skeleton pixels.
    distance = cv2.distanceTransform(
        mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    widths_px = 2.0 * distance[sk_y, sk_x]

    mean_width_px = float(np.mean(widths_px)) if len(widths_px) else 0.0
    max_width_px = float(np.max(widths_px)) if len(widths_px) else 0.0

    # Find the corresponding SAM score from the existing overlay log
    # if available; otherwise leave it blank.
    sam_score = ""

    result = {
        "mask": path.name,
        "sam_score": sam_score,
        "area_px2": area_px,
        "area_m2_assuming_3m_width": area_px * METRES_PER_PIXEL**2,
        "skeleton_length_px_approx": length_px,
        "skeleton_length_m_approx": length_px * METRES_PER_PIXEL,
        "mean_width_px_est": mean_width_px,
        "mean_width_mm_est": mean_width_px * METRES_PER_PIXEL * 1000,
        "max_width_px_est": max_width_px,
        "max_width_mm_est": max_width_px * METRES_PER_PIXEL * 1000,
        "bbox_width_px": bbox_width_px,
        "bbox_height_px": bbox_height_px,
        "bbox_width_m": bbox_width_px * METRES_PER_PIXEL,
        "bbox_height_m": bbox_height_px * METRES_PER_PIXEL,
    }
    results.append(result)

    # Save a visual audit: original image + green mask + red skeleton.
    image_path = Path("datasets/new_ds_prepared/images/train/img0099_bev.jpg")
    image = cv2.imread(str(image_path))

    if image is not None:
        overlay = image.copy()
        green = np.zeros_like(image)
        green[:] = (0, 255, 0)
        blended = cv2.addWeighted(image, 0.55, green, 0.45, 0)
        overlay[mask] = blended[mask]
        overlay[skeleton] = (0, 0, 255)

        cv2.imwrite(
            str(OUT / f"{path.stem}_measured.jpg"), overlay
        )

    print(f"\n{path.name}")
    for key, value in result.items():
        print(f"  {key}: {value}")

csv_path = OUT / "crack_measurements.csv"

if results:
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

print(f"\nCSV saved to: {csv_path.resolve()}")
print(f"Measurement overlays saved to: {OUT.resolve()}")
