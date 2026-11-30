from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.morphology import remove_small_holes


def clean_mask(
    mask: np.ndarray,
    min_component_area_px: int = 10,
    min_hole_area_px: int = 8,
) -> np.ndarray:
    processed = np.asarray(mask).astype(bool)
    if not np.any(processed):
        return processed

    if int(min_component_area_px) > 1:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            processed.astype(np.uint8), connectivity=8
        )
        keep = [
            label
            for label in range(1, count)
            if int(stats[label, cv2.CC_STAT_AREA]) >= max(1, int(min_component_area_px))
        ]
        if not keep:
            return np.zeros_like(processed, dtype=bool)
        processed = np.isin(labels, keep)

    if int(min_hole_area_px) > 0:
        processed = remove_small_holes(
            processed, max_size=int(min_hole_area_px), connectivity=2
        )

    return processed.astype(bool)
