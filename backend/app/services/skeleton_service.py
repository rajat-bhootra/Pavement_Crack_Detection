"""One-pixel skeleton generation and visualisations."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize


def filter_small_components(mask: np.ndarray, min_area_px: int = 10) -> np.ndarray:
    mask_u8 = np.asarray(mask).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    keep = [
        label
        for label in range(1, count)
        if int(stats[label, cv2.CC_STAT_AREA]) >= max(1, int(min_area_px))
    ]
    if not keep:
        return np.zeros_like(mask_u8, dtype=bool)
    return np.isin(labels, keep)


def build_skeleton(mask: np.ndarray, min_component_area_px: int = 10) -> np.ndarray:
    """Return a one-pixel-wide boolean skeleton for the retained components."""
    filtered = filter_small_components(mask, min_component_area_px)
    if not np.any(filtered):
        return np.zeros_like(filtered, dtype=bool)
    return skeletonize(filtered).astype(bool)


def skeleton_image(skeleton: np.ndarray) -> np.ndarray:
    """White one-pixel skeleton on a black background."""
    canvas = np.zeros((*skeleton.shape[:2], 3), dtype=np.uint8)
    canvas[np.asarray(skeleton).astype(bool)] = (255, 255, 255)
    return canvas


def diagnostic_skeleton_overlay(
    image_bgr: np.ndarray,
    network_skeleton: np.ndarray,
    pruned_skeleton: np.ndarray,
    main_path: np.ndarray,
) -> np.ndarray:
    canvas = image_bgr.copy()
    layers = (
        (network_skeleton, (0, 0, 255)),
        (pruned_skeleton, (255, 0, 0)),
        (main_path, (0, 255, 0)),
    )
    for layer, color in layers:
        layer_u8 = np.asarray(layer).astype(np.uint8)
        if not np.any(layer_u8):
            continue
        visible = cv2.dilate(
            layer_u8, np.ones((2, 2), np.uint8), iterations=1
        ).astype(bool)
        canvas[visible] = color
    return canvas


def skeleton_overlay(image_bgr: np.ndarray, skeleton: np.ndarray) -> np.ndarray:
    """Draw the skeleton on the BEV in red (dilated only for display)."""
    canvas = image_bgr.copy()
    skeleton_u8 = np.asarray(skeleton).astype(np.uint8)
    if not np.any(skeleton_u8):
        return canvas
    visible = cv2.dilate(
        skeleton_u8, np.ones((2, 2), np.uint8), iterations=1
    ).astype(bool)
    canvas[visible] = (0, 0, 255)
    return canvas


def combined_visualization(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    skeleton: np.ndarray,
    box: np.ndarray | list[float] | tuple[float, ...] | None = None,
    label: str | None = None,
) -> np.ndarray:
    """BEV with a translucent mask, a visible skeleton and the YOLO box."""
    canvas = image_bgr.copy()
    selected = np.asarray(mask).astype(bool)
    if np.any(selected):
        tint = np.zeros_like(canvas)
        tint[:] = (0, 200, 0)
        blended = cv2.addWeighted(canvas, 0.6, tint, 0.4, 0)
        canvas[selected] = blended[selected]
        contours, _ = cv2.findContours(
            selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, (0, 255, 0), 2)
    skeleton_u8 = np.asarray(skeleton).astype(np.uint8)
    if np.any(skeleton_u8):
        visible = cv2.dilate(skeleton_u8, np.ones((2, 2), np.uint8), iterations=1).astype(bool)
        canvas[visible] = (0, 0, 255)
    if box is not None:
        x1, y1, x2, y2 = [int(round(float(value))) for value in box]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 0, 255), 2)
    if label:
        cv2.putText(
            canvas,
            label,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def skeleton_stats(skeleton: np.ndarray) -> dict[str, Any]:
    pixels = int(np.count_nonzero(skeleton))
    return {"skeleton_pixels": pixels, "empty": pixels == 0}
