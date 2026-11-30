"""Candidate mask selection for MobileSAM outputs.

MobileSAM returns several masks per box prompt. The highest predicted-IoU mask
is not always the best damage mask: it can cover a large patch of surrounding
pavement or a fragmented neighbourhood. This module scores every candidate on
predicted quality, containment within the YOLO box, plausible coverage,
fragmentation and class-specific shape.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .utils import safe_div

CRACK_CLASSES = {"longitudinal_crack", "transverse_crack"}
ALLIGATOR_CLASSES = {"alligator_crack"}
POTHOLE_CLASSES = {"pothole"}


def _clip_box(
    box: np.ndarray | list[float] | tuple[float, ...], width: int, height: int
) -> tuple[float, float, float, float]:
    values = np.asarray(box, dtype=np.float32).reshape(-1)
    if values.size != 4:
        raise ValueError(f"Expected a 4-value box, got {values}")
    x1, y1, x2, y2 = values.tolist()
    x1, x2 = sorted((float(x1), float(x2)))
    y1, y2 = sorted((float(y1), float(y2)))
    x1 = float(np.clip(x1, 0, width))
    x2 = float(np.clip(x2, 0, width))
    y1 = float(np.clip(y1, 0, height))
    y2 = float(np.clip(y2, 0, height))
    return x1, y1, x2, y2


def _rule_for(class_name: str, selection_config: dict[str, Any]) -> dict[str, Any]:
    if class_name in CRACK_CLASSES:
        key = "crack"
    elif class_name in ALLIGATOR_CLASSES:
        key = "alligator_crack"
    elif class_name in POTHOLE_CLASSES:
        key = "pothole"
    else:
        key = "default"
    return dict(selection_config.get(key) or selection_config.get("default") or {})


def _coverage_quality(coverage: float, rule: dict[str, Any]) -> float:
    low = float(rule.get("preferred_coverage_min", 0.01))
    high = float(rule.get("preferred_coverage_max", 0.75))
    if low <= 0:
        low = 1e-6
    if coverage <= 0:
        return 0.0
    if coverage < low:
        return float(np.clip(coverage / low, 0.0, 1.0))
    if coverage > high:
        if high >= 1.0:
            return 1.0
        return float(np.clip(1.0 - (coverage - high) / (1.0 - high), 0.0, 1.0))
    return 1.0


def _shape_quality(
    class_name: str, elongation: float, components: int, max_component_fraction: float
) -> float:
    elongation = max(1.0, float(elongation))
    if class_name in CRACK_CLASSES:
        return float(np.clip(elongation / 3.0, 0.0, 1.0))
    if class_name in ALLIGATOR_CLASSES:
        # Alligator cracking is a network, not a single elongated line.
        return float(np.clip(0.5 + 0.5 * max_component_fraction, 0.0, 1.0))
    if class_name in POTHOLE_CLASSES:
        if elongation <= 2.5:
            return 1.0
        return float(np.clip(2.5 / elongation, 0.0, 1.0))
    return 1.0


def evaluate_candidate(
    mask: np.ndarray,
    predicted_score: float,
    box: np.ndarray | list[float] | tuple[float, ...],
    class_name: str,
    image_shape: tuple[int, int],
    selection_config: dict[str, Any],
) -> dict[str, Any]:
    height, width = int(image_shape[0]), int(image_shape[1])
    mask = np.asarray(mask).astype(bool)
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got {mask.shape}")
    if mask.shape != (height, width):
        raise ValueError(f"Mask shape {mask.shape} does not match image {(height, width)}")

    rule = _rule_for(class_name, selection_config)
    weights = dict(selection_config.get("weights") or {})
    weights.update(dict(rule.get("weights") or {}))
    min_area = int(selection_config.get("min_area_px", 30))
    max_area_fraction = float(selection_config.get("max_area_fraction", 0.60))
    box_padding_ratio = float(selection_config.get("box_padding_ratio", 0.05))
    min_in_box_ratio = float(selection_config.get("min_in_box_ratio", 0.40))
    max_components = int(rule.get("max_components", 8))
    min_coverage = float(rule.get("min_coverage_of_box", 0.0))
    min_component_area = int(selection_config.get("min_component_area_px", 10))
    preferred_coverage_max = float(rule.get("preferred_coverage_max", 0.75))
    image_area_warning_fraction = float(
        selection_config.get("max_image_area_warning_fraction", max_area_fraction)
    )

    x1, y1, x2, y2 = _clip_box(box, width, height)
    box_width = max(0.0, x2 - x1)
    box_height = max(0.0, y2 - y1)
    box_area = max(1.0, box_width * box_height)

    pad_x = box_padding_ratio * box_width
    pad_y = box_padding_ratio * box_height
    px1 = int(np.floor(max(0.0, x1 - pad_x)))
    py1 = int(np.floor(max(0.0, y1 - pad_y)))
    px2 = int(np.ceil(min(float(width), x2 + pad_x)))
    py2 = int(np.ceil(min(float(height), y2 + pad_y)))
    padded_box = np.zeros((height, width), dtype=bool)
    if px2 > px1 and py2 > py1:
        padded_box[py1:py2, px1:px2] = True

    area = int(mask.sum())
    area_fraction = float(safe_div(area, height * width))
    coverage = float(safe_div(area, box_area))
    intersection = int(np.count_nonzero(mask & padded_box))
    in_box_ratio = float(safe_div(intersection, area))

    yolo_box_mask = np.zeros((height, width), dtype=bool)
    if x2 > x1 and y2 > y1:
        yolo_box_mask[int(math.floor(y1)) : int(math.ceil(y2)), int(math.floor(x1)) : int(math.ceil(x2))] = True
    box_intersection = int(np.count_nonzero(mask & yolo_box_mask))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    component_areas = [
        int(stats[label, cv2.CC_STAT_AREA])
        for label in range(1, count)
        if int(stats[label, cv2.CC_STAT_AREA]) >= max(1, min_component_area)
    ]
    components = len(component_areas)
    largest_component = max(component_areas) if component_areas else 0
    max_component_fraction = float(safe_div(largest_component, area))

    ys, xs = np.nonzero(mask)
    if xs.size:
        bbox_width = int(xs.max() - xs.min() + 1)
        bbox_height = int(ys.max() - ys.min() + 1)
    else:
        bbox_width = 0
        bbox_height = 0
    elongation = float(safe_div(max(bbox_width, bbox_height), max(1, min(bbox_width, bbox_height)), 1.0))

    coverage_quality = _coverage_quality(coverage, rule)
    fragmentation_quality = (
        0.5 * (1.0 / (1.0 + 0.6 * max(0, components - 1)))
        + 0.5 * max_component_fraction
    )
    shape_quality = _shape_quality(
        class_name, elongation, components, max_component_fraction
    )

    warnings: list[str] = []
    if coverage > preferred_coverage_max:
        warnings.append(
            f"Mask covers {coverage:.1%} of the YOLO box, above the preferred "
            f"{preferred_coverage_max:.1%}; review the processed mask."
        )
    if area_fraction > image_area_warning_fraction:
        warnings.append(
            f"Mask covers {area_fraction:.1%} of the BEV image, above the "
            f"configured review threshold {image_area_warning_fraction:.1%}."
        )

    rejection_reason = None
    if area <= 0:
        rejection_reason = "empty mask"
    elif area < min_area:
        rejection_reason = f"mask area {area}px below min_area_px={min_area}"
    elif area_fraction > max_area_fraction:
        rejection_reason = (
            f"mask covers {area_fraction:.1%} of image, above "
            f"max_area_fraction={max_area_fraction:.1%}"
        )
    elif coverage < min_coverage:
        rejection_reason = (
            f"mask covers only {coverage:.4%} of the YOLO box, below "
            f"min_coverage_of_box={min_coverage:.4%} for class {class_name}"
        )
    elif in_box_ratio < min_in_box_ratio:
        rejection_reason = (
            f"only {in_box_ratio:.1%} of mask lies inside padded YOLO box, "
            f"below min_in_box_ratio={min_in_box_ratio:.1%}"
        )
    elif components > max_components:
        rejection_reason = (
            f"{components} mask components exceed max_components={max_components}"
        )

    quality_terms = {
        "predicted_score": float(np.clip(predicted_score, 0.0, 1.0)),
        "in_box": float(np.clip(in_box_ratio, 0.0, 1.0)),
        "coverage": coverage_quality,
        "fragmentation": float(np.clip(fragmentation_quality, 0.0, 1.0)),
        "shape": float(np.clip(shape_quality, 0.0, 1.0)),
    }
    total_weight = sum(float(weights.get(key, 0.0)) for key in quality_terms)
    if total_weight <= 0:
        total_weight = 1.0
    selection_score = sum(
        float(weights.get(key, 0.0)) * value
        for key, value in quality_terms.items()
    ) / total_weight

    return {
        "predicted_score": float(predicted_score),
        "area_px": area,
        "area_fraction": area_fraction,
        "coverage_of_yolo_box": coverage,
        "in_box_ratio": in_box_ratio,
        "intersection_with_yolo_box_px": box_intersection,
        "connected_components": components,
        "component_areas_px": sorted(component_areas, reverse=True)[:20],
        "largest_component_fraction": max_component_fraction,
        "mask_bbox_width_px": bbox_width,
        "mask_bbox_height_px": bbox_height,
        "elongation": elongation,
        "quality_terms": quality_terms,
        "selection_score": float(selection_score),
        "warnings": warnings,
        "rejected": rejection_reason is not None,
        "rejection_reason": rejection_reason,
    }


def select_mask(
    masks: np.ndarray | list[np.ndarray],
    scores: np.ndarray | list[float],
    box: np.ndarray | list[float] | tuple[float, ...],
    class_name: str,
    image_shape: tuple[int, int],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Select the most suitable mask or return a structured failure."""
    selection_config = (config or {}).get("mask_selection", config or {})
    masks_array = np.asarray(masks)
    if masks_array.ndim == 2:
        masks_array = masks_array[None, ...]
    score_array = np.asarray(scores, dtype=np.float64).reshape(-1)

    if masks_array.size == 0 or masks_array.shape[0] == 0:
        return {
            "status": "failed",
            "selected_index": None,
            "mask": None,
            "predicted_score": None,
            "selection_score": None,
            "reason": "no masks returned by MobileSAM",
            "warnings": [],
            "candidates": [],
        }
    if score_array.size < masks_array.shape[0]:
        score_array = np.pad(
            score_array, (0, masks_array.shape[0] - score_array.size), constant_values=0.0
        )

    candidates: list[dict[str, Any]] = []
    best_index: int | None = None
    best_score = -1.0
    for index in range(masks_array.shape[0]):
        candidate = evaluate_candidate(
            masks_array[index],
            float(score_array[index]),
            box,
            class_name,
            image_shape,
            selection_config,
        )
        candidate["candidate_index"] = index
        candidates.append(candidate)
        if candidate["rejected"]:
            continue
        if (
            candidate["selection_score"] > best_score
            or (
                math.isclose(candidate["selection_score"], best_score)
                and best_index is not None
                and candidate["predicted_score"] > candidates[best_index]["predicted_score"]
            )
        ):
            best_score = candidate["selection_score"]
            best_index = index

    min_score = float(selection_config.get("min_selection_score", 0.0))
    if best_index is None:
        reasons = [candidate["rejection_reason"] for candidate in candidates if candidate["rejection_reason"]]
        reason = reasons[0] if reasons else "all candidates rejected"
        return {
            "status": "failed",
            "selected_index": None,
            "mask": None,
            "predicted_score": None,
            "selection_score": None,
            "reason": reason,
            "warnings": [],
            "candidates": candidates,
        }
    if best_score < min_score:
        return {
            "status": "failed",
            "selected_index": None,
            "mask": None,
            "predicted_score": None,
            "selection_score": float(best_score),
            "reason": (
                f"best selection score {best_score:.3f} below "
                f"min_selection_score={min_score}"
            ),
            "warnings": [],
            "candidates": candidates,
        }

    return {
        "status": "success",
        "selected_index": int(best_index),
        "mask": masks_array[best_index].astype(bool),
        "predicted_score": float(score_array[best_index]),
        "selection_score": float(best_score),
        "reason": None,
        "warnings": list(candidates[best_index].get("warnings", [])),
        "candidates": candidates,
    }
