"""Class-aware measurements derived from binary segmentation masks."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .skeleton_graph import analyze_skeleton
from .utils import safe_div

CRACK_CLASSES = {"longitudinal_crack", "transverse_crack"}
ALLIGATOR_CLASSES = {"alligator_crack"}
POTHOLE_CLASSES = {"pothole"}

SKELETON_OFFSETS = {
    "horizontal": (0, 1),
    "vertical": (1, 0),
    "diag_pos": (1, 1),
    "diag_neg": (1, -1),
}


def _component_analysis(mask: np.ndarray, min_area_px: int) -> dict[str, Any]:
    mask_u8 = mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    areas: list[int] = []
    valid_labels: list[int] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= max(1, int(min_area_px)):
            areas.append(area)
            valid_labels.append(label)
    areas.sort(reverse=True)
    if valid_labels:
        analysis_mask = np.isin(labels, valid_labels)
    else:
        analysis_mask = np.zeros_like(mask, dtype=bool)
    return {
        "connected_components": len(valid_labels),
        "component_areas_px": areas[:20],
        "largest_component_area_px": areas[0] if areas else 0,
        "analysis_area_px": int(analysis_mask.sum()),
        "analysis_mask": analysis_mask,
    }


def _contour_perimeter(mask: np.ndarray) -> float:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    return float(sum(cv2.arcLength(contour, True) for contour in contours))


def skeleton_edge_counts(skeleton: np.ndarray) -> dict[str, int]:
    """Count undirected 8-connected skeleton edges by direction."""
    sk = skeleton.astype(np.uint8)
    height, width = sk.shape
    counts: dict[str, int] = {}
    for name, (dy, dx) in SKELETON_OFFSETS.items():
        y0 = max(0, -dy)
        y1 = min(height, height - dy)
        x0 = max(0, -dx)
        x1 = min(width, width - dx)
        if y1 <= y0 or x1 <= x0:
            counts[name] = 0
            continue
        first = sk[y0:y1, x0:x1]
        second = sk[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        counts[name] = int(np.count_nonzero(first & second))
    return counts


def skeleton_length_px(skeleton: np.ndarray) -> float:
    counts = skeleton_edge_counts(skeleton)
    return float(
        counts["horizontal"]
        + counts["vertical"]
        + (counts["diag_pos"] + counts["diag_neg"]) * math.sqrt(2.0)
    )


def crack_widths_px(
    mask: np.ndarray,
    skeleton: np.ndarray,
    percentile: float = 95.0,
    trimmed_percentile: float = 5.0,
) -> dict[str, float | None]:
    """Estimate local crack width twice the distance transform at skeleton pixels."""
    mask_u8 = mask.astype(np.uint8)
    if not np.any(skeleton) or not np.any(mask_u8):
        return {
            "mean_width_px": None,
            "median_width_px": None,
            "max_width_px": None,
            "min_width_px": None,
            "p95_width_px": None,
            "trimmed_mean_width_px": None,
            "width_pixels_used": 0,
        }
    distance = cv2.distanceTransform(mask_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sk_y, sk_x = np.nonzero(skeleton)
    widths = 2.0 * distance[sk_y, sk_x]
    widths = widths[np.isfinite(widths) & (widths > 0)]
    if widths.size == 0:
        return {
            "mean_width_px": None,
            "median_width_px": None,
            "max_width_px": None,
            "min_width_px": None,
            "p95_width_px": None,
            "trimmed_mean_width_px": None,
            "width_pixels_used": 0,
        }
    low = float(np.percentile(widths, trimmed_percentile))
    high = float(np.percentile(widths, 100.0 - trimmed_percentile))
    trimmed = widths[(widths >= low) & (widths <= high)]
    return {
        "mean_width_px": float(np.mean(widths)),
        "median_width_px": float(np.median(widths)),
        "max_width_px": float(np.max(widths)),
        "min_width_px": float(np.min(widths)),
        "p95_width_px": float(np.percentile(widths, percentile)),
        "trimmed_mean_width_px": float(np.mean(trimmed)) if trimmed.size else float(np.mean(widths)),
        "width_pixels_used": int(widths.size),
    }


def _normal_scales(
    skeleton: np.ndarray, scale_x_m_per_px: float, scale_y_m_per_px: float
) -> np.ndarray:
    ys, xs = np.nonzero(skeleton)
    points = {(int(y), int(x)) for y, x in zip(ys, xs)}
    scales: list[float] = []
    for y, x in zip(ys, xs):
        tangent_y = 0.0
        tangent_x = 0.0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                if (int(y) + dy, int(x) + dx) in points:
                    tangent_y += float(dy)
                    tangent_x += float(dx)
        magnitude = math.hypot(tangent_y, tangent_x)
        if magnitude == 0:
            tangent_y, tangent_x, magnitude = 0.0, 1.0, 1.0
        normal_x = -tangent_y / magnitude
        normal_y = tangent_x / magnitude
        scales.append(
            math.hypot(
                scale_x_m_per_px * normal_x,
                scale_y_m_per_px * normal_y,
            )
        )
    return np.asarray(scales, dtype=np.float64)


def crack_widths_physical_mm(
    mask: np.ndarray,
    skeleton: np.ndarray,
    scale_x_m_per_px: float,
    scale_y_m_per_px: float,
    percentile: float = 95.0,
    trimmed_percentile: float = 5.0,
) -> dict[str, float | None]:
    empty: dict[str, float | None] = {
        "physical_mean_width_mm": None,
        "physical_median_width_mm": None,
        "physical_max_width_mm": None,
        "physical_min_width_mm": None,
        "physical_p95_width_mm": None,
        "physical_trimmed_mean_width_mm": None,
    }
    if not np.any(skeleton) or not np.any(mask):
        return empty

    distance = cv2.distanceTransform(
        np.asarray(mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    ys, xs = np.nonzero(skeleton)
    widths_px = 2.0 * distance[ys, xs]
    scales = _normal_scales(skeleton, scale_x_m_per_px, scale_y_m_per_px)
    widths_mm = widths_px * scales * 1000.0
    widths_mm = widths_mm[np.isfinite(widths_mm) & (widths_mm > 0)]
    if widths_mm.size == 0:
        return empty

    low = float(np.percentile(widths_mm, trimmed_percentile))
    high = float(np.percentile(widths_mm, 100.0 - trimmed_percentile))
    trimmed = widths_mm[(widths_mm >= low) & (widths_mm <= high)]
    return {
        "physical_mean_width_mm": float(np.mean(widths_mm)),
        "physical_median_width_mm": float(np.median(widths_mm)),
        "physical_max_width_mm": float(np.max(widths_mm)),
        "physical_min_width_mm": float(np.min(widths_mm)),
        "physical_p95_width_mm": float(np.percentile(widths_mm, percentile)),
        "physical_trimmed_mean_width_mm": float(np.mean(trimmed))
        if trimmed.size
        else float(np.mean(widths_mm)),
    }


def _empty_measurement() -> dict[str, Any]:
    return {
        "mask_is_empty": True,
        "mask_area_px": 0,
        "mask_bbox_x1_px": None,
        "mask_bbox_y1_px": None,
        "mask_bbox_x2_px": None,
        "mask_bbox_y2_px": None,
        "bbox_width_px": 0,
        "bbox_height_px": 0,
        "mask_bbox_width_px": 0,
        "mask_bbox_height_px": 0,
        "contour_perimeter_px": 0.0,
        "yolo_box_area_px": 0.0,
        "coverage_ratio_in_yolo_box": 0.0,
        "mask_in_box_ratio": 0.0,
        "connected_components": 0,
        "component_areas_px": [],
        "largest_component_area_px": 0,
        "analysis_area_px": 0,
        "skeleton_pixels": 0,
        "skeleton_length_px": 0.0,
        "network_length_px": 0.0,
        "pruned_network_length_px": 0.0,
        "pruned_skeleton_pixels": 0,
        "main_path_length_px": 0.0,
        "main_path_pixels": 0,
        "endpoint_count": 0,
        "junction_pixels": 0,
        "branch_count": 0,
        "branch_prune_threshold_px": 0.0,
        "width_skeleton_pixels": 0,
        "skeleton_horizontal_edges": 0,
        "skeleton_vertical_edges": 0,
        "skeleton_diag_pos_edges": 0,
        "skeleton_diag_neg_edges": 0,
        "pruned_network_horizontal_edges": 0,
        "pruned_network_vertical_edges": 0,
        "pruned_network_diag_pos_edges": 0,
        "pruned_network_diag_neg_edges": 0,
        "main_path_horizontal_edges": 0,
        "main_path_vertical_edges": 0,
        "main_path_diag_pos_edges": 0,
        "main_path_diag_neg_edges": 0,
        "mean_width_px": None,
        "median_width_px": None,
        "max_width_px": None,
        "min_width_px": None,
        "p95_width_px": None,
        "trimmed_mean_width_px": None,
        "width_pixels_used": 0,
        "equivalent_diameter_px": 0.0,
        "measurement_notes": "empty mask",
    }


def measure_mask(
    mask: np.ndarray,
    yolo_box: np.ndarray | list[float] | tuple[float, ...],
    class_name: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure one binary mask using class-specific logic.

    The mask may be fragmented. General measurements use the whole mask;
    skeleton and width statistics use components at or above
    ``min_component_area_px`` to reduce the influence of isolated specks.
    """
    config = config or {}
    min_component_area_px = int(config.get("min_component_area_px", 10))
    width_percentile = float(config.get("width_percentile", 95))
    trimmed_percentile = float(config.get("trimmed_percentile", 5))

    mask = np.asarray(mask).astype(bool)
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}")
    if not np.any(mask):
        return _empty_measurement()

    box = np.asarray(yolo_box, dtype=np.float32).reshape(-1)
    if box.size != 4:
        raise ValueError(f"Expected a 4-value box, got {box}")
    height, width = mask.shape
    x1, y1, x2, y2 = box
    x1 = float(np.clip(x1, 0, width))
    x2 = float(np.clip(x2, 0, width))
    y1 = float(np.clip(y1, 0, height))
    y2 = float(np.clip(y2, 0, height))
    if x2 <= x1 or y2 <= y1:
        box_mask = np.zeros_like(mask, dtype=bool)
        box_area = 1.0
    else:
        box_mask = np.zeros_like(mask, dtype=bool)
        box_mask[int(math.floor(y1)) : int(math.ceil(y2)), int(math.floor(x1)) : int(math.ceil(x2))] = True
        box_area = float(max(1.0, (x2 - x1) * (y2 - y1)))

    ys, xs = np.nonzero(mask)
    bbox_x1 = int(xs.min())
    bbox_y1 = int(ys.min())
    bbox_x2 = int(xs.max())
    bbox_y2 = int(ys.max())
    bbox_width = int(bbox_x2 - bbox_x1 + 1)
    bbox_height = int(bbox_y2 - bbox_y1 + 1)

    area_px = int(mask.sum())
    intersection = int(np.count_nonzero(mask & box_mask))
    components = _component_analysis(mask, min_component_area_px)
    analysis_mask = components["analysis_mask"]

    measurement: dict[str, Any] = {
        "mask_is_empty": False,
        "mask_area_px": area_px,
        "mask_bbox_x1_px": bbox_x1,
        "mask_bbox_y1_px": bbox_y1,
        "mask_bbox_x2_px": bbox_x2,
        "mask_bbox_y2_px": bbox_y2,
        # bbox_* is the segmented mask bbox. yolo bbox dims are recorded by the
        # detection layer separately.
        "bbox_width_px": bbox_width,
        "bbox_height_px": bbox_height,
        "mask_bbox_width_px": bbox_width,
        "mask_bbox_height_px": bbox_height,
        "contour_perimeter_px": _contour_perimeter(mask),
        "yolo_box_area_px": box_area,
        "coverage_ratio_in_yolo_box": float(safe_div(intersection, box_area)),
        "mask_in_box_ratio": float(safe_div(intersection, area_px)),
        "connected_components": components["connected_components"],
        "component_areas_px": components["component_areas_px"],
        "largest_component_area_px": components["largest_component_area_px"],
        "analysis_area_px": components["analysis_area_px"],
        "skeleton_pixels": 0,
        "skeleton_length_px": 0.0,
        "network_length_px": 0.0,
        "pruned_network_length_px": 0.0,
        "pruned_skeleton_pixels": 0,
        "main_path_length_px": 0.0,
        "main_path_pixels": 0,
        "endpoint_count": 0,
        "junction_pixels": 0,
        "branch_count": 0,
        "branch_prune_threshold_px": 0.0,
        "width_skeleton_pixels": 0,
        "skeleton_horizontal_edges": 0,
        "skeleton_vertical_edges": 0,
        "skeleton_diag_pos_edges": 0,
        "skeleton_diag_neg_edges": 0,
        "pruned_network_horizontal_edges": 0,
        "pruned_network_vertical_edges": 0,
        "pruned_network_diag_pos_edges": 0,
        "pruned_network_diag_neg_edges": 0,
        "main_path_horizontal_edges": 0,
        "main_path_vertical_edges": 0,
        "main_path_diag_pos_edges": 0,
        "main_path_diag_neg_edges": 0,
        "mean_width_px": None,
        "median_width_px": None,
        "max_width_px": None,
        "min_width_px": None,
        "p95_width_px": None,
        "trimmed_mean_width_px": None,
        "width_pixels_used": 0,
        "equivalent_diameter_px": float(math.sqrt(4.0 * area_px / math.pi)),
    }

    if class_name in CRACK_CLASSES or class_name in ALLIGATOR_CLASSES:
        skeleton = skeletonize(analysis_mask)
        graph = analyze_skeleton(skeleton, config)
        graph_metrics = {
            key: value
            for key, value in graph.items()
            if key
            not in ("main_path_mask", "pruned_skeleton", "width_skeleton")
        }
        measurement.update(graph_metrics)
        measurement["skeleton_length_px"] = graph["network_length_px"]
        measurement.update(
            crack_widths_px(
                analysis_mask,
                graph["width_skeleton"],
                percentile=width_percentile,
                trimmed_percentile=trimmed_percentile,
            )
        )

        if class_name in CRACK_CLASSES:
            if graph["main_path_length_px"] <= 0:
                note = "skeletonization produced no measurable path"
            else:
                note = (
                    "main_path_length_px is the primary single-crack length; "
                    "network_length_px includes every branch and component"
                )
                if graph["branch_count"] > 0:
                    note += (
                        f"; {graph['branch_count']} terminal branches were detected "
                        "and short spurs were excluded from pruned metrics"
                    )
            measurement["measurement_notes"] = note
        else:
            measurement["measurement_notes"] = (
                "alligator crack: network length is an additional indicative "
                "metric, not a single crack length; area, perimeter, components "
                "and bounding dimensions are the primary measures"
            )
    elif class_name in POTHOLE_CLASSES:
        measurement["measurement_notes"] = (
            "pothole: area, perimeter, bounding dimensions and equivalent "
            "diameter are the primary measures"
        )
    else:
        measurement["measurement_notes"] = (
            f"generic damage measurement for class '{class_name}'"
        )

    return measurement


def summary_counts(measurements: list[dict[str, Any]]) -> dict[str, Any]:
    """Small helper used by reports/tests for aggregate measurement stats."""
    if not measurements:
        return {"count": 0, "total_area_px": 0, "total_skeleton_length_px": 0.0}
    return {
        "count": len(measurements),
        "total_area_px": int(sum(int(item.get("mask_area_px") or 0) for item in measurements)),
        "total_skeleton_length_px": float(
            sum(float(item.get("skeleton_length_px") or 0.0) for item in measurements)
        ),
    }
