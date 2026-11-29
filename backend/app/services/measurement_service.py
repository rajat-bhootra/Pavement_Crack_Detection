"""Class-aware mask measurement and physical calibration."""

from __future__ import annotations

from typing import Any

import numpy as np

from crack_analysis.src.calibration import Calibration
from crack_analysis.src.crack_measurement import (
    ALLIGATOR_CLASSES,
    CRACK_CLASSES,
    POTHOLE_CLASSES,
    measure_mask,
)

from ..config import measurement_config


def _calibration(
    scale_x_m_per_px: float | None, scale_y_m_per_px: float | None
) -> Calibration:
    default: dict[str, Any] = {
        "scale_x_m_per_px": scale_x_m_per_px,
        "scale_y_m_per_px": scale_y_m_per_px,
        "notes": "Scale derived from the homography physical dimensions.",
    }
    return Calibration(
        {"assume_uniform_pixels": False, "default": default, "images": {}}
    )


def emphasis_for(class_name: str) -> dict[str, Any]:
    if class_name in CRACK_CLASSES:
        return {
            "family": "linear_crack",
            "primary": ["skeleton_length", "mean_width", "max_width", "area"],
            "length_meaningful": True,
            "note": (
                "Skeleton length and width statistics are the primary measures. "
                "Branches are included in the skeleton length."
            ),
        }
    if class_name in ALLIGATOR_CLASSES:
        return {
            "family": "alligator_crack",
            "primary": ["area", "perimeter", "bbox", "connected_components"],
            "length_meaningful": False,
            "note": (
                "Alligator cracking is a network. Area, perimeter, extent and "
                "connectivity are primary; skeleton length is supplementary."
            ),
        }
    if class_name in POTHOLE_CLASSES:
        return {
            "family": "pothole",
            "primary": ["area", "perimeter", "bbox", "equivalent_diameter"],
            "length_meaningful": False,
            "note": (
                "Potholes are measured by area, perimeter, bounding dimensions "
                "and equivalent diameter; crack length is not meaningful."
            ),
        }
    return {
        "family": "generic",
        "primary": ["area", "perimeter", "bbox"],
        "length_meaningful": False,
        "note": "Generic damage measurements.",
    }


def measure(
    mask: np.ndarray,
    box: np.ndarray | list[float] | tuple[float, ...],
    class_name: str,
    scale_x_m_per_px: float | None = None,
    scale_y_m_per_px: float | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure a binary mask and attach calibrated physical fields."""
    measurement = measure_mask(
        mask, box, class_name, config or measurement_config()
    )
    calibration = _calibration(scale_x_m_per_px, scale_y_m_per_px)
    calibration_result = calibration.for_image("analysis", None, None)
    physical = calibration.convert(measurement, calibration_result)
    result = {
        **measurement,
        **physical,
        "emphasis": emphasis_for(class_name),
        "calibration": {
            "status": calibration_result.status,
            "scale_x_m_per_px": calibration_result.scale_x_m_per_px,
            "scale_y_m_per_px": calibration_result.scale_y_m_per_px,
            "notes": calibration_result.notes,
        },
    }
    return result


def measurement_summary(measurements: list[dict[str, Any]]) -> dict[str, Any]:
    if not measurements:
        return {
            "count": 0,
            "total_area_px": 0,
            "total_length_px": 0.0,
            "total_area_m2": None,
            "total_length_m": None,
        }
    total_area_px = sum(int(item.get("mask_area_px") or 0) for item in measurements)
    total_length_px = sum(
        float(item.get("skeleton_length_px") or 0.0) for item in measurements
    )
    areas_m2 = [
        float(item["physical_area_m2"])
        for item in measurements
        if item.get("physical_area_m2") is not None
    ]
    lengths_m = [
        float(item["physical_length_m"])
        for item in measurements
        if item.get("physical_length_m") is not None
    ]
    return {
        "count": len(measurements),
        "total_area_px": total_area_px,
        "total_length_px": total_length_px,
        "total_area_m2": sum(areas_m2) if len(areas_m2) == len(measurements) else None,
        "total_length_m": sum(lengths_m) if len(lengths_m) == len(measurements) else None,
    }
