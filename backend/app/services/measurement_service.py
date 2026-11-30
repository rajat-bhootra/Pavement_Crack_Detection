"""Class-aware mask measurement and physical calibration."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from crack_analysis.src.calibration import Calibration
from crack_analysis.src.crack_measurement import (
    ALLIGATOR_CLASSES,
    CRACK_CLASSES,
    POTHOLE_CLASSES,
    crack_widths_physical_mm,
    measure_mask,
)
from crack_analysis.src.skeleton_graph import analyze_skeleton

from ..config import measurement_config
from .skeleton_service import build_skeleton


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
            "primary": ["main_path_length", "mean_width", "max_width", "area"],
            "length_meaningful": True,
            "note": (
                "Main-path length is the primary single-crack measure. Network "
                "length keeps all branches for diagnostics and is not used as a "
                "single-crack length."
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


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def validate_measurement(
    measurement: dict[str, Any],
    config: dict[str, Any] | None = None,
    slab_width_m: float | None = None,
    slab_length_m: float | None = None,
) -> dict[str, Any]:
    config = config or measurement_config()
    warnings: list[str] = []
    checks: dict[str, Any] = {}
    coverage = _finite(measurement.get("coverage_ratio_in_yolo_box"))
    coverage_limit = _finite(config.get("max_coverage_warning_ratio"))
    if coverage is not None and coverage_limit is not None:
        checks["coverage_ratio"] = coverage
        if coverage > coverage_limit:
            warnings.append(
                f"Mask covers {coverage:.1%} of the YOLO box; inspect the original "
                "and processed mask before trusting length or width."
            )

    mean_width_mm = _finite(measurement.get("physical_mean_width_mm"))
    mean_width_limit = _finite(config.get("max_mean_width_warning_mm"))
    if mean_width_mm is not None and mean_width_limit is not None:
        checks["mean_width_mm"] = mean_width_mm
        if mean_width_mm > mean_width_limit:
            warnings.append(
                f"Mean width {mean_width_mm:.1f} mm exceeds the configured review "
                f"threshold of {mean_width_limit:.1f} mm."
            )

    p95_width_mm = _finite(measurement.get("physical_p95_width_mm"))
    p95_width_limit = _finite(config.get("max_p95_width_warning_mm"))
    if p95_width_mm is not None and p95_width_limit is not None:
        checks["p95_width_mm"] = p95_width_mm
        if p95_width_mm > p95_width_limit:
            warnings.append(
                f"p95 width {p95_width_mm:.1f} mm suggests the mask may include "
                "non-crack pavement or a junction."
            )

    main_path_mm = _finite(measurement.get("physical_main_path_mm"))
    width_m = _finite(slab_width_m)
    length_m = _finite(slab_length_m)
    if main_path_mm is not None and width_m and length_m and width_m > 0 and length_m > 0:
        diagonal_mm = math.hypot(width_m, length_m) * 1000.0
        tolerance = _finite(config.get("main_path_diagonal_tolerance_ratio")) or 1.0
        checks["slab_diagonal_mm"] = diagonal_mm
        checks["main_path_to_diagonal_ratio"] = main_path_mm / diagonal_mm
        if main_path_mm > diagonal_mm * tolerance:
            warnings.append(
                f"Main path {main_path_mm / 1000:.3f} m exceeds the slab diagonal "
                f"{diagonal_mm / 1000:.3f} m; the selected mask is probably not a "
                "single crack path."
            )

    components = _finite(measurement.get("connected_components"))
    component_limit = _finite(config.get("max_components_warning"))
    if components is not None and component_limit is not None:
        checks["connected_components"] = components
        if components > component_limit:
            warnings.append(
                f"The processed mask has {int(components)} disconnected components."
            )

    branches = _finite(measurement.get("branch_count"))
    branch_limit = _finite(config.get("max_branches_warning"))
    if branches is not None and branch_limit is not None:
        checks["branch_count"] = branches
        if branches > branch_limit:
            warnings.append(
                f"The skeleton has {int(branches)} terminal branches; inspect the "
                "pruned skeleton and main-path overlay."
            )

    return {
        "status": "needs_review" if warnings else "ok",
        "warnings": warnings,
        "checks": checks,
    }


def measure(
    mask: np.ndarray,
    box: np.ndarray | list[float] | tuple[float, ...],
    class_name: str,
    scale_x_m_per_px: float | None = None,
    scale_y_m_per_px: float | None = None,
    config: dict[str, Any] | None = None,
    slab_width_m: float | None = None,
    slab_length_m: float | None = None,
) -> dict[str, Any]:
    """Measure a binary mask and attach calibrated physical fields."""
    settings = dict(config or measurement_config())
    measurement = measure_mask(mask, box, class_name, settings)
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

    if (
        calibration_result.status == "calibrated"
        and (class_name in CRACK_CLASSES or class_name in ALLIGATOR_CLASSES)
        and scale_x_m_per_px is not None
        and scale_y_m_per_px is not None
    ):
        skeleton = build_skeleton(
            mask, int(settings.get("min_component_area_px", 10))
        )
        graph = analyze_skeleton(skeleton, settings)
        result.update(
            crack_widths_physical_mm(
                mask,
                graph["width_skeleton"],
                scale_x_m_per_px,
                scale_y_m_per_px,
                percentile=float(settings.get("width_percentile", 95)),
                trimmed_percentile=float(settings.get("trimmed_percentile", 5)),
            )
        )
        result["calibration_notes"] = str(
            result.get("calibration_notes", "")
        ).replace(
            "anisotropic pixels: width uses mean of X/Y scales",
            "anisotropic pixels: width uses local normal direction",
        )

    result["validation"] = validate_measurement(
        result,
        settings,
        slab_width_m=slab_width_m,
        slab_length_m=slab_length_m,
    )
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
    main_paths_m = [
        float(item["physical_main_path_m"])
        for item in measurements
        if item.get("physical_main_path_m") is not None
    ]
    networks_m = [
        float(item["physical_network_length_m"])
        for item in measurements
        if item.get("physical_network_length_m") is not None
    ]
    needs_review = sum(
        1
        for item in measurements
        if (item.get("validation") or {}).get("status") == "needs_review"
    )
    return {
        "count": len(measurements),
        "total_area_px": total_area_px,
        "total_length_px": total_length_px,
        "total_area_m2": sum(areas_m2) if len(areas_m2) == len(measurements) else None,
        "total_length_m": sum(lengths_m) if len(lengths_m) == len(measurements) else None,
        "total_main_path_m": sum(main_paths_m) if main_paths_m else None,
        "total_network_length_m": sum(networks_m) if networks_m else None,
        "needs_review": needs_review,
    }
