"""Manual and automatic homography for pavement bird's-eye-view generation.

The manual path is the reliable primary mode. The automatic path detects the
current lane from white paint and always reports a confidence and status so an
unreliable transformation is never silently accepted.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from ..config import (
    AUTOMATIC_CONFIDENCE_THRESHOLD,
    DEFAULT_OUTPUT_HEIGHT,
    DEFAULT_OUTPUT_WIDTH,
    MAX_OUTPUT_DIMENSION,
    MIN_QUADRILATERAL_AREA_RATIO,
)

# Expected order: top-left, top-right, bottom-right, bottom-left.
CORNER_LABELS = ["P1", "P2", "P3", "P4"]


def _polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _cross_products(points: np.ndarray) -> np.ndarray:
    result = []
    count = len(points)
    for index in range(count):
        a = points[index]
        b = points[(index + 1) % count]
        c = points[(index + 2) % count]
        ab = b - a
        bc = c - b
        result.append(float(ab[0] * bc[1] - ab[1] * bc[0]))
    return np.asarray(result, dtype=float)


def validate_manual_points(
    points: list[list[float]] | list[tuple[float, float]] | np.ndarray,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Validate four ordered corners (TL, TR, BR, BL) in original pixels."""
    array = np.asarray(points, dtype=np.float64)
    errors: list[str] = []

    if array.shape != (4, 2):
        return {
            "valid": False,
            "errors": ["Exactly four (x, y) points are required"],
            "corners": None,
            "area_px": 0.0,
            "area_ratio": 0.0,
        }
    if not np.all(np.isfinite(array)):
        return {
            "valid": False,
            "errors": ["All coordinates must be finite numbers"],
            "corners": None,
            "area_px": 0.0,
            "area_ratio": 0.0,
        }

    for index, (x, y) in enumerate(array):
        if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
            errors.append(
                f"{CORNER_LABELS[index]} ({x:.1f}, {y:.1f}) lies outside the "
                f"{width}x{height} image"
            )

    tl, tr, br, bl = array
    if not (tl[0] < tr[0] and bl[0] < br[0]):
        errors.append("Point order is invalid: left corners must precede right corners")
    if not (tl[1] < bl[1] and tr[1] < br[1]):
        errors.append("Point order is invalid: top corners must precede bottom corners")

    edge_pairs = [(tl, tr), (tr, br), (br, bl), (bl, tl)]
    for index, (a, b) in enumerate(edge_pairs):
        length = float(np.hypot(*(b - a)))
        if length < 10:
            errors.append(f"Edge {index + 1} is too short ({length:.1f}px)")

    crosses = _cross_products(array)
    if np.any(np.abs(crosses) < 1e-6):
        errors.append("Quadrilateral has a degenerate (collinear) edge")
    elif not (np.all(crosses > 0) or np.all(crosses < 0)):
        errors.append("Quadrilateral is not convex")

    area = _polygon_area(array)
    image_area = float(width * height)
    area_ratio = area / image_area if image_area else 0.0
    if area_ratio < MIN_QUADRILATERAL_AREA_RATIO:
        errors.append(
            f"Selected region is too small ({area_ratio:.2%} of the image; "
            f"minimum {MIN_QUADRILATERAL_AREA_RATIO:.0%})"
        )

    return {
        "valid": not errors,
        "errors": errors,
        "corners": array.tolist() if not errors else None,
        "area_px": area,
        "area_ratio": area_ratio,
    }


def _destination_size(
    corners: np.ndarray,
    physical_width_m: float | None,
    physical_length_m: float | None,
    output_width: int | None,
    output_height: int | None,
) -> tuple[int, int, list[str]]:
    notes: list[str] = []
    width = int(output_width or 0) or None
    height = int(output_height or 0) or None

    if physical_width_m and physical_length_m:
        target_width = width or DEFAULT_OUTPUT_WIDTH
        aspect = float(physical_length_m) / float(physical_width_m)
        target_height = int(round(target_width * aspect))
        if target_height <= 0:
            target_height = DEFAULT_OUTPUT_HEIGHT
        width, height = target_width, target_height
        notes.append(
            "Destination aspect ratio derived from physical width and length"
        )
    elif width and height:
        notes.append("Destination size supplied by the user")
    elif width or height:
        width = width or DEFAULT_OUTPUT_WIDTH
        height = height or DEFAULT_OUTPUT_HEIGHT
        notes.append("Only one output dimension supplied; default used for the other")
    else:
        width, height = DEFAULT_OUTPUT_WIDTH, DEFAULT_OUTPUT_HEIGHT
        notes.append("Default output resolution used (no physical dimensions supplied)")

    scale = 1.0
    longest = max(width, height)
    if longest > MAX_OUTPUT_DIMENSION:
        scale = MAX_OUTPUT_DIMENSION / float(longest)
        notes.append(
            f"Output capped to {MAX_OUTPUT_DIMENSION}px on the longest side"
        )
    width = max(64, int(round(width * scale)))
    height = max(64, int(round(height * scale)))
    return width, height, notes


def compute_bev(
    image_bgr: np.ndarray,
    corners: np.ndarray | list[list[float]],
    physical_width_m: float | None = None,
    physical_length_m: float | None = None,
    output_width: int | None = None,
    output_height: int | None = None,
) -> dict[str, Any]:
    """Warp the selected quadrilateral to a rectangular BEV image."""
    height_px, width_px = image_bgr.shape[:2]
    validation = validate_manual_points(corners, width_px, height_px)
    if not validation["valid"]:
        raise ValueError("; ".join(validation["errors"]))

    source = np.asarray(validation["corners"], dtype=np.float32)
    dest_width, dest_height, notes = _destination_size(
        source, physical_width_m, physical_length_m, output_width, output_height
    )
    destination = np.asarray(
        [
            [0, 0],
            [dest_width - 1, 0],
            [dest_width - 1, dest_height - 1],
            [0, dest_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(source, destination)
    if matrix is None or not np.all(np.isfinite(matrix)):
        raise ValueError("Homography could not be computed from the selected points")

    bev = cv2.warpPerspective(
        image_bgr,
        matrix,
        (dest_width, dest_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    scale_x = float(physical_width_m) / dest_width if physical_width_m else None
    scale_y = float(physical_length_m) / dest_height if physical_length_m else None
    if physical_width_m and physical_length_m:
        calibration_status = "calibrated"
    elif physical_width_m or physical_length_m:
        calibration_status = "partial"
        notes.append(
            "Only one physical dimension supplied; metric area and length are "
            "not reported"
        )
    else:
        calibration_status = "not_calibrated"
        notes.append("No physical dimensions supplied; measurements are in pixels")

    return {
        "bev": bev,
        "matrix": matrix.tolist(),
        "source_corners": source.tolist(),
        "destination_size": [dest_width, dest_height],
        "area_px": validation["area_px"],
        "area_ratio": validation["area_ratio"],
        "scale_x_m_per_px": scale_x,
        "scale_y_m_per_px": scale_y,
        "calibration_status": calibration_status,
        "physical_width_m": physical_width_m,
        "physical_length_m": physical_length_m,
        "notes": notes,
    }


def _draw_banner(image: np.ndarray, lines: list[str]) -> None:
    scale = max(0.5, min(1.0, max(image.shape[:2]) / 1600.0))
    thickness = max(1, int(round(scale * 2)))
    line_height = int(round(28 * scale))
    box_height = line_height * len(lines) + 16
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (image.shape[1], box_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, image, 0.35, 0, image)
    for index, text in enumerate(lines):
        y = 14 + line_height * (index + 1) - 6
        cv2.putText(
            image,
            text,
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def draw_corners_preview(
    image_bgr: np.ndarray,
    corners: np.ndarray | list[list[float]] | None,
    banner_lines: list[str] | None = None,
    guide_segments: dict[str, list[dict[str, Any]]] | None = None,
) -> np.ndarray:
    """Draw the selected quadrilateral and optional guide-line segments."""
    canvas = image_bgr.copy()
    if guide_segments:
        for segment in guide_segments.get("left", []):
            cv2.line(
                canvas,
                (int(segment["x1"]), int(segment["y1"])),
                (int(segment["x2"]), int(segment["y2"])),
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        for segment in guide_segments.get("right", []):
            cv2.line(
                canvas,
                (int(segment["x1"]), int(segment["y1"])),
                (int(segment["x2"]), int(segment["y2"])),
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )

    if corners is not None:
        points = np.asarray(corners, dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [points], (0, 165, 255))
        cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)
        cv2.polylines(canvas, [points], True, (0, 140, 255), 3, cv2.LINE_AA)
        for index, point in enumerate(points):
            cv2.circle(canvas, tuple(point), 8, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, tuple(point), 9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                CORNER_LABELS[index],
                (int(point[0]) + 12, int(point[1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    if banner_lines:
        _draw_banner(canvas, banner_lines)
    return canvas


def _lane_quality(info: dict[str, Any], span: int) -> float:
    runs = info.get("runs") or []
    if not runs:
        return 0.0
    painted = sum(max(0, int(end) - int(start) + 1) for start, end in runs)
    coverage = min(1.0, painted / max(1, span))
    dash_support = min(1.0, len(runs) / 2.0)
    return float(0.55 * dash_support + 0.45 * coverage)


def _automatic_confidence(result: dict[str, Any], height: int) -> float:
    span = max(1, int(result["y_bot"]) - int(result["y_top"]))
    qualities = [
        _lane_quality(result["info"][side], span)
        for side in ("left", "right")
        if result["info"].get(side, {}).get("runs")
    ]
    if not qualities:
        return 0.0
    mean_quality = float(np.mean(qualities))
    if result.get("mirrored_side"):
        confidence = 0.48 + 0.24 * mean_quality
    else:
        confidence = 0.70 + 0.25 * mean_quality
    short_span_ratio = span / float(max(1, height))
    if short_span_ratio < 0.08:
        confidence -= 0.12
    if short_span_ratio < 0.04:
        confidence -= 0.10
    return float(max(0.0, min(1.0, confidence)))


def _serialise_lane_result(
    result: dict[str, Any],
    options: dict[str, Any],
    confidence: float,
) -> dict[str, Any]:
    def side(name: str) -> dict[str, Any]:
        info = result["info"].get(name) or {}
        return {
            "type": info.get("type"),
            "run_count": len(info.get("runs") or []),
            "runs": info.get("runs") or [],
        }

    return {
        "status": "success",
        "confidence": confidence,
        "failure_reason": None,
        "left_line": side("left"),
        "right_line": side("right"),
        "mirrored_side": result.get("mirrored_side"),
        "y_top": int(result["y_top"]),
        "y_bot": int(result["y_bot"]),
        "dash_index": options["dash_index"],
        "inset": options["inset"],
        "roi_top": options["roi_top"],
        "contrast": options["contrast"],
        "s_max": options["s_max"],
        "v_min": options["v_min"],
        "max_asym": options["max_asym"],
    }


def automatic_homography(
    image_bgr: np.ndarray, options: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Detect the current lane and propose four corners using lane markings."""
    from src.automatic_homography_tool.lane_homography import lane_homography

    height, width = image_bgr.shape[:2]
    settings = options or {}
    selected = {
        "dash_index": int(settings.get("dash_index", 2)),
        "inset": float(settings.get("inset", 0.0)),
        "roi_top": float(settings.get("roi_top", 0.25)),
        "contrast": int(settings.get("contrast", 35)),
        "s_max": int(settings.get("s_max", 60)),
        "v_min": int(settings.get("v_min", 90)),
        "max_asym": float(settings.get("max_asym", 1.8)),
        "out_w": int(settings.get("output_width") or DEFAULT_OUTPUT_WIDTH),
        "out_h": int(settings.get("output_height") or DEFAULT_OUTPUT_HEIGHT),
    }

    try:
        result = lane_homography(
            image_bgr,
            dash_index=selected["dash_index"],
            inset=selected["inset"],
            out_w=selected["out_w"],
            out_h=selected["out_h"],
            roi_top_frac=selected["roi_top"],
            contrast=selected["contrast"],
            s_max=selected["s_max"],
            v_min=selected["v_min"],
            debug=True,
            max_asym=selected["max_asym"],
        )
    except Exception as error:
        reason = str(error) or "Automatic lane detection failed"
        return {
            "status": "failure",
            "corners": None,
            "confidence": 0.0,
            "reason": reason,
            "guide": {"status": "failure", "failure_reason": reason},
            "preview": draw_corners_preview(
                image_bgr,
                None,
                ["Automatic homography failed", "Switch to manual corner selection"],
            ),
            "mask": None,
            "debug": None,
        }

    corners = np.asarray(result["src"], dtype=np.float64)
    validation = validate_manual_points(corners, width, height)
    if not validation["valid"]:
        reason = "; ".join(validation["errors"])
        return {
            "status": "failure",
            "corners": None,
            "confidence": 0.0,
            "reason": reason,
            "guide": {"status": "failure", "failure_reason": reason},
            "preview": draw_corners_preview(
                image_bgr,
                None,
                ["Automatic homography failed", "Detected lane region is invalid"],
            ),
            "mask": result.get("mask"),
            "debug": result.get("debug"),
        }

    confidence = _automatic_confidence(result, height)
    status = (
        "success"
        if confidence >= AUTOMATIC_CONFIDENCE_THRESHOLD
        else "low_confidence"
    )
    reasons: list[str] = []
    if status == "low_confidence":
        reasons.append(
            f"Automatic detection confidence {confidence:.2f} is below "
            f"{AUTOMATIC_CONFIDENCE_THRESHOLD:.2f}; review the corners"
        )
    if result.get("mirrored_side"):
        reasons.append(
            f"{result['mirrored_side'].capitalize()} boundary was mirrored about "
            "the image centre"
        )
    reason = " ".join(reasons) if reasons else None

    banner = [
        f"Automatic homography: {status} (confidence {confidence:.2f})",
        f"Left {result['info']['left']['type']} | "
        f"right {result['info']['right']['type']} | "
        f"y {result['y_top']}–{result['y_bot']}",
    ]
    if reason:
        banner.append(reason)

    return {
        "status": status,
        "corners": corners.tolist(),
        "area_px": validation["area_px"],
        "area_ratio": validation["area_ratio"],
        "confidence": confidence,
        "reason": reason,
        "guide": _serialise_lane_result(result, selected, confidence),
        "preview": draw_corners_preview(result["debug"], corners, banner),
        "mask": result.get("mask"),
        "debug": result.get("debug"),
    }
