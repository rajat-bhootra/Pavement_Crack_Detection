"""CSV/JSON report generation for one analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

FIELDS = [
    "detection_id",
    "class_id",
    "class_name",
    "yolo_confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "yolo_bbox_width_px",
    "yolo_bbox_height_px",
    "sam_status",
    "sam_predicted_score",
    "sam_selection_score",
    "sam_candidate_count",
    "sam_failure_reason",
    "sam_warnings",
    "original_mask_area_px",
    "processed_mask_area_px",
    "mask_area_px",
    "bbox_width_px",
    "bbox_height_px",
    "contour_perimeter_px",
    "connected_components",
    "coverage_ratio_in_yolo_box",
    "skeleton_length_px",
    "network_length_px",
    "pruned_network_length_px",
    "main_path_length_px",
    "main_path_pixels",
    "endpoint_count",
    "junction_pixels",
    "branch_count",
    "mean_width_px",
    "median_width_px",
    "max_width_px",
    "min_width_px",
    "p95_width_px",
    "equivalent_diameter_px",
    "calibration_status",
    "physical_length_m",
    "physical_main_path_m",
    "physical_network_length_m",
    "physical_pruned_network_length_m",
    "physical_mean_width_mm",
    "physical_max_width_mm",
    "physical_p95_width_mm",
    "physical_trimmed_mean_width_mm",
    "physical_area_m2",
    "physical_bbox_width_m",
    "physical_bbox_height_m",
    "measurement_notes",
    "validation_status",
    "validation_warnings",
    "mask_url",
    "processed_mask_url",
    "skeleton_url",
    "pruned_skeleton_url",
    "main_path_url",
    "diagnostic_overlay_url",
    "overlay_url",
    "combined_url",
]


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return value


def build_rows(segmentation_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in segmentation_items:
        measurement = item.get("measurement") or {}
        validation = measurement.get("validation") or {}
        row = {
            "detection_id": item.get("detection_id"),
            "class_id": item.get("class_id"),
            "class_name": item.get("class_name"),
            "yolo_confidence": item.get("confidence"),
            "x1": item.get("box_xyxy", [None, None, None, None])[0],
            "y1": item.get("box_xyxy", [None, None, None, None])[1],
            "x2": item.get("box_xyxy", [None, None, None, None])[2],
            "y2": item.get("box_xyxy", [None, None, None, None])[3],
            "yolo_bbox_width_px": item.get("yolo_bbox_width_px"),
            "yolo_bbox_height_px": item.get("yolo_bbox_height_px"),
            "sam_status": item.get("status"),
            "sam_predicted_score": item.get("predicted_score"),
            "sam_selection_score": item.get("selection_score"),
            "sam_candidate_count": item.get("candidate_count"),
            "sam_failure_reason": item.get("reason"),
            "sam_warnings": item.get("warnings", []),
            "original_mask_area_px": item.get("original_mask_area_px"),
            "processed_mask_area_px": item.get("processed_mask_area_px"),
            "mask_area_px": measurement.get("mask_area_px"),
            "bbox_width_px": measurement.get("bbox_width_px"),
            "bbox_height_px": measurement.get("bbox_height_px"),
            "contour_perimeter_px": measurement.get("contour_perimeter_px"),
            "connected_components": measurement.get("connected_components"),
            "coverage_ratio_in_yolo_box": measurement.get("coverage_ratio_in_yolo_box"),
            "skeleton_length_px": measurement.get("skeleton_length_px"),
            "network_length_px": measurement.get("network_length_px"),
            "pruned_network_length_px": measurement.get("pruned_network_length_px"),
            "main_path_length_px": measurement.get("main_path_length_px"),
            "main_path_pixels": measurement.get("main_path_pixels"),
            "endpoint_count": measurement.get("endpoint_count"),
            "junction_pixels": measurement.get("junction_pixels"),
            "branch_count": measurement.get("branch_count"),
            "mean_width_px": measurement.get("mean_width_px"),
            "median_width_px": measurement.get("median_width_px"),
            "max_width_px": measurement.get("max_width_px"),
            "min_width_px": measurement.get("min_width_px"),
            "p95_width_px": measurement.get("p95_width_px"),
            "equivalent_diameter_px": measurement.get("equivalent_diameter_px"),
            "calibration_status": measurement.get("calibration_status"),
            "physical_length_m": measurement.get("physical_length_m"),
            "physical_main_path_m": measurement.get("physical_main_path_m"),
            "physical_network_length_m": measurement.get("physical_network_length_m"),
            "physical_pruned_network_length_m": measurement.get(
                "physical_pruned_network_length_m"
            ),
            "physical_mean_width_mm": measurement.get("physical_mean_width_mm"),
            "physical_max_width_mm": measurement.get("physical_max_width_mm"),
            "physical_p95_width_mm": measurement.get("physical_p95_width_mm"),
            "physical_trimmed_mean_width_mm": measurement.get(
                "physical_trimmed_mean_width_mm"
            ),
            "physical_area_m2": measurement.get("physical_area_m2"),
            "physical_bbox_width_m": measurement.get("physical_bbox_width_m"),
            "physical_bbox_height_m": measurement.get("physical_bbox_height_m"),
            "measurement_notes": measurement.get("measurement_notes"),
            "validation_status": validation.get("status"),
            "validation_warnings": validation.get("warnings", []),
            "mask_url": item.get("mask_url"),
            "processed_mask_url": item.get("processed_mask_url"),
            "skeleton_url": item.get("skeleton_url"),
            "pruned_skeleton_url": item.get("pruned_skeleton_url"),
            "main_path_url": item.get("main_path_url"),
            "diagnostic_overlay_url": item.get("diagnostic_overlay_url"),
            "overlay_url": item.get("overlay_url"),
            "combined_url": item.get("combined_url"),
        }
        rows.append(row)
    return rows


def write_reports(
    output_dir: str | Path,
    metadata: dict[str, Any],
    items: list[dict[str, Any]],
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(items)
    csv_path = output_dir / "measurements.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in FIELDS})
    json_path = output_dir / "results.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {"metadata": metadata, "rows": rows},
            handle,
            indent=2,
            ensure_ascii=False,
        )
    return {
        "csv_url": f"{output_dir.name}/measurements.csv",
        "json_url": f"{output_dir.name}/results.json",
    }
