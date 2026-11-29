"""CSV / JSON / Markdown reporting."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .utils import ensure_dir, jsonable, safe_div, write_json

DETECTION_FIELDS = [
    "image_filename",
    "image_stem",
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
    "sam_selected_score",
    "sam_selected_candidate_index",
    "sam_candidate_count",
    "sam_failure_reason",
]

MEASUREMENT_FIELDS = [
    "image_filename",
    "image_stem",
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
    "sam_selected_score",
    "sam_selected_candidate_index",
    "sam_candidate_count",
    "sam_failure_reason",
    "mask_area_px",
    "mask_bbox_width_px",
    "mask_bbox_height_px",
    "contour_perimeter_px",
    "coverage_ratio_in_yolo_box",
    "mask_in_box_ratio",
    "connected_components",
    "skeleton_length_px",
    "mean_width_px",
    "median_width_px",
    "max_width_px",
    "min_width_px",
    "p95_width_px",
    "trimmed_mean_width_px",
    "equivalent_diameter_px",
    "calibration_status",
    "calibration_source",
    "calibration_notes",
    "physical_length_m",
    "physical_length_mm",
    "physical_mean_width_mm",
    "physical_median_width_mm",
    "physical_max_width_mm",
    "physical_area_m2",
    "physical_bbox_width_m",
    "physical_bbox_height_m",
    "measurement_notes",
    "sam_mask_path",
    "sam_overlay_path",
]

IMAGE_FIELDS = [
    "image_filename",
    "image_stem",
    "image_width_px",
    "image_height_px",
    "detection_count",
    "has_detections",
    "no_detection",
    "classes_detected",
    "detections_by_class",
    "segmentation_attempted",
    "segmentation_successes",
    "segmentation_failures",
    "status",
    "error",
    "inference_time_s",
    "sam_time_s",
    "calibration_status",
    "calibration_source",
    "yolo_visualization",
    "sam_visualization",
    "masks_dir",
    "diagnostics_path",
]


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(jsonable(value), ensure_ascii=False)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | None = None) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fieldnames})
    return path


def _complete(row: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    return {key: row.get(key) for key in fields}


def compute_summary(
    image_records: list[dict[str, Any]],
    detection_rows: list[dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    total_images = len(image_records)
    images_with = sum(1 for record in image_records if record.get("detection_count", 0) > 0)
    class_counts: Counter[str] = Counter()
    for row in detection_rows:
        class_counts[str(row.get("class_name"))] += 1
    seg_attempted = sum(1 for row in detection_rows if row.get("sam_status") not in {None, "not_run"})
    seg_success = sum(1 for row in detection_rows if row.get("sam_status") == "success")
    seg_failed = sum(1 for row in detection_rows if row.get("sam_status") == "failed")
    inference_times = [
        float(record["inference_time_s"])
        for record in image_records
        if record.get("inference_time_s") is not None
    ]
    sam_times = [
        float(record["sam_time_s"])
        for record in image_records
        if record.get("sam_time_s") is not None
    ]
    calibration_counts = Counter(
        str(record.get("calibration_status")) for record in image_records
    )
    return {
        "mode": mode,
        "total_images": total_images,
        "images_with_detections": images_with,
        "images_without_detections": total_images - images_with,
        "total_detections": len(detection_rows),
        "detections_by_class": dict(class_counts),
        "detections_per_image": float(safe_div(len(detection_rows), total_images)),
        "segmentation_attempted": seg_attempted,
        "segmentation_successes": seg_success,
        "segmentation_failures": seg_failed,
        "images_with_errors": sum(1 for record in image_records if record.get("status") == "error"),
        "total_inference_time_s": float(sum(inference_times)) if inference_times else None,
        "average_inference_time_s": float(safe_div(sum(inference_times), len(inference_times))) if inference_times else None,
        "total_sam_time_s": float(sum(sam_times)) if sam_times else None,
        "average_sam_time_s": float(safe_div(sum(sam_times), len(sam_times))) if sam_times else None,
        "calibration_status_counts": dict(calibration_counts),
    }


def _summary_markdown(summary: dict[str, Any], metadata: dict[str, Any]) -> str:
    lines = [
        "# Crack Analysis Summary",
        "",
        f"- Mode: `{summary.get('mode')}`",
        f"- Model: `{metadata.get('model_name')}`",
        f"- Checkpoint: `{metadata.get('checkpoint')}`",
        f"- Device: `{metadata.get('device')}`",
        f"- Confidence threshold: `{metadata.get('confidence_threshold')}`",
        f"- IoU threshold: `{metadata.get('iou_threshold')}`",
        f"- Input size: `{metadata.get('imgsz')}`",
        "",
        "## Images",
        "",
        f"- Total images: {summary['total_images']}",
        f"- Images with detections: {summary['images_with_detections']}",
        f"- Images without detections: {summary['images_without_detections']}",
        f"- Images with errors: {summary['images_with_errors']}",
        "",
        "## Detections",
        "",
        f"- Total detections: {summary['total_detections']}",
        f"- Detections per image: {summary['detections_per_image']:.3f}",
    ]
    for name, count in sorted(summary.get("detections_by_class", {}).items()):
        lines.append(f"- {name}: {count}")
    lines.extend(
        [
            "",
            "## Segmentation",
            "",
            f"- Attempted: {summary['segmentation_attempted']}",
            f"- Success: {summary['segmentation_successes']}",
            f"- Failed: {summary['segmentation_failures']}",
            "",
            "## Timing",
            "",
            f"- Average YOLO inference: {summary.get('average_inference_time_s')} s/image",
            f"- Average MobileSAM embedding+prompt time: {summary.get('average_sam_time_s')} s/image",
            "",
            "## Calibration",
            "",
        ]
    )
    for status, count in sorted(summary.get("calibration_status_counts", {}).items()):
        lines.append(f"- {status}: {count}")
    lines.extend(
        [
            "",
            "> Physical measurements are null unless calibration was explicitly configured. "
            "Scale is never inferred from an assumed default.",
            "",
        ]
    )
    return "\n".join(lines)


def write_measurement_reports(
    output_dir: str | Path,
    image_records: list[dict[str, Any]],
    detection_rows: list[dict[str, Any]],
    measurement_rows: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, str]:
    output_dir = ensure_dir(output_dir)
    measurements_dir = ensure_dir(output_dir / "measurements")
    summary = compute_summary(image_records, measurement_rows, "full")

    measurement_rows = [_complete(row, MEASUREMENT_FIELDS) for row in measurement_rows]
    image_rows = [_complete(row, IMAGE_FIELDS) for row in image_records]
    write_csv(measurements_dir / "measurements.csv", measurement_rows, MEASUREMENT_FIELDS)
    write_json(
        measurements_dir / "measurements.json",
        {
            "metadata": metadata,
            "summary": summary,
            "images": image_records,
            "measurement_rows": measurement_rows,
        },
    )
    write_csv(measurements_dir / "image_report.csv", image_rows, IMAGE_FIELDS)
    write_json(
        measurements_dir / "image_report.json",
        {"metadata": metadata, "summary": summary, "images": image_records},
    )
    write_json(measurements_dir / "summary.json", {"metadata": metadata, "summary": summary})
    (measurements_dir / "summary.md").write_text(
        _summary_markdown(summary, metadata), encoding="utf-8"
    )
    return {
        "measurements_csv": str(measurements_dir / "measurements.csv"),
        "measurements_json": str(measurements_dir / "measurements.json"),
        "image_report_csv": str(measurements_dir / "image_report.csv"),
        "summary_json": str(measurements_dir / "summary.json"),
        "summary_md": str(measurements_dir / "summary.md"),
    }


def write_detection_reports(
    output_dir: str | Path,
    image_records: list[dict[str, Any]],
    detection_rows: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, str]:
    output_dir = ensure_dir(output_dir)
    measurements_dir = ensure_dir(output_dir / "measurements")
    summary = compute_summary(image_records, detection_rows, "detect")
    detection_rows = [_complete(row, DETECTION_FIELDS) for row in detection_rows]
    image_rows = [_complete(row, IMAGE_FIELDS) for row in image_records]
    write_csv(measurements_dir / "detections.csv", detection_rows, DETECTION_FIELDS)
    write_json(
        measurements_dir / "detections.json",
        {
            "metadata": metadata,
            "summary": summary,
            "images": image_records,
            "detection_rows": detection_rows,
        },
    )
    write_csv(measurements_dir / "image_report.csv", image_rows, IMAGE_FIELDS)
    write_json(
        measurements_dir / "image_report.json",
        {"metadata": metadata, "summary": summary, "images": image_records},
    )
    write_json(measurements_dir / "summary.json", {"metadata": metadata, "summary": summary})
    (measurements_dir / "summary.md").write_text(
        _summary_markdown(summary, metadata), encoding="utf-8"
    )
    return {
        "detections_csv": str(measurements_dir / "detections.csv"),
        "detections_json": str(measurements_dir / "detections.json"),
        "image_report_csv": str(measurements_dir / "image_report.csv"),
        "summary_json": str(measurements_dir / "summary.json"),
        "summary_md": str(measurements_dir / "summary.md"),
    }
