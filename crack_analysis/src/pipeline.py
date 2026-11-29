"""End-to-end YOLO (and optional MobileSAM) processing loop."""

from __future__ import annotations

import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

from . import reporting, visualization
from .calibration import Calibration, CalibrationResult
from .crack_measurement import CRACK_CLASSES, ALLIGATOR_CLASSES, measure_mask
from .mask_selector import select_mask
from .utils import ensure_dir, jsonable, write_json


def _base_detection_row(
    stem: str, det: dict[str, Any], image_filename: str | None = None
) -> dict[str, Any]:
    return {
        "image_filename": image_filename or f"{stem}.jpg",
        "image_stem": stem,
        "detection_id": det["detection_id"],
        "class_id": det["class_id"],
        "class_name": det["class_name"],
        "yolo_confidence": det["confidence"],
        "x1": det["x1"],
        "y1": det["y1"],
        "x2": det["x2"],
        "y2": det["y2"],
        "yolo_bbox_width_px": det["yolo_bbox_width_px"],
        "yolo_bbox_height_px": det["yolo_bbox_height_px"],
    }


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _failed_sam_fields(
    predicted_score: float | None,
    selection_score: float | None,
    candidate_index: int | None,
    candidate_count: int,
    reason: str,
) -> dict[str, Any]:
    return {
        "sam_status": "failed",
        "sam_predicted_score": predicted_score,
        "sam_selected_score": selection_score,
        "sam_selected_candidate_index": candidate_index,
        "sam_candidate_count": candidate_count,
        "sam_failure_reason": reason,
    }


def _success_sam_fields(
    predicted_score: float | None,
    selection_score: float | None,
    candidate_index: int | None,
    candidate_count: int,
) -> dict[str, Any]:
    return {
        "sam_status": "success",
        "sam_predicted_score": predicted_score,
        "sam_selected_score": selection_score,
        "sam_selected_candidate_index": candidate_index,
        "sam_candidate_count": candidate_count,
        "sam_failure_reason": None,
    }


def _selection_audit_skeleton(mask: np.ndarray, class_name: str) -> np.ndarray | None:
    if class_name in CRACK_CLASSES or class_name in ALLIGATOR_CLASSES:
        return skeletonize(mask.astype(bool))
    return None


def run_pipeline(
    images: list[Path],
    detector: Any,
    output_dir: str | Path,
    mode: str,
    settings: dict[str, Any],
    calibration: Calibration,
    segmenter: Any | None = None,
    model_name: str | None = None,
    checkpoint: str | Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Process every image, saving YOLO/SAM outputs and reports.

    ``detector`` and ``segmenter`` are duck-typed so the loop can be unit-tested
    with lightweight fakes.
    """
    if mode not in {"detect", "full"}:
        raise ValueError("run_pipeline mode must be 'detect' or 'full'")
    if mode == "full" and segmenter is None:
        raise ValueError("Full mode requires a MobileSAM segmenter")

    output_dir = ensure_dir(output_dir)
    yolo_dir = ensure_dir(output_dir / "yolo")
    sam_dir = ensure_dir(output_dir / "sam")
    masks_root = ensure_dir(output_dir / "masks")
    diagnostics_dir = ensure_dir(output_dir / "diagnostics")
    audits_dir = ensure_dir(diagnostics_dir / "measurement_audits")

    detection_setting = settings.get("detection", {})
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "model_name": model_name,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "device": device or getattr(detector, "device", None),
        "confidence_threshold": float(
            getattr(detector, "confidence", detection_setting.get("confidence", 0.25))
        ),
        "iou_threshold": float(
            getattr(detector, "iou", detection_setting.get("iou", 0.70))
        ),
        "imgsz": int(getattr(detector, "imgsz", detection_setting.get("imgsz", 960))),
        "max_det": int(getattr(detector, "max_det", detection_setting.get("max_det", 300))),
        "class_names": getattr(detector, "names", {}),
        "num_classes": getattr(detector, "nc", None),
        "input_images": [str(path) for path in images],
        "calibration": calibration.config,
        "calibration_file": str(calibration.config_path) if calibration.config_path else None,
        "sam": {
            "checkpoint": str(getattr(segmenter, "checkpoint", "")) if segmenter else None,
            "device": getattr(segmenter, "device", None) if segmenter else None,
            "multimask_output": getattr(segmenter, "multimask_output", None) if segmenter else None,
            "mask_selection": settings.get("sam", {}).get("mask_selection"),
        },
        "measurement": settings.get("measurement", {}),
    }

    detection_rows_all: list[dict[str, Any]] = []
    measurement_rows_all: list[dict[str, Any]] = []
    image_records: list[dict[str, Any]] = []

    for image_path in images:
        stem = image_path.stem
        image_record: dict[str, Any] = {
            "image_filename": image_path.name,
            "image_stem": stem,
            "image_width_px": None,
            "image_height_px": None,
            "detection_count": 0,
            "has_detections": False,
            "no_detection": True,
            "classes_detected": [],
            "detections_by_class": {},
            "segmentation_attempted": False,
            "segmentation_successes": 0,
            "segmentation_failures": 0,
            "status": "ok",
            "error": None,
            "inference_time_s": None,
            "sam_time_s": None,
            "calibration_status": None,
            "calibration_source": None,
            "yolo_visualization": None,
            "sam_visualization": None,
            "masks_dir": None,
            "diagnostics_path": None,
        }
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                raise RuntimeError(f"Could not read image: {image_path}")
            height, width = image.shape[:2]
            image_record["image_width_px"] = width
            image_record["image_height_px"] = height
            calibration_result: CalibrationResult = calibration.for_image(
                image_path.name, width, height
            )
            image_record["calibration_status"] = calibration_result.status
            image_record["calibration_source"] = calibration_result.source

            detections, inference_time = detector.detect(image)
            image_record["inference_time_s"] = float(inference_time)
            image_record["detection_count"] = len(detections)
            image_record["has_detections"] = bool(detections)
            image_record["no_detection"] = not detections
            class_counts = Counter(det["class_name"] for det in detections)
            image_record["detections_by_class"] = dict(class_counts)
            image_record["classes_detected"] = sorted(class_counts)

            yolo_visualization = visualization.draw_yolo_detections(
                image,
                detections,
                banner=(
                    f"{model_name or 'YOLO'} | conf={metadata['confidence_threshold']:.2f} "
                    f"| iou={metadata['iou_threshold']:.2f} | imgsz={metadata['imgsz']}"
                ),
            )
            yolo_path = visualization.save_image(yolo_dir / f"{stem}_yolo.jpg", yolo_visualization)
            image_record["yolo_visualization"] = _relative(yolo_path, output_dir)

            masks_dir = ensure_dir(masks_root / stem)
            image_record["masks_dir"] = _relative(masks_dir, output_dir)

            sam_results: list[dict[str, Any] | None] = [None] * len(detections)
            sam_time = None
            combined_items: list[dict[str, Any]] = []
            image_detection_rows: list[dict[str, Any]] = []
            image_measurement_rows: list[dict[str, Any]] = []
            diag_detections: list[dict[str, Any]] = []

            if mode == "full" and detections:
                boxes = [det["box_xyxy"] for det in detections]
                sam_results, sam_time = segmenter.segment_image(image, boxes)
                image_record["sam_time_s"] = float(sam_time)
                image_record["segmentation_attempted"] = True

            for index, det in enumerate(detections):
                base = _base_detection_row(stem, det, image_path.name)
                sam_diag: dict[str, Any] = {}
                row: dict[str, Any]
                if mode == "detect":
                    row = {
                        **base,
                        "sam_status": "not_run",
                        "sam_predicted_score": None,
                        "sam_selected_score": None,
                        "sam_selected_candidate_index": None,
                        "sam_candidate_count": None,
                        "sam_failure_reason": None,
                    }
                    image_detection_rows.append(row)
                else:
                    sam_result = sam_results[index] if index < len(sam_results) else None
                    if sam_result is None:
                        fields = _failed_sam_fields(None, None, None, 0, "no SAM result")
                        row = {**base, **fields}
                        image_detection_rows.append(row)
                        image_measurement_rows.append(
                            {
                                **row,
                                **calibration.convert({}, calibration_result),
                            }
                        )
                        image_record["segmentation_failures"] += 1
                        combined_items.append({**det, "mask": None, "selection_score": None})
                        sam_diag = {"status": "failed", "reason": "no SAM result", "candidates": []}
                    elif sam_result.get("error"):
                        fields = _failed_sam_fields(
                            None, None, None, 0, str(sam_result["error"])
                        )
                        row = {**base, **fields}
                        image_detection_rows.append(row)
                        image_measurement_rows.append(
                            {**row, **calibration.convert({}, calibration_result)}
                        )
                        image_record["segmentation_failures"] += 1
                        combined_items.append({**det, "mask": None, "selection_score": None})
                        sam_diag = {
                            "status": "failed",
                            "reason": sam_result["error"],
                            "candidates": [],
                            "predicted_scores": [],
                        }
                    else:
                        selection = select_mask(
                            sam_result["masks"],
                            sam_result["scores"],
                            det["box_xyxy"],
                            det["class_name"],
                            (height, width),
                            settings.get("sam", {}),
                        )
                        candidate_count = len(selection.get("candidates", []))
                        max_predicted = (
                            float(np.max(sam_result["scores"]))
                            if len(sam_result.get("scores", [])) > 0
                            else None
                        )
                        if selection["status"] == "success":
                            mask = selection["mask"]
                            mask_path = masks_dir / (
                                f"{stem}_det{det['detection_id']:03d}_{det['class_name']}_mask.png"
                            )
                            overlay_path = masks_dir / (
                                f"{stem}_det{det['detection_id']:03d}_{det['class_name']}_overlay.jpg"
                            )
                            from .sam_segmenter import mask_to_binary

                            cv2.imwrite(str(mask_path), mask_to_binary(mask))
                            overlay = visualization.draw_single_mask_overlay(
                                image,
                                mask,
                                det["box_xyxy"],
                                det["class_id"],
                                det["class_name"],
                                detection_id=det["detection_id"],
                                selection_score=selection["selection_score"],
                            )
                            visualization.save_image(overlay_path, overlay)
                            measurement = measure_mask(
                                mask,
                                det["box_xyxy"],
                                det["class_name"],
                                settings.get("measurement", {}),
                            )
                            physical = calibration.convert(measurement, calibration_result)
                            fields = _success_sam_fields(
                                selection["predicted_score"],
                                selection["selection_score"],
                                selection["selected_index"],
                                candidate_count,
                            )
                            row = {
                                **base,
                                **fields,
                                **measurement,
                                **physical,
                                "sam_mask_path": _relative(mask_path, output_dir),
                                "sam_overlay_path": _relative(overlay_path, output_dir),
                            }
                            image_detection_rows.append(row)
                            image_measurement_rows.append(row)
                            image_record["segmentation_successes"] += 1
                            combined_items.append(
                                {
                                    **det,
                                    "mask": mask,
                                    "selection_score": selection["selection_score"],
                                }
                            )

                            skeleton = _selection_audit_skeleton(mask, det["class_name"])
                            audit_label = (
                                f"#{det['detection_id']} {det['class_name']} "
                                f"area={measurement['mask_area_px']}px "
                                f"skel={float(measurement.get('skeleton_length_px') or 0):.1f}px"
                            )
                            audit = visualization.draw_measurement_audit(
                                image, mask, skeleton, det["box_xyxy"], audit_label
                            )
                            audit_path = audits_dir / (
                                f"{stem}_det{det['detection_id']:03d}_audit.jpg"
                            )
                            visualization.save_image(audit_path, audit)

                            sam_diag = {
                                "status": "success",
                                "reason": None,
                                "predicted_scores": [float(value) for value in sam_result["scores"]],
                                "selected_index": selection["selected_index"],
                                "predicted_score": selection["predicted_score"],
                                "selection_score": selection["selection_score"],
                                "candidates": selection["candidates"],
                                "mask_path": _relative(mask_path, output_dir),
                                "overlay_path": _relative(overlay_path, output_dir),
                                "measurement_audit_path": _relative(audit_path, output_dir),
                            }
                        else:
                            fields = _failed_sam_fields(
                                max_predicted,
                                selection.get("selection_score"),
                                None,
                                candidate_count,
                                str(selection.get("reason")),
                            )
                            row = {**base, **fields}
                            image_detection_rows.append(row)
                            image_measurement_rows.append(
                                {**row, **calibration.convert({}, calibration_result)}
                            )
                            image_record["segmentation_failures"] += 1
                            combined_items.append({**det, "mask": None, "selection_score": None})
                            sam_diag = {
                                "status": "failed",
                                "reason": selection.get("reason"),
                                "predicted_scores": [float(value) for value in sam_result["scores"]],
                                "selected_index": None,
                                "selection_score": selection.get("selection_score"),
                                "candidates": selection.get("candidates", []),
                            }

                detection_rows_all.append(row)
                diag_detections.append(
                    {
                        "detection_id": det["detection_id"],
                        "class_id": det["class_id"],
                        "class_name": det["class_name"],
                        "confidence": det["confidence"],
                        "box_xyxy": det["box_xyxy"],
                        "yolo_bbox_width_px": det["yolo_bbox_width_px"],
                        "yolo_bbox_height_px": det["yolo_bbox_height_px"],
                        "sam": sam_diag,
                        "measurement": {
                            key: value
                            for key, value in row.items()
                            if key
                            not in {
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
                            }
                        },
                    }
                )

            measurement_rows_all.extend(image_measurement_rows)

            if mode == "full":
                sam_visualization = visualization.draw_sam_combined(
                    image,
                    combined_items,
                    banner=(
                        f"MobileSAM | {model_name or 'YOLO'} detections "
                        f"| conf={metadata['confidence_threshold']:.2f}"
                    ),
                )
                sam_path = visualization.save_image(
                    sam_dir / f"{stem}_sam.jpg", sam_visualization
                )
                image_record["sam_visualization"] = _relative(sam_path, output_dir)

            diagnostics = {
                "image_filename": image_path.name,
                "image_stem": stem,
                "image_path": str(image_path),
                "image_width_px": width,
                "image_height_px": height,
                "model_name": model_name,
                "checkpoint": str(checkpoint) if checkpoint is not None else None,
                "device": metadata["device"],
                "confidence_threshold": metadata["confidence_threshold"],
                "iou_threshold": metadata["iou_threshold"],
                "imgsz": metadata["imgsz"],
                "inference_time_s": float(inference_time),
                "sam_time_s": float(sam_time) if sam_time is not None else None,
                "detection_count": len(detections),
                "detections": diag_detections,
                "calibration": calibration_result.to_dict(),
                "warnings": [],
                "errors": [],
                "yolo_visualization": image_record["yolo_visualization"],
                "sam_visualization": image_record["sam_visualization"],
                "masks_dir": image_record["masks_dir"],
            }
            diagnostics_path = write_json(diagnostics_dir / f"{stem}.json", diagnostics)
            image_record["diagnostics_path"] = _relative(diagnostics_path, output_dir)
            image_record["status"] = "ok"
        except Exception as error:  # keep processing the remaining images
            image_record["status"] = "error"
            image_record["error"] = f"{type(error).__name__}: {error}"
            write_json(
                diagnostics_dir / f"{stem}_error.json",
                {
                    "image_filename": image_path.name,
                    "status": "error",
                    "error": image_record["error"],
                    "traceback": traceback.format_exc(),
                },
            )
        image_records.append(image_record)

    if mode == "full":
        paths = reporting.write_measurement_reports(
            output_dir,
            image_records,
            detection_rows_all,
            measurement_rows_all,
            metadata,
        )
    else:
        paths = reporting.write_detection_reports(
            output_dir, image_records, detection_rows_all, metadata
        )

    summary = reporting.compute_summary(
        image_records, measurement_rows_all if mode == "full" else detection_rows_all, mode
    )
    return {
        "metadata": metadata,
        "summary": summary,
        "image_records": image_records,
        "detection_rows": detection_rows_all,
        "measurement_rows": measurement_rows_all,
        "report_paths": paths,
    }
