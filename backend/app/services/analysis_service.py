"""End-to-end analysis orchestration and per-analysis artefact storage."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from crack_analysis.src.mask_processing import clean_mask
from crack_analysis.src.skeleton_graph import analyze_skeleton
from crack_analysis.src.utils import jsonable
from crack_analysis.src.visualization import (
    draw_sam_combined,
    draw_single_mask_overlay,
    draw_yolo_detections,
)

from ..config import (
    DEFAULT_OUTPUT_HEIGHT,
    DEFAULT_OUTPUT_WIDTH,
    SUPPORTED_EXTENSIONS,
    mask_selection_config,
    measurement_config,
    runtime,
)
from ..errors import ServiceError
from ..schemas import (
    AutomaticHomographyRequest,
    DetectionRequest,
    FullAnalysisRequest,
    ManualHomographyRequest,
    SegmentationRequest,
)
from ..storage import AnalysisStore, store
from ..utils import (
    decode_image,
    file_url,
    read_image,
    utc_now,
    versioned_file_url,
    write_image,
)
from .homography_service import (
    automatic_homography,
    compute_bev,
    draw_corners_preview,
    validate_manual_points,
)
from .measurement_service import measure, measurement_summary
from .report_service import write_reports
from .sam_service import sam_manager
from .skeleton_service import (
    build_skeleton,
    combined_visualization,
    diagnostic_skeleton_overlay,
    skeleton_image,
    skeleton_overlay,
)
from .yolo_service import model_manager


def _safe_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
    return token or "class"


class AnalysisService:
    def __init__(self, analysis_store: AnalysisStore | None = None):
        self.store = analysis_store or store

    # ------------------------------------------------------------------ helpers
    def _load(self, analysis_id: str) -> dict[str, Any]:
        try:
            return self.store.read_analysis(analysis_id)
        except KeyError as error:
            raise ServiceError("Analysis not found", 404, "analysis_not_found") from error

    def _save(self, analysis_id: str, record: dict[str, Any]) -> dict[str, Any]:
        self.store.write_analysis(analysis_id, jsonable(record))
        return record

    def _original(self, analysis_id: str) -> np.ndarray:
        try:
            path = self.store.original_path(analysis_id)
        except FileNotFoundError as error:
            raise ServiceError("Original image is missing", 409, "original_missing") from error
        return read_image(path)

    def _bev_path(self, analysis_id: str) -> Path:
        path = self.store.path(analysis_id, "homography", "bev.png")
        if not path.is_file():
            raise ServiceError(
                "Bird's-eye view has not been generated yet",
                409,
                "bev_missing",
            )
        return path

    def _clear_downstream(self, record: dict[str, Any], keep: str) -> None:
        order = ["homography", "detection", "segmentation", "results"]
        if keep in order:
            for key in order[order.index(keep) + 1 :]:
                record[key] = None
        timings = record.setdefault("timings", {})
        for key in ("detection_s", "segmentation_s", "measurement_s", "total_s"):
            if keep in {"homography", "detection", "segmentation"}:
                timings.pop(key, None)

    # ------------------------------------------------------------------ upload
    def upload(self, filename: str, data: bytes) -> dict[str, Any]:
        original_name = Path(filename or "upload").name
        extension = Path(original_name).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise ServiceError(
                f"Unsupported file type '{extension or 'unknown'}'. Use JPG, JPEG, "
                "PNG, WEBP or BMP.",
                415,
                "unsupported_file_type",
            )
        if not data:
            raise ServiceError("Uploaded file is empty", 400, "empty_upload")
        if len(data) > runtime.max_upload_bytes:
            limit_mb = runtime.max_upload_bytes / (1024 * 1024)
            raise ServiceError(
                f"File exceeds the {limit_mb:.0f} MB upload limit",
                413,
                "file_too_large",
            )
        try:
            image = decode_image(data)
        except ValueError as error:
            raise ServiceError(str(error), 400, "invalid_image") from error

        height, width = image.shape[:2]
        analysis_id, _ = self.store.create()
        self.store.save_original(analysis_id, data, extension)
        record = {
            "analysis_id": analysis_id,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "status": "uploaded",
            "original_filename": original_name,
            "original_ext": extension,
            "image_width": int(width),
            "image_height": int(height),
            "original_url": file_url(analysis_id, f"original{extension}"),
            "homography": None,
            "detection": None,
            "segmentation": None,
            "results": None,
            "timings": {},
            "notes": [],
        }
        self._save(analysis_id, record)
        return record

    # ------------------------------------------------------------------ homography
    def manual_homography(
        self, analysis_id: str, request: ManualHomographyRequest
    ) -> dict[str, Any]:
        record = self._load(analysis_id)
        image = self._original(analysis_id)
        height, width = image.shape[:2]
        points = [[point.x, point.y] for point in request.points]
        validation = validate_manual_points(points, width, height)
        if not validation["valid"]:
            raise ServiceError(
                "Invalid quadrilateral",
                422,
                "invalid_quadrilateral",
                details={"errors": validation["errors"]},
            )
        updated = self._apply_homography(
            analysis_id,
            record,
            image,
            np.asarray(validation["corners"], dtype=np.float64),
            method="manual",
            physical_width_m=request.physical_width_m,
            physical_length_m=request.physical_length_m,
            output_width=request.output_width,
            output_height=request.output_height,
            confidence=None,
            automatic_info=None,
        )
        return self._homography_response(updated)

    def automatic_homography(
        self, analysis_id: str, request: AutomaticHomographyRequest
    ) -> dict[str, Any]:
        record = self._load(analysis_id)
        image = self._original(analysis_id)
        start = time.perf_counter()
        detection = automatic_homography(image, request.model_dump(exclude={"force"}))
        elapsed = time.perf_counter() - start

        preview_path = self.store.path(analysis_id, "homography", "automatic_preview.jpg")
        write_image(preview_path, detection["preview"])
        preview_url = versioned_file_url(analysis_id, "homography", "automatic_preview.jpg")

        mask_url = None
        if detection.get("mask") is not None:
            write_image(
                self.store.path(analysis_id, "homography", "automatic_mask.png"),
                detection["mask"],
            )
            mask_url = versioned_file_url(analysis_id, "homography", "automatic_mask.png")

        debug_url = None
        if detection.get("debug") is not None:
            write_image(
                self.store.path(analysis_id, "homography", "automatic_debug.jpg"),
                detection["debug"],
            )
            debug_url = versioned_file_url(analysis_id, "homography", "automatic_debug.jpg")

        status = detection["status"]
        can_generate = status == "success" or (request.force and detection["corners"])

        record["timings"]["homography_s"] = round(float(elapsed), 4)
        if not can_generate:
            record["homography"] = {
                "method": "automatic",
                "status": status,
                "confidence": detection["confidence"],
                "reason": detection["reason"],
                "corners": detection["corners"],
                "preview_url": preview_url,
                "mask_url": mask_url,
                "debug_url": debug_url,
                "guide": detection["guide"],
                "bev_url": None,
            }
            record["status"] = "homography_failed"
            self._clear_downstream(record, "homography")
            self._save(analysis_id, record)
            return {
                "analysis_id": analysis_id,
                "status": status,
                "confidence": detection["confidence"],
                "reason": detection["reason"],
                "corners": detection["corners"],
                "preview_url": preview_url,
                "mask_url": mask_url,
                "debug_url": debug_url,
                "guide": detection["guide"],
                "bev_url": None,
                "can_apply_manually": bool(detection["corners"]),
            }

        applied = self._apply_homography(
            analysis_id,
            record,
            image,
            np.asarray(detection["corners"], dtype=np.float64),
            method="automatic",
            physical_width_m=request.physical_width_m,
            physical_length_m=request.physical_length_m,
            output_width=request.output_width,
            output_height=request.output_height,
            confidence=detection["confidence"],
            automatic_info={
                "status": status,
                "reason": detection["reason"],
                "guide": detection["guide"],
                "preview_url": preview_url,
                "mask_url": mask_url,
                "debug_url": debug_url,
            },
        )
        applied["homography"]["preview_url"] = preview_url
        self._save(analysis_id, applied)
        return self._homography_response(applied)

    def _apply_homography(
        self,
        analysis_id: str,
        record: dict[str, Any],
        image: np.ndarray,
        corners: np.ndarray,
        method: str,
        physical_width_m: float | None,
        physical_length_m: float | None,
        output_width: int | None,
        output_height: int | None,
        confidence: float | None,
        automatic_info: dict[str, Any] | None,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        try:
            result = compute_bev(
                image,
                corners,
                physical_width_m=physical_width_m,
                physical_length_m=physical_length_m,
            output_width=output_width
            or (None if physical_width_m and physical_length_m else runtime.output_width or DEFAULT_OUTPUT_WIDTH),
            output_height=output_height
            or (None if physical_width_m and physical_length_m else runtime.output_height or DEFAULT_OUTPUT_HEIGHT),

            )
        except ValueError as error:
            raise ServiceError(str(error), 422, "homography_failed") from error

        bev_path = self.store.path(analysis_id, "homography", "bev.png")
        write_image(bev_path, result["bev"])

        banner = [
            f"{method.capitalize()} homography",
            f"Source {image.shape[1]}x{image.shape[0]} -> BEV "
            f"{result['destination_size'][0]}x{result['destination_size'][1]}",
            f"Calibration: {result['calibration_status']}",
        ]
        if confidence is not None:
            banner.insert(1, f"Automatic confidence {confidence:.2f}")
        preview = draw_corners_preview(image, corners, banner)
        preview_path = self.store.path(analysis_id, "homography", "preview.jpg")
        write_image(preview_path, preview)

        elapsed = time.perf_counter() - start
        homography = {
            "method": method,
            "status": "success",
            "corners": [[float(x), float(y)] for x, y in corners.tolist()],
            "preview_url": versioned_file_url(analysis_id, "homography", "preview.jpg"),
            "bev_url": versioned_file_url(analysis_id, "homography", "bev.png"),
            "bev_width": int(result["destination_size"][0]),
            "bev_height": int(result["destination_size"][1]),
            "matrix": result["matrix"],
            "source_area_px": float(result["area_px"]),
            "source_area_ratio": float(result["area_ratio"]),
            "physical_width_m": physical_width_m,
            "physical_length_m": physical_length_m,
            "scale_x_m_per_px": result["scale_x_m_per_px"],
            "scale_y_m_per_px": result["scale_y_m_per_px"],
            "calibration_status": result["calibration_status"],
            "confidence": confidence,
            "notes": result["notes"],
            "automatic": automatic_info,
        }
        record["homography"] = homography
        record["timings"]["homography_s"] = round(float(elapsed), 4)
        record["status"] = "bev_ready"
        self._clear_downstream(record, "homography")
        self._save(analysis_id, record)
        return record

    def _homography_response(self, record: dict[str, Any]) -> dict[str, Any]:
        homography = record.get("homography") or {}
        automatic = homography.get("automatic") or {}
        return {
            "analysis_id": record["analysis_id"],
            "status": homography.get("status"),
            "method": homography.get("method"),
            "corners": homography.get("corners"),
            "preview_url": homography.get("preview_url"),
            "bev_url": homography.get("bev_url"),
            "bev_width": homography.get("bev_width"),
            "bev_height": homography.get("bev_height"),
            "matrix": homography.get("matrix"),
            "scale_x_m_per_px": homography.get("scale_x_m_per_px"),
            "scale_y_m_per_px": homography.get("scale_y_m_per_px"),
            "physical_width_m": homography.get("physical_width_m"),
            "physical_length_m": homography.get("physical_length_m"),
            "calibration_status": homography.get("calibration_status"),
            "confidence": homography.get("confidence"),
            "notes": homography.get("notes"),
            "automatic": homography.get("automatic"),
            "guide": automatic.get("guide"),
            "mask_url": automatic.get("mask_url"),
            "debug_url": automatic.get("debug_url"),
        }

    # ------------------------------------------------------------------ detection
    def detect(self, analysis_id: str, request: DetectionRequest) -> dict[str, Any]:
        record = self._load(analysis_id)
        homography = record.get("homography") or {}
        if not homography.get("bev_url"):
            raise ServiceError(
                "Generate a bird's-eye view before running detection",
                409,
                "bev_missing",
            )
        bev = read_image(self._bev_path(analysis_id))
        model_id = request.model or runtime.default_model
        start = time.perf_counter()
        result = model_manager.detect(
            model_id=model_id,
            image_bgr=bev,
            confidence=request.confidence,
            iou=request.iou,
            imgsz=request.imgsz,
            classes=request.classes,
            device=request.device or runtime.device,
        )
        elapsed = time.perf_counter() - start

        detections = result["detections"]
        annotated = draw_yolo_detections(
            bev,
            detections,
            no_detection_text="No damage detected",
            banner=(
                f"{result['model_id']} | conf={request.confidence:.2f} "
                f"| iou={request.iou:.2f} | imgsz={request.imgsz} | {result['device']}"
            ),
        )
        annotated_path = self.store.path(analysis_id, "detection", "yolo.jpg")
        write_image(annotated_path, annotated)

        detection_record = {
            "model": result["model_id"],
            "model_display_name": result["model_id"],
            "confidence": float(request.confidence),
            "iou": float(request.iou),
            "imgsz": int(request.imgsz),
            "classes": request.classes,
            "device": result["device"],
            "device_description": result["device_description"],
            "count": len(detections),
            "has_detections": bool(detections),
            "inference_time_s": round(float(result["inference_time_s"]), 4),
            "annotated_url": versioned_file_url(analysis_id, "detection", "yolo.jpg"),
            "bev_url": homography.get("bev_url"),
            "detections": jsonable(detections),
            "message": None if detections else "No damage was detected in the BEV image.",
        }
        record["detection"] = detection_record
        record["segmentation"] = None
        record["results"] = None
        record["timings"]["detection_s"] = round(float(elapsed), 4)
        record["timings"].pop("segmentation_s", None)
        record["timings"].pop("measurement_s", None)
        record["status"] = "detected"
        self._save(analysis_id, record)
        return {
            "analysis_id": analysis_id,
            "detection": detection_record,
        }

    # ------------------------------------------------------------------ segmentation
    def segment(
        self, analysis_id: str, request: SegmentationRequest
    ) -> dict[str, Any]:
        record = self._load(analysis_id)
        detection = record.get("detection") or {}
        detections = list(detection.get("detections") or [])
        if not detections:
            raise ServiceError(
                "There are no YOLO detections to segment",
                409,
                "no_detections",
            )
        if request.detection_ids:
            wanted = set(int(value) for value in request.detection_ids)
            detections = [
                item for item in detections if int(item["detection_id"]) in wanted
            ]
            if not detections:
                raise ServiceError(
                    "None of the requested detection IDs exist",
                    404,
                    "detection_not_found",
                )
        bev = read_image(self._bev_path(analysis_id))
        homography = record.get("homography") or {}
        scale_x = homography.get("scale_x_m_per_px")
        scale_y = homography.get("scale_y_m_per_px")
        measurement_settings = measurement_config()

        sam_result = sam_manager.segment(
            bev,
            detections,
            selection_config=request.mask_selection or mask_selection_config(),
            device=request.device or runtime.device,
        )

        segmentation_dir = self.store.path(analysis_id, "segmentation")
        segmentation_dir.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        combined_items: list[dict[str, Any]] = []
        measurements: list[dict[str, Any]] = []
        measurement_start = time.perf_counter()

        for item in sam_result["items"]:
            det_id = int(item["detection_id"])
            token = f"det{det_id:03d}_{_safe_token(item['class_name'])}"
            detection_record = next(
                (d for d in detections if int(d["detection_id"]) == det_id), {}
            )
            stored: dict[str, Any] = {
                "detection_id": det_id,
                "class_id": item["class_id"],
                "class_name": item["class_name"],
                "confidence": item["confidence"],
                "box_xyxy": item["box_xyxy"],
                "yolo_bbox_width_px": detection_record.get("yolo_bbox_width_px"),
                "yolo_bbox_height_px": detection_record.get("yolo_bbox_height_px"),
                "status": item["status"],
                "reason": item["reason"],
                "predicted_score": item.get("predicted_score"),
                "selection_score": item.get("selection_score"),
                "selected_index": item.get("selected_index"),
                "candidate_count": item.get("candidate_count"),
                "warnings": item.get("warnings", []),
                "candidates": item.get("candidates", []),
                "mask_url": None,
                "original_mask_url": None,
                "processed_mask_url": None,
                "skeleton_url": None,
                "pruned_skeleton_url": None,
                "main_path_url": None,
                "diagnostic_overlay_url": None,
                "skeleton_overlay_url": None,
                "overlay_url": None,
                "combined_url": None,
                "measurement": None,
            }
            mask = item.get("mask")
            if item["status"] == "success" and mask is not None:
                original_mask = mask.astype(bool)
                mask_path = segmentation_dir / f"{token}_mask.png"
                write_image(mask_path, (original_mask.astype(np.uint8) * 255))

                processed_mask = clean_mask(
                    original_mask,
                    min_component_area_px=int(
                        measurement_settings.get("min_component_area_px", 10)
                    ),
                    min_hole_area_px=int(
                        measurement_settings.get("min_hole_area_px", 8)
                    ),
                )
                processed_mask_path = segmentation_dir / f"{token}_processed_mask.png"
                write_image(
                    processed_mask_path, processed_mask.astype(np.uint8) * 255
                )

                skeleton = build_skeleton(
                    processed_mask,
                    int(measurement_settings.get("min_component_area_px", 10)),
                )
                skeleton_path = segmentation_dir / f"{token}_skeleton.png"
                write_image(skeleton_path, skeleton_image(skeleton))

                graph = analyze_skeleton(skeleton, measurement_settings)
                pruned_skeleton_path = segmentation_dir / f"{token}_pruned_skeleton.png"
                write_image(
                    pruned_skeleton_path, skeleton_image(graph["pruned_skeleton"])
                )
                main_path_path = segmentation_dir / f"{token}_main_path.png"
                write_image(main_path_path, skeleton_image(graph["main_path_mask"]))
                diagnostic_path = segmentation_dir / f"{token}_diagnostic.jpg"
                write_image(
                    diagnostic_path,
                    diagnostic_skeleton_overlay(
                        bev,
                        skeleton,
                        graph["pruned_skeleton"],
                        graph["main_path_mask"],
                    ),
                )

                overlay = draw_single_mask_overlay(
                    bev,
                    processed_mask,
                    item["box_xyxy"],
                    item["class_id"],
                    item["class_name"],
                    detection_id=det_id,
                    selection_score=item.get("selection_score"),
                )
                overlay_path = segmentation_dir / f"{token}_overlay.jpg"
                write_image(overlay_path, overlay)

                skeleton_overlay_path = segmentation_dir / f"{token}_skeleton_overlay.jpg"
                write_image(
                    skeleton_overlay_path,
                    skeleton_overlay(bev, skeleton),
                )

                combined = combined_visualization(
                    bev,
                    processed_mask,
                    skeleton,
                    item["box_xyxy"],
                    label=(
                        f"#{det_id} {item['class_name']} "
                        f"conf={item['confidence']:.2f}"
                    ),
                )
                combined_path = segmentation_dir / f"{token}_combined.jpg"
                write_image(combined_path, combined)

                measurement = measure(
                    processed_mask,
                    item["box_xyxy"],
                    item["class_name"],
                    scale_x_m_per_px=scale_x,
                    scale_y_m_per_px=scale_y,
                    config=measurement_settings,
                    slab_width_m=homography.get("physical_width_m"),
                    slab_length_m=homography.get("physical_length_m"),
                )
                measurements.append(measurement)

                stored.update(
                    {
                        "mask_url": versioned_file_url(
                            analysis_id, "segmentation", mask_path.name
                        ),
                        "original_mask_url": versioned_file_url(
                            analysis_id, "segmentation", mask_path.name
                        ),
                        "processed_mask_url": versioned_file_url(
                            analysis_id, "segmentation", processed_mask_path.name
                        ),
                        "skeleton_url": versioned_file_url(
                            analysis_id, "segmentation", skeleton_path.name
                        ),
                        "pruned_skeleton_url": versioned_file_url(
                            analysis_id, "segmentation", pruned_skeleton_path.name
                        ),
                        "main_path_url": versioned_file_url(
                            analysis_id, "segmentation", main_path_path.name
                        ),
                        "diagnostic_overlay_url": versioned_file_url(
                            analysis_id, "segmentation", diagnostic_path.name
                        ),
                        "skeleton_overlay_url": versioned_file_url(
                            analysis_id, "segmentation", skeleton_overlay_path.name
                        ),
                        "overlay_url": versioned_file_url(
                            analysis_id, "segmentation", overlay_path.name
                        ),
                        "combined_url": versioned_file_url(
                            analysis_id, "segmentation", combined_path.name
                        ),
                        "original_mask_area_px": int(original_mask.sum()),
                        "processed_mask_area_px": int(processed_mask.sum()),
                        "measurement": jsonable(measurement),
                    }
                )
                combined_items.append(
                    {
                        **detection_record,
                        "mask": processed_mask,
                        "selection_score": item.get("selection_score"),
                    }
                )
            items.append(stored)

        overview = draw_sam_combined(
            bev,
            combined_items,
            banner=(
                f"MobileSAM | {detection.get('model')} | "
                f"conf={detection.get('confidence', 0):.2f}"
            ),
        )
        overview_path = segmentation_dir / "sam_overview.jpg"
        write_image(overview_path, overview)

        measurement_elapsed = time.perf_counter() - measurement_start
        successes = sum(1 for item in items if item["status"] == "success")
        failures = len(items) - successes
        segmentation_record = {
            "status": "success" if successes else "failed",
            "device": sam_result["device"],
            "device_description": sam_result["device_description"],
            "checkpoint": sam_result["checkpoint"],
            "sam_time_s": round(float(sam_result["sam_time_s"]), 4),
            "attempted": len(items),
            "successes": successes,
            "failures": failures,
            "overview_url": versioned_file_url(analysis_id, "segmentation", "sam_overview.jpg"),
            "items": jsonable(items),
            "measurement_summary": measurement_summary(measurements),
        }
        record["segmentation"] = segmentation_record
        record["results"] = None
        record["timings"]["segmentation_s"] = round(
            float(sam_result["sam_time_s"]), 4
        )
        record["timings"]["measurement_s"] = round(float(measurement_elapsed), 4)
        record["status"] = "segmented"
        self._save(analysis_id, record)
        return {"analysis_id": analysis_id, "segmentation": segmentation_record}

    # ------------------------------------------------------------------ results
    def build_results(self, analysis_id: str) -> dict[str, Any]:
        record = self._load(analysis_id)
        segmentation = record.get("segmentation")
        detection = record.get("detection") or {}
        if segmentation is None:
            if not detection:
                raise ServiceError(
                    "Run detection before building results",
                    409,
                    "detection_missing",
                )
            segmentation = {
                "attempted": 0,
                "successes": 0,
                "failures": 0,
                "items": [],
                "overview_url": None,
            }
        homography = record.get("homography") or {}
        timings = record.get("timings") or {}
        total_processing = sum(
            float(timings.get(key) or 0.0)
            for key in ("homography_s", "detection_s", "segmentation_s", "measurement_s")
        )
        timings["total_s"] = round(total_processing, 4)

        items = segmentation.get("items", [])
        rows = [
            item
            for item in items
            if item.get("status") == "success"
        ]
        calibration_status = homography.get("calibration_status", "not_calibrated")
        summary = {
            "original_filename": record.get("original_filename"),
            "homography_method": homography.get("method"),
            "automatic_confidence": homography.get("confidence"),
            "model": detection.get("model"),
            "detection_count": detection.get("count", 0),
            "segmentation_attempted": segmentation.get("attempted", 0),
            "segmentation_successes": segmentation.get("successes", 0),
            "segmentation_failures": segmentation.get("failures", 0),
            "calibration_status": calibration_status,
            "scale_x_m_per_px": homography.get("scale_x_m_per_px"),
            "scale_y_m_per_px": homography.get("scale_y_m_per_px"),
            "physical_width_m": homography.get("physical_width_m"),
            "physical_length_m": homography.get("physical_length_m"),
            "bev_width": homography.get("bev_width"),
            "bev_height": homography.get("bev_height"),
            "total_processing_s": timings["total_s"],
            "measurement_summary": measurement_summary(
                [item.get("measurement") for item in rows if item.get("measurement")]
            ),
        }

        report_dir = self.store.path(analysis_id, "results")
        write_reports(
            report_dir,
            metadata={
                "analysis_id": analysis_id,
                "summary": summary,
                "homography": homography,
                "detection": {
                    key: value
                    for key, value in detection.items()
                    if key != "detections"
                },
                "calibration_status": calibration_status,
            },
            items=items,
        )

        results = {
            "summary": summary,
            "visualizations": {
                "original_url": record.get("original_url"),
                "homography_preview_url": homography.get("preview_url"),
                "bev_url": homography.get("bev_url"),
                "yolo_url": detection.get("annotated_url"),
                "sam_overview_url": segmentation.get("overview_url"),
                "items": items,
            },
            "rows": rows,
            "reports": {
                "csv_url": versioned_file_url(analysis_id, "results", "measurements.csv"),
                "json_url": versioned_file_url(analysis_id, "results", "results.json"),
            },
        }
        record["results"] = results
        record["timings"] = timings
        record["status"] = "completed"
        self._save(analysis_id, record)
        return results

    def get_results(self, analysis_id: str) -> dict[str, Any]:
        record = self._load(analysis_id)
        if record.get("results") is None:
            return self.build_results(analysis_id)
        return record["results"]

    # ------------------------------------------------------------------ full run
    def run_full(self, analysis_id: str, request: FullAnalysisRequest) -> dict[str, Any]:
        if request.homography_method == "manual":
            if not request.points:
                raise ServiceError(
                    "Manual homography requires four points",
                    422,
                    "points_required",
                )
            self.manual_homography(
                analysis_id,
                ManualHomographyRequest(
                    points=request.points,
                    physical_width_m=request.physical_width_m,
                    physical_length_m=request.physical_length_m,
                    output_width=request.output_width,
                    output_height=request.output_height,
                ),
            )
        else:
            result = self.automatic_homography(
                analysis_id,
                AutomaticHomographyRequest(
                    force=request.force_automatic,
                    physical_width_m=request.physical_width_m,
                    physical_length_m=request.physical_length_m,
                    output_width=request.output_width,
                    output_height=request.output_height,
                    roi_top=request.roi_top,
                    contrast=request.contrast,
                    s_max=request.s_max,
                    v_min=request.v_min,
                    dash_index=request.dash_index,
                    inset=request.inset,
                    max_asym=request.max_asym,
                ),
            )
            if not result.get("bev_url"):
                raise ServiceError(
                    result.get("reason") or "Automatic homography failed",
                    422,
                    "automatic_homography_failed",
                    details={
                        "corners": result.get("corners"),
                        "preview_url": result.get("preview_url"),
                        "confidence": result.get("confidence"),
                    },
                )

        detection_result = self.detect(analysis_id, request.detection)
        detection = detection_result["detection"]
        if detection.get("has_detections"):
            self.segment(analysis_id, request.segmentation)
        results = self.build_results(analysis_id)
        return {
            "analysis_id": analysis_id,
            "status": "completed",
            "detection": detection,
            "results": results,
        }

    # ------------------------------------------------------------------ reads
    def get(self, analysis_id: str) -> dict[str, Any]:
        return self._load(analysis_id)

    def list(self) -> list[dict[str, Any]]:
        summaries = []
        for record in self.store.list_analyses():
            detection = record.get("detection") or {}
            homography = record.get("homography") or {}
            results = record.get("results") or {}
            summary = results.get("summary") or {}
            summaries.append(
                {
                    "analysis_id": record.get("analysis_id"),
                    "created_at": record.get("created_at"),
                    "updated_at": record.get("updated_at"),
                    "status": record.get("status"),
                    "original_filename": record.get("original_filename"),
                    "original_url": record.get("original_url"),
                    "image_width": record.get("image_width"),
                    "image_height": record.get("image_height"),
                    "homography_method": homography.get("method"),
                    "model": detection.get("model"),
                    "detection_count": detection.get("count"),
                    "segmentation_successes": summary.get("segmentation_successes"),
                    "calibration_status": homography.get("calibration_status"),
                    "bev_url": homography.get("bev_url"),
                }
            )
        return summaries

    def delete(self, analysis_id: str) -> None:
        try:
            self.store.delete(analysis_id)
        except KeyError as error:
            raise ServiceError("Analysis not found", 404, "analysis_not_found") from error


analysis_service = AnalysisService()
