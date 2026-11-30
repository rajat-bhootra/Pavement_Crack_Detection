"""MobileSAM singleton and box-prompt segmentation with mask selection."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from crack_analysis.src.mask_selector import select_mask
from crack_analysis.src.sam_segmenter import MobileSAMSegmenter
from crack_analysis.src.yolo_detector import device_description, resolve_device

from ..config import SAM_CHECKPOINT, mask_selection_config
from ..errors import ServiceError


class SamManager:
    """Loads MobileSAM once and reuses the image embedding per BEV."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._segmenter: MobileSAMSegmenter | None = None
        self._device: str | None = None

    def get_segmenter(self, device: str | None = None) -> MobileSAMSegmenter:
        resolved = resolve_device(device or "auto")
        with self._lock:
            if self._segmenter is not None and self._device == resolved:
                return self._segmenter
            if self._segmenter is not None:
                self._segmenter.release()
                self._segmenter = None
            if not SAM_CHECKPOINT.is_file():
                raise ServiceError(
                    "MobileSAM checkpoint is missing at models/mobile_sam.pt",
                    503,
                    "sam_checkpoint_missing",
                )
            try:
                self._segmenter = MobileSAMSegmenter(
                    checkpoint=SAM_CHECKPOINT,
                    model_type="vit_t",
                    device=resolved,
                    multimask_output=True,
                )
            except Exception as error:
                self._empty_cuda_cache()
                raise ServiceError(
                    f"Could not load MobileSAM: {type(error).__name__}: {error}",
                    500,
                    "sam_load_failed",
                ) from error
            self._device = resolved
            return self._segmenter

    def segment(
        self,
        image_bgr: np.ndarray,
        detections: list[dict[str, Any]],
        selection_config: dict[str, Any] | None = None,
        device: str | None = None,
    ) -> dict[str, Any]:
        if not detections:
            return {
                "items": [],
                "sam_time_s": 0.0,
                "device": resolve_device(device or "auto"),
                "device_description": device_description(resolve_device(device or "auto")),
                "checkpoint": SAM_CHECKPOINT.name,
            }

        with self._lock:
            segmenter = self.get_segmenter(device)
            boxes = [detection["box_xyxy"] for detection in detections]
            try:
                results, elapsed = segmenter.segment_image(image_bgr, boxes)
            except RuntimeError as error:
                message = str(error)
                if "out of memory" in message.lower():
                    self._empty_cuda_cache()
                    raise ServiceError(
                        "GPU ran out of memory during MobileSAM segmentation. "
                        "Try a smaller BEV image or close other GPU applications.",
                        503,
                        "gpu_out_of_memory",
                        details=message,
                    ) from error
                raise ServiceError(
                    f"MobileSAM inference failed: {type(error).__name__}: {message}",
                    500,
                    "sam_inference_failed",
                ) from error

            config = self._normalise_config(selection_config)
            height, width = image_bgr.shape[:2]
            items: list[dict[str, Any]] = []
            for detection, result in zip(detections, results):
                items.append(
                    self._select_for_detection(
                        detection, result, (height, width), config
                    )
                )
            return {
                "items": items,
                "sam_time_s": float(elapsed),
                "device": segmenter.device,
                "device_description": device_description(segmenter.device),
                "checkpoint": SAM_CHECKPOINT.name,
                "multimask_output": segmenter.multimask_output,
            }

    @staticmethod
    def _normalise_config(selection_config: dict[str, Any] | None) -> dict[str, Any]:
        config = selection_config or mask_selection_config()
        if "mask_selection" in config:
            return config
        return {"mask_selection": config}

    @staticmethod
    def _select_for_detection(
        detection: dict[str, Any],
        result: dict[str, Any],
        image_shape: tuple[int, int],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        base = {
            "detection_id": detection["detection_id"],
            "class_id": detection["class_id"],
            "class_name": detection["class_name"],
            "confidence": detection["confidence"],
            "box_xyxy": detection["box_xyxy"],
            "status": "failed",
            "reason": None,
            "mask": None,
            "predicted_score": None,
            "selection_score": None,
            "selected_index": None,
            "candidate_count": 0,
            "warnings": [],
            "candidates": [],
        }
        if result.get("error"):
            base["reason"] = str(result["error"])
            return base

        scores = np.asarray(result.get("scores", []), dtype=float)
        masks = np.asarray(result.get("masks", []))
        base["candidate_count"] = int(masks.shape[0]) if masks.ndim >= 1 else 0
        selection = select_mask(
            masks,
            scores,
            detection["box_xyxy"],
            detection["class_name"],
            image_shape,
            config,
        )
        base["candidates"] = selection.get("candidates", [])
        base["warnings"] = selection.get("warnings", [])
        base["selected_index"] = selection.get("selected_index")
        base["predicted_score"] = selection.get("predicted_score")
        base["selection_score"] = selection.get("selection_score")
        if selection.get("status") == "success":
            base["status"] = "success"
            base["mask"] = selection["mask"]
            base["reason"] = None
        else:
            base["reason"] = selection.get("reason") or "no suitable mask"
        return base

    def loaded(self) -> bool:
        with self._lock:
            return self._segmenter is not None

    def release(self) -> None:
        with self._lock:
            if self._segmenter is not None:
                self._segmenter.release()
            self._segmenter = None
            self._device = None
            self._empty_cuda_cache()

    @staticmethod
    def _empty_cuda_cache() -> None:
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


sam_manager = SamManager()


def sam_status() -> dict[str, Any]:
    device = resolve_device("auto")
    return {
        "checkpoint_present": SAM_CHECKPOINT.is_file(),
        "checkpoint_file": SAM_CHECKPOINT.name,
        "model_type": "vit_t",
        "loaded": sam_manager.loaded(),
        "selected_device": device,
        "device_description": device_description(device),
    }
