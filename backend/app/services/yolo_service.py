"""YOLO model discovery, single-instance loading and inference."""

from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Any

import numpy as np

from crack_analysis.src.yolo_detector import (
    YOLODetector,
    checkpoint_metadata,
    device_description,
    resolve_device,
)

from ..config import DEFAULT_MODEL, MODEL_DIR
from ..errors import ServiceError
from ..utils import finite_or_none


def _model_directories() -> list[Path]:
    if not MODEL_DIR.is_dir():
        return []
    return sorted((path for path in MODEL_DIR.iterdir() if path.is_dir()), key=lambda p: p.name)


def _find_checkpoint(directory: Path) -> Path | None:
    best = sorted(directory.rglob("best.pt"))
    if best:
        return best[0]
    last = sorted(directory.rglob("last.pt"))
    if last:
        return last[0]
    return None


FINE_TUNED_SUFFIX = "_rigidmix-ft"
HIDDEN_MODEL_IDS = {
    "yolov8s_960_rigidmix-ft",
    "yolov8n_hard_negative_v1_rigidmix-ft",
    "yolov8n_baseline-2_rigidmix-ft",
}


def _display_name(model_id: str) -> str:
    if model_id.endswith(FINE_TUNED_SUFFIX):
        return model_id[: -len(FINE_TUNED_SUFFIX)]
    return model_id


def _training_summary(directory: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"imgsz": None, "epochs": None, "val_map50_95": None}
    args_path = directory / "args.yaml"
    if args_path.is_file():
        try:
            import yaml

            with args_path.open("r", encoding="utf-8") as handle:
                args = yaml.safe_load(handle) or {}
            summary["imgsz"] = args.get("imgsz")
            summary["epochs"] = args.get("epochs")
        except (OSError, ValueError):
            pass
    results_path = directory / "results.csv"
    if results_path.is_file():
        try:
            import csv

            with results_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            best = -1.0
            for row in rows:
                try:
                    value = float(row.get("metrics/mAP50-95(B)", ""))
                except (TypeError, ValueError):
                    continue
                best = max(best, value)
            summary["val_map50_95"] = best if best >= 0 else None
        except (OSError, ValueError):
            pass
    return summary


class ModelManager:
    """Keeps exactly one YOLO detector in memory (4 GB VRAM constraint)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._detector: YOLODetector | None = None
        self._detector_key: str | None = None
        self._metadata_cache: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ discovery
    def available_models(self) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        for directory in _model_directories():
            if directory.name in HIDDEN_MODEL_IDS:
                continue
            if not directory.name.endswith(FINE_TUNED_SUFFIX):
                continue
            checkpoint = _find_checkpoint(directory)
            training = _training_summary(directory)
            models.append(
                {
                    "id": directory.name,
                    "name": _display_name(directory.name),
                    "status": "available" if checkpoint else "checkpoint_missing",
                    "has_checkpoint": checkpoint is not None,
                    "checkpoint_file": checkpoint.name if checkpoint else None,
                    "imgsz": training["imgsz"],
                    "epochs": training["epochs"],
                    "val_map50_95": training["val_map50_95"],
                    "is_default": directory.name == DEFAULT_MODEL,
                }
            )
        return models

    def resolve_checkpoint(self, model_id: str | None) -> tuple[str, Path]:
        identifier = (model_id or DEFAULT_MODEL).strip()
        if "/" in identifier or "\\" in identifier or ".." in identifier:
            raise ServiceError("Invalid model identifier", 400, "invalid_model")
        directory = MODEL_DIR / identifier
        if not directory.is_dir():
            raise ServiceError(
                f"Unknown model '{identifier}'", 404, "model_not_found"
            )
        checkpoint = _find_checkpoint(directory)
        if checkpoint is None:
            raise ServiceError(
                f"Model '{identifier}' has no usable checkpoint (best.pt/last.pt)",
                409,
                "checkpoint_missing",
            )
        return identifier, checkpoint.resolve()

    def model_info(self, model_id: str) -> dict[str, Any]:
        identifier, checkpoint = self.resolve_checkpoint(model_id)
        with self._lock:
            cached = self._metadata_cache.get(identifier)
            if cached is not None:
                return cached
            try:
                metadata = checkpoint_metadata(checkpoint)
            except Exception as error:  # pragma: no cover - depends on checkpoint
                raise ServiceError(
                    f"Could not read checkpoint metadata: {type(error).__name__}: {error}",
                    500,
                    "checkpoint_unreadable",
                ) from error
            directory = checkpoint.parent.parent
            training = _training_summary(directory)
            info = {
                "id": identifier,
                "name": _display_name(identifier),
                "architecture": metadata.get("architecture"),
                "task": metadata.get("task"),
                "num_classes": metadata.get("nc"),
                "class_names": {
                    str(key): value
                    for key, value in (metadata.get("names") or {}).items()
                },
                "checkpoint_file": checkpoint.name,
                "imgsz": training.get("imgsz") or metadata.get("imgsz"),
                "epochs": training.get("epochs"),
                "val_map50_95": training.get("val_map50_95"),
                "is_default": identifier == DEFAULT_MODEL,
            }
            self._metadata_cache[identifier] = info
            return info

    # ------------------------------------------------------------------ inference
    def get_detector(self, model_id: str | None, device: str | None = None) -> YOLODetector:
        identifier, checkpoint = self.resolve_checkpoint(model_id)
        key = f"{identifier}|{checkpoint}"
        resolved_device = resolve_device(device or "auto")
        with self._lock:
            if self._detector is not None and self._detector_key == key:
                if self._detector.device != resolved_device:
                    self._detector.release()
                    self._detector = None
                else:
                    return self._detector
            if self._detector is not None:
                self._detector.release()
                self._detector = None
            detector = YOLODetector(
                checkpoint=checkpoint,
                device=resolved_device,
                imgsz=960,
                confidence=0.25,
                iou=0.70,
                max_det=300,
            )
            self._detector = detector
            self._detector_key = key
            return detector

    def detect(
        self,
        model_id: str | None,
        image_bgr: np.ndarray,
        confidence: float,
        iou: float,
        imgsz: int,
        classes: list[int] | None = None,
        device: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            detector = self.get_detector(model_id, device)
            detector.confidence = float(confidence)
            detector.iou = float(iou)
            detector.imgsz = int(imgsz)
            detector.classes = list(classes) if classes else None
            try:
                detections, elapsed = detector.detect(image_bgr)
            except RuntimeError as error:
                message = str(error)
                if "out of memory" in message.lower():
                    self._empty_cuda_cache()
                    raise ServiceError(
                        "GPU ran out of memory during YOLO inference. Lower the "
                        "inference size or close other GPU applications.",
                        503,
                        "gpu_out_of_memory",
                        details=message,
                    ) from error
                raise ServiceError(
                    f"YOLO inference failed: {type(error).__name__}: {message}",
                    500,
                    "inference_failed",
                ) from error
            return {
                "detections": detections,
                "inference_time_s": float(elapsed),
                "model": detector.model_name if hasattr(detector, "model_name") else model_id,
                "model_id": self.resolve_checkpoint(model_id)[0],
                "device": detector.device,
                "device_description": device_description(detector.device),
                "class_names": detector.names,
                "num_classes": detector.nc,
                "confidence": float(confidence),
                "iou": float(iou),
                "imgsz": int(imgsz),
            }

    def loaded_models(self) -> list[str]:
        with self._lock:
            if self._detector is None or self._detector_key is None:
                return []
            return [self._detector_key.split("|", 1)[0]]

    def release(self) -> None:
        with self._lock:
            if self._detector is not None:
                self._detector.release()
            self._detector = None
            self._detector_key = None
            self._empty_cuda_cache()

    @staticmethod
    def _empty_cuda_cache() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


model_manager = ModelManager()


def device_status() -> dict[str, Any]:
    import torch

    cuda_available = bool(torch.cuda.is_available())
    result: dict[str, Any] = {
        "cuda_available": cuda_available,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "selected_device": resolve_device("auto"),
        "device_description": device_description(resolve_device("auto")),
        "loaded_yolo_models": model_manager.loaded_models(),
    }
    if cuda_available:
        result["gpu_name"] = torch.cuda.get_device_name(0)
        result["gpu_total_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1e9, 2
        )
    return result
