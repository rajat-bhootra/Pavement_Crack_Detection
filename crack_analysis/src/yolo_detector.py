"""YOLO checkpoint loading and detection helpers."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np

from .utils import finite_or_none


def resolve_device(requested: str | int | None = "auto") -> str:
    """Resolve a requested device string, falling back to CPU when needed."""
    import torch

    cuda_available = torch.cuda.is_available()
    if requested is None or str(requested).strip().lower() in {"", "auto"}:
        return "cuda:0" if cuda_available else "cpu"
    requested = str(requested)
    if requested.lower().startswith("cuda") and not cuda_available:
        return "cpu"
    if requested.isdigit():
        return f"cuda:{requested}" if cuda_available else "cpu"
    return requested


def device_description(device: str) -> str:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        index = int(device.split(":")[1]) if ":" in device else 0
        name = torch.cuda.get_device_name(index)
        memory = torch.cuda.get_device_properties(index).total_memory / 1e9
        return f"{device} ({name}, {memory:.1f} GB VRAM)"
    return device


def _normalise_names(names: dict[int, str] | list[str] | None) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, list):
        return {index: str(value) for index, value in enumerate(names)}
    return {}


def extract_detections(result: Any, names: dict[int, str] | list[str] | None) -> list[dict[str, Any]]:
    """Convert an Ultralytics result into plain detection dictionaries."""
    class_names = _normalise_names(names)
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    try:
        if len(boxes) == 0:
            return []
    except TypeError:
        pass
    if getattr(boxes, "xyxy", None) is None:
        return []

    xyxy = boxes.xyxy.detach().cpu().numpy().astype(float)
    confidences = boxes.conf.detach().cpu().numpy().astype(float)
    classes = boxes.cls.detach().cpu().numpy().astype(int)

    detections: list[dict[str, Any]] = []
    for index, (coords, confidence, class_id) in enumerate(
        zip(xyxy, confidences, classes), start=1
    ):
        x1, y1, x2, y2 = [float(value) for value in coords.tolist()]
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        detections.append(
            {
                "detection_id": index,
                "class_id": int(class_id),
                "class_name": class_names.get(int(class_id), f"class_{class_id}"),
                "confidence": float(confidence),
                "box_xyxy": [x1, y1, x2, y2],
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "yolo_bbox_width_px": width,
                "yolo_bbox_height_px": height,
                "yolo_box_area_px": width * height,
            }
        )
    return detections


def architecture_name(depth_multiple: float | None, width_multiple: float | None, hint: str = "") -> str:
    hint = (hint or "").lower()
    for size in ("yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"):
        if size in hint:
            return size
    if depth_multiple is None or width_multiple is None:
        return "unknown"
    depth = float(depth_multiple)
    width = float(width_multiple)
    if depth <= 0.34:
        if width <= 0.26:
            return "yolov8n"
        if width <= 0.51:
            return "yolov8s"
        if width <= 0.76:
            return "yolov8m"
        if width <= 1.01:
            return "yolov8l"
        return "yolov8x"
    return f"custom(depth={depth}, width={width})"


def checkpoint_metadata(checkpoint: str | Path) -> dict[str, Any]:
    """Load a checkpoint and extract class / architecture metadata."""
    from ultralytics import YOLO

    checkpoint = Path(checkpoint)
    model = YOLO(str(checkpoint))
    names = _normalise_names(getattr(model, "names", None))
    model_yaml = getattr(getattr(model, "model", None), "yaml", {}) or {}
    args = getattr(getattr(model, "model", None), "args", {}) or {}
    imgsz = None
    if isinstance(args, dict):
        imgsz = args.get("imgsz")
        if isinstance(imgsz, (list, tuple)):
            imgsz = list(imgsz)
    metadata = {
        "checkpoint": str(checkpoint),
        "task": getattr(model, "task", None),
        "nc": len(names),
        "names": names,
        "depth_multiple": finite_or_none(model_yaml.get("depth_multiple")),
        "width_multiple": finite_or_none(model_yaml.get("width_multiple")),
        "channels": model_yaml.get("channels"),
        "imgsz": imgsz,
    }
    metadata["architecture"] = architecture_name(
        metadata["depth_multiple"], metadata["width_multiple"], checkpoint.name
    )
    return metadata


class YOLODetector:
    """A single YOLO model, loaded once and reused for many images."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str | int | None = "auto",
        imgsz: int = 960,
        confidence: float = 0.25,
        iou: float = 0.70,
        max_det: int = 300,
        classes: list[int] | None = None,
        half: bool = False,
        verbose: bool = False,
    ):
        from ultralytics import YOLO

        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"YOLO checkpoint not found: {self.checkpoint}")
        self.device = resolve_device(device)
        self.imgsz = int(imgsz)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.classes = classes
        self.half = bool(half) and self.device.startswith("cuda")
        self.verbose = bool(verbose)
        self.model = YOLO(str(self.checkpoint))
        self.names = _normalise_names(getattr(self.model, "names", None))
        self.nc = len(self.names)
        self.task = getattr(self.model, "task", "detect")

    def detect(self, image_bgr: np.ndarray) -> tuple[list[dict[str, Any]], float]:
        predict_kwargs: dict[str, Any] = {
            "source": image_bgr,
            "conf": self.confidence,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "device": self.device,
            "max_det": self.max_det,
            "classes": self.classes,
            "verbose": self.verbose,
        }
        if self.half:
            predict_kwargs["half"] = True
        start = time.perf_counter()
        results = self.model.predict(**predict_kwargs)
        elapsed = time.perf_counter() - start
        detections = extract_detections(results[0], self.names)
        return detections, elapsed

    def release(self) -> None:
        try:
            del self.model
        except AttributeError:
            pass
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
