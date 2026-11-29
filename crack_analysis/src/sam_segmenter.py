"""MobileSAM loading, reusable image embeddings and box-prompt inference."""

from __future__ import annotations

import gc
import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .utils import resolve_path
from .yolo_detector import resolve_device


def clip_box_prompt(
    box: np.ndarray | list[float] | tuple[float, ...],
    width: int,
    height: int,
    min_size: float = 2.0,
) -> np.ndarray | None:
    """Clip an xyxy box to image bounds and return float32, or None if invalid."""
    values = np.asarray(box, dtype=np.float32).reshape(-1)
    if values.size != 4 or not np.all(np.isfinite(values)):
        return None
    x1, y1, x2, y2 = values.tolist()
    x1, x2 = sorted((float(x1), float(x2)))
    y1, y2 = sorted((float(y1), float(y2)))
    x1 = float(np.clip(x1, 0, max(0, width - 1)))
    x2 = float(np.clip(x2, 0, max(0, width - 1)))
    y1 = float(np.clip(y1, 0, max(0, height - 1)))
    y2 = float(np.clip(y2, 0, max(0, height - 1)))
    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None
    return np.asarray([x1, y1, x2, y2], dtype=np.float32)


def mask_to_binary(mask: np.ndarray) -> np.ndarray:
    """Convert a boolean/0-1 mask to an 8-bit 0/255 image."""
    return (np.asarray(mask).astype(bool).astype(np.uint8)) * 255


class MobileSAMSegmenter:
    """MobileSAM model loaded once and reused across images and detections."""

    def __init__(
        self,
        checkpoint: str | Path = "models/mobile_sam.pt",
        model_type: str = "vit_t",
        device: str | int | None = "auto",
        multimask_output: bool = True,
    ):
        checkpoint = resolve_path(checkpoint) or Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"MobileSAM checkpoint not found: {checkpoint}")
        self.checkpoint = checkpoint
        self.model_type = model_type
        self.device = resolve_device(device)
        self.multimask_output = bool(multimask_output)
        self._image_shape: tuple[int, int] | None = None

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=UserWarning)
            from mobile_sam import SamPredictor, sam_model_registry

        self._SamPredictor = SamPredictor
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
        sam.to(self.device)
        sam.eval()
        self.model = sam
        self.predictor = SamPredictor(sam)

    @property
    def image_shape(self) -> tuple[int, int]:
        if self._image_shape is None:
            raise RuntimeError("Call set_image before segmentation")
        return self._image_shape

    def set_image(self, image_bgr: np.ndarray) -> None:
        if image_bgr is None:
            raise ValueError("image_bgr is None")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self._image_shape = (int(image_bgr.shape[0]), int(image_bgr.shape[1]))
        self.predictor.set_image(image_rgb)

    def _predict_batched(
        self, boxes: np.ndarray, indices: list[int], out: list[dict[str, Any]]
    ) -> None:
        import torch

        height, width = self.image_shape
        torch_boxes = torch.as_tensor(boxes, dtype=torch.float32, device=self.device)
        transformed = self.predictor.transform.apply_boxes_torch(
            torch_boxes, (height, width)
        )
        with torch.inference_mode():
            masks, scores, _ = self.predictor.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=transformed,
                multimask_output=self.multimask_output,
            )
        masks_np = masks.detach().cpu().numpy().astype(bool)
        scores_np = scores.detach().cpu().numpy().astype(float)
        for batch_index, original_index in enumerate(indices):
            out[original_index] = {
                "masks": masks_np[batch_index],
                "scores": scores_np[batch_index],
                "box": boxes[batch_index].copy(),
                "error": None,
            }

    def _predict_one(
        self, box: np.ndarray, original_index: int, out: list[dict[str, Any]]
    ) -> None:
        masks, scores, _ = self.predictor.predict(
            box=box, multimask_output=self.multimask_output
        )
        out[original_index] = {
            "masks": np.asarray(masks, dtype=bool),
            "scores": np.asarray(scores, dtype=float),
            "box": box.copy(),
            "error": None,
        }

    def predict_boxes(
        self, boxes: list[np.ndarray | list[float] | tuple[float, ...]]
    ) -> list[dict[str, Any]]:
        """Run box prompts; returns one result dict per input box, in order."""
        height, width = self.image_shape
        results: list[dict[str, Any]] = [
            {"masks": np.zeros((0, height, width), dtype=bool), "scores": np.zeros(0), "box": None, "error": "not processed"}
            for _ in boxes
        ]
        valid_boxes: list[np.ndarray] = []
        valid_indices: list[int] = []
        for index, box in enumerate(boxes):
            clipped = clip_box_prompt(box, width, height)
            if clipped is None:
                results[index] = {
                    "masks": np.zeros((0, height, width), dtype=bool),
                    "scores": np.zeros(0),
                    "box": None,
                    "error": "invalid or degenerate box prompt",
                }
                continue
            valid_boxes.append(clipped)
            valid_indices.append(index)

        if not valid_boxes:
            return results

        box_array = np.stack(valid_boxes, axis=0).astype(np.float32)
        try:
            self._predict_batched(box_array, valid_indices, results)
        except Exception as batch_error:  # pragma: no cover - hardware dependent
            for batch_index, original_index in enumerate(valid_indices):
                try:
                    self._predict_one(box_array[batch_index], original_index, results)
                except Exception as error:
                    results[original_index] = {
                        "masks": np.zeros((0, height, width), dtype=bool),
                        "scores": np.zeros(0),
                        "box": box_array[batch_index].copy(),
                        "error": f"SAM box inference failed ({type(error).__name__}: {error}); batched error: {batch_error}",
                    }
        return results

    def segment_image(
        self,
        image_bgr: np.ndarray,
        boxes: list[np.ndarray | list[float] | tuple[float, ...]],
    ) -> tuple[list[dict[str, Any]], float]:
        start = time.perf_counter()
        self.set_image(image_bgr)
        results = self.predict_boxes(boxes)
        return results, time.perf_counter() - start

    def release(self) -> None:
        try:
            del self.predictor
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
