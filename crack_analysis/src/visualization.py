"""OpenCV visualisations for YOLO detections, SAM masks and measurement audits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .utils import ensure_dir

CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 255),      # longitudinal_crack - red
    1: (255, 128, 0),    # transverse_crack - blue/cyan
    2: (0, 165, 255),    # alligator_crack - orange
    3: (255, 0, 255),    # pothole - magenta
}
NAME_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "longitudinal_crack": (0, 0, 255),
    "transverse_crack": (255, 128, 0),
    "alligator_crack": (0, 165, 255),
    "pothole": (255, 0, 255),
}
FALLBACK_COLORS = [
    (0, 255, 0),
    (255, 255, 0),
    (0, 255, 255),
    (128, 0, 255),
    (255, 0, 128),
]


def color_for(class_id: int | None, class_name: str | None = None) -> tuple[int, int, int]:
    if class_name in NAME_COLORS_BGR:
        return NAME_COLORS_BGR[class_name]
    if class_id is not None and int(class_id) in CLASS_COLORS_BGR:
        return CLASS_COLORS_BGR[int(class_id)]
    index = abs(hash(str(class_name or class_id))) % len(FALLBACK_COLORS)
    return FALLBACK_COLORS[index]


def _font_scale(image: np.ndarray) -> float:
    return float(np.clip(max(image.shape[:2]) / 1300.0, 0.45, 1.25))


def _draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    font_scale: float | None = None,
) -> None:
    scale = font_scale if font_scale is not None else _font_scale(image)
    thickness = max(1, int(round(scale * 2)))
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    height, width = image.shape[:2]
    x = int(np.clip(x, 0, max(0, width - text_width - 8)))
    top = int(np.clip(y - text_height - baseline - 6, 0, height - text_height - baseline - 2))
    bottom = top + text_height + baseline + 6
    right = min(width, x + text_width + 8)
    cv2.rectangle(image, (x, top), (right, bottom), color, -1)
    luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    text_color = (0, 0, 0) if luminance > 150 else (255, 255, 255)
    cv2.putText(
        image,
        text,
        (x + 4, top + text_height + 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def _dashed_rectangle(
    image: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash: int = 12,
) -> None:
    x1, y1 = start
    x2, y2 = end
    for x in range(x1, x2, dash * 2):
        cv2.line(image, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(image, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(image, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(image, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def _center_message(
    image: np.ndarray, text: str, color: tuple[int, int, int] = (0, 200, 0)
) -> None:
    scale = max(0.8, _font_scale(image))
    thickness = max(2, int(round(scale * 2)))
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    height, width = image.shape[:2]
    x = max(10, (width - text_width) // 2)
    y = max(text_height + 14, (height + text_height) // 2)
    cv2.rectangle(
        image,
        (x - 10, y - text_height - 10),
        (min(width - 2, x + text_width + 10), min(height - 2, y + baseline + 8)),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def draw_yolo_detections(
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    no_detection_text: str = "No damage detected",
    banner: str | None = None,
) -> np.ndarray:
    canvas = image_bgr.copy()
    if banner:
        _draw_label(canvas, banner, 10, 35, (40, 40, 40), font_scale=max(0.55, _font_scale(canvas) * 0.8))
    if not detections:
        _center_message(canvas, no_detection_text)
        return canvas

    scale = _font_scale(canvas)
    thickness = max(1, int(round(scale * 1.8)))
    for detection in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in detection["box_xyxy"]]
        class_name = detection.get("class_name", "damage")
        class_id = detection.get("class_id")
        color = color_for(class_id, class_name)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = (
            f"#{detection.get('detection_id', '?')} {class_name} "
            f"{float(detection.get('confidence', 0.0)):.3f}"
        )
        _draw_label(canvas, label, x1, max(y1, 30), color, font_scale=scale)
    return canvas


def _overlay_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 0.48,
    draw_contour: bool = True,
) -> None:
    selected = np.asarray(mask).astype(bool)
    if not np.any(selected):
        return
    tint = np.zeros_like(canvas)
    tint[:] = color
    blended = cv2.addWeighted(canvas, 1.0 - alpha, tint, alpha, 0)
    canvas[selected] = blended[selected]
    if draw_contour:
        contours, _ = cv2.findContours(
            selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, color, max(1, int(round(_font_scale(canvas)))))


def draw_single_mask_overlay(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    box: np.ndarray | list[float] | tuple[float, ...],
    class_id: int | None,
    class_name: str,
    detection_id: int | None = None,
    selection_score: float | None = None,
) -> np.ndarray:
    canvas = image_bgr.copy()
    color = color_for(class_id, class_name)
    _overlay_mask(canvas, mask, color)
    x1, y1, x2, y2 = [int(round(float(value))) for value in box]
    cv2.rectangle(
        canvas, (x1, y1), (x2, y2), color, max(1, int(round(_font_scale(canvas) * 1.8)))
    )
    label = f"#{detection_id} {class_name}" if detection_id is not None else class_name
    if selection_score is not None:
        label += f" sel={selection_score:.3f}"
    _draw_label(canvas, label, x1, max(y1, 30), color)
    return canvas


def draw_sam_combined(
    image_bgr: np.ndarray,
    items: list[dict[str, Any]],
    no_detection_text: str = "No damage detected",
    no_mask_text: str = "YOLO detection(s) present; no SAM mask accepted",
    banner: str | None = None,
) -> np.ndarray:
    """Draw every accepted mask and label, plus boxes for failed segmentation."""
    canvas = image_bgr.copy()
    if banner:
        _draw_label(canvas, banner, 10, 35, (40, 40, 40), font_scale=max(0.55, _font_scale(canvas) * 0.8))
    if not items:
        _center_message(canvas, no_detection_text)
        return canvas

    scale = _font_scale(canvas)
    thickness = max(1, int(round(scale * 1.8)))
    accepted = 0
    for item in items:
        class_name = item.get("class_name", "damage")
        class_id = item.get("class_id")
        color = color_for(class_id, class_name)
        mask = item.get("mask")
        success = mask is not None and bool(np.any(mask))
        if success:
            accepted += 1
            _overlay_mask(canvas, mask, color)
        x1, y1, x2, y2 = [int(round(float(value))) for value in item["box_xyxy"]]
        if success:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        else:
            _dashed_rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = f"#{item.get('detection_id', '?')} {class_name} {float(item.get('confidence', 0.0)):.2f}"
        if success:
            score = item.get("selection_score")
            if score is not None:
                label += f" sel={float(score):.2f}"
        else:
            label += " | seg failed"
        _draw_label(canvas, label, x1, max(y1, 30), color, font_scale=scale)

    if accepted == 0:
        _center_message(canvas, no_mask_text, color=(0, 180, 255))
    return canvas


def draw_measurement_audit(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    skeleton: np.ndarray | None,
    box: np.ndarray | list[float] | tuple[float, ...],
    label: str,
) -> np.ndarray:
    canvas = image_bgr.copy()
    _overlay_mask(canvas, mask, (0, 200, 0), alpha=0.42, draw_contour=True)
    if skeleton is not None and np.any(skeleton):
        canvas[np.asarray(skeleton).astype(bool)] = (0, 0, 255)
    x1, y1, x2, y2 = [int(round(float(value))) for value in box]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
    _draw_label(canvas, label, x1, max(y1, 30), (40, 40, 40))
    return canvas


def save_image(path: str | Path, image: np.ndarray, jpeg_quality: int = 92) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    else:
        cv2.imwrite(str(path), image)
    return path
