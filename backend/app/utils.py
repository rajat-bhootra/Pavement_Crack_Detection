"""Shared backend helpers: safe image IO, atomic JSON, response URLs."""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_image(path: str | Path) -> np.ndarray:
    """Read an image with OpenCV, supporting non-ASCII paths."""
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {path.name}")
    return image


def decode_image(data: bytes) -> np.ndarray:
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Uploaded file is not a valid image")
    return image


def write_image(path: str | Path, image: np.ndarray, jpeg_quality: int = 92) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".png"
    params: list[int] = []
    if suffix in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    success, buffer = cv2.imencode(suffix, image, params)
    if not success:
        raise ValueError(f"Could not encode image: {path.name}")
    buffer.tofile(str(path))
    return path


def write_json_atomic(path: str | Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def file_url(analysis_id: str, *parts: str) -> str:
    """Build a browser-facing URL under the static /files mount."""
    suffix = "/".join(str(part).strip("/") for part in parts)
    return f"/files/{analysis_id}/{suffix}"


def versioned_file_url(analysis_id: str, *parts: str) -> str:
    """Build a cache-busting URL for an artefact that may be overwritten."""
    return f"{file_url(analysis_id, *parts)}?v={time.time_ns()}"


def clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None
