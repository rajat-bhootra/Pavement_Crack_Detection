"""Small shared utilities: path handling, JSON, natural sorting."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def project_root() -> Path:
    """Return the repository root (two levels above ``crack_analysis/src``)."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path | None, base: Path | None = None) -> Path | None:
    """Resolve a possibly relative path against ``base`` / the repository root."""
    if path is None or str(path).strip() == "":
        return None
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return ((base or project_root()) / candidate).resolve()


def natural_key(value: str | Path) -> list[Any]:
    """Sort key that orders img2 before img10."""
    text = Path(value).name
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def list_images(directory: str | Path) -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(
        (
            item
            for item in directory.iterdir()
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=natural_key,
    )


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    try:
        if denominator == 0 or not math.isfinite(float(denominator)):
            return default
        value = float(numerator) / float(denominator)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def jsonable(value: Any) -> Any:
    """Recursively convert numpy / pathlib objects into JSON-serialisable values."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_json(path: str | Path, data: Any) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(data), handle, indent=2, ensure_ascii=False)
    return path


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def relative_to_project(path: str | Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(Path(path).resolve().relative_to(project_root()))
    except ValueError:
        return str(Path(path).resolve())


def finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def mean_or_none(values: Iterable[float]) -> float | None:
    values = [float(item) for item in values]
    return float(np.mean(values)) if values else None
