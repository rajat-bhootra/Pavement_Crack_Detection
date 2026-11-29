"""Configuration loading and path resolution."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .utils import project_root, resolve_path

DEFAULT_SETTINGS: dict[str, Any] = {
    "paths": {
        "input_dir": "datasets/homographed",
        "output_dir": "crack_analysis/outputs",
        "model_dir": "runs/detect/runs/pavement",
        "sam_checkpoint": "models/mobile_sam.pt",
        "data_yaml": "datasets/new_ds_prepared/data.yaml",
        "calibration": "crack_analysis/config/calibration.yaml",
    },
    "detection": {
        "default_model": "yolov8n_bev_finetune-2",
        "comparison_models": [
            "yolov8n_bev_finetune-2",
            "yolov8n_bev_finetune",
            "yolov8n_960_crosscountry90",
            "yolov8n_960_multicountry",
            "yolov8n_hard_negative_v1",
            "yolov8n_960_india90",
        ],
        "confidence": 0.25,
        "iou": 0.70,
        "imgsz": 960,
        "max_det": 300,
        "device": "auto",
        "half": False,
        "classes": None,
    },
    "sam": {
        "model_type": "vit_t",
        "multimask_output": True,
        "mask_selection": {
            "min_area_px": 30,
            "max_area_fraction": 0.60,
            "box_padding_ratio": 0.05,
            "min_in_box_ratio": 0.40,
            "min_selection_score": 0.0,
            "weights": {
                "predicted_score": 1.0,
                "in_box": 1.0,
                "coverage": 1.0,
                "fragmentation": 0.75,
                "shape": 0.50,
            },
            "crack": {
                "preferred_coverage_min": 0.005,
                "preferred_coverage_max": 0.55,
                "min_coverage_of_box": 0.0005,
                "max_components": 8,
            },
            "alligator_crack": {
                "preferred_coverage_min": 0.02,
                "preferred_coverage_max": 0.75,
                "min_coverage_of_box": 0.005,
                "max_components": 20,
            },
            "pothole": {
                "preferred_coverage_min": 0.15,
                "preferred_coverage_max": 1.0,
                "min_coverage_of_box": 0.03,
                "max_components": 4,
            },
            "default": {
                "preferred_coverage_min": 0.01,
                "preferred_coverage_max": 0.75,
                "min_coverage_of_box": 0.001,
                "max_components": 8,
            },
        },
    },
    "measurement": {
        "min_component_area_px": 10,
        "width_percentile": 95,
        "trimmed_percentile": 5,
    },
    "comparison": {
        "sample_images_with_detections": 8,
        "sample_images_without_detections": 2,
        "confidence_bins": 20,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_settings(path: str | Path | None = None) -> dict[str, Any]:
    """Load settings YAML and merge it over the built-in defaults."""
    settings_path = resolve_path(path or "crack_analysis/config/settings.yaml")
    if settings_path is None or not settings_path.is_file():
        raise FileNotFoundError(f"Settings file not found: {settings_path}")
    with settings_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    settings = _deep_merge(DEFAULT_SETTINGS, loaded)
    settings["_settings_path"] = str(settings_path)
    settings["_project_root"] = str(project_root())
    return settings


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolved_paths(settings: dict[str, Any]) -> dict[str, Path]:
    """Resolve all path settings relative to the repository root."""
    raw = settings.get("paths", {})
    result: dict[str, Path] = {}
    for key, value in raw.items():
        resolved = resolve_path(value)
        if resolved is not None:
            result[key] = resolved
    return result
