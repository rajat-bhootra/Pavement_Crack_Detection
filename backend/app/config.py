"""Application configuration for the pavement crack analysis backend.

All paths are resolved against the repository root. Nothing here exposes an
absolute filesystem path to API clients; clients only receive analysis IDs and
``/files/...`` URLs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from crack_analysis.src.config import load_settings
from crack_analysis.src.utils import project_root

REPO_ROOT = project_root()
BACKEND_ROOT = REPO_ROOT / "backend"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = int(os.environ.get("PAVEMENT_MAX_UPLOAD_MB", "25")) * 1024 * 1024

DATA_ROOT = Path(os.environ.get("PAVEMENT_DATA_DIR", BACKEND_ROOT / "data"))
if not DATA_ROOT.is_absolute():
    DATA_ROOT = REPO_ROOT / DATA_ROOT
ANALYSES_ROOT = DATA_ROOT / "analyses"

MODEL_DIR = Path(os.environ.get("PAVEMENT_MODEL_DIR", REPO_ROOT / "runs" / "detect" / "runs" / "pavement"))
if not MODEL_DIR.is_absolute():
    MODEL_DIR = REPO_ROOT / MODEL_DIR
SAM_CHECKPOINT = Path(os.environ.get("PAVEMENT_SAM_CHECKPOINT", REPO_ROOT / "models" / "mobile_sam.pt"))
if not SAM_CHECKPOINT.is_absolute():
    SAM_CHECKPOINT = REPO_ROOT / SAM_CHECKPOINT
DATA_YAML = Path(os.environ.get("PAVEMENT_DATA_YAML", REPO_ROOT / "datasets" / "new_ds_prepared" / "data.yaml"))
if not DATA_YAML.is_absolute():
    DATA_YAML = REPO_ROOT / DATA_YAML

DEFAULT_MODEL = os.environ.get("PAVEMENT_DEFAULT_MODEL", "yolov8n_960_crosscountry90_rigidmix-ft")
DEFAULT_CONFIDENCE = float(os.environ.get("PAVEMENT_DEFAULT_CONFIDENCE", "0.25"))
DEFAULT_IOU = float(os.environ.get("PAVEMENT_DEFAULT_IOU", "0.7"))
DEFAULT_IMGSZ = int(os.environ.get("PAVEMENT_DEFAULT_IMGSZ", "960"))
DEFAULT_DEVICE = os.environ.get("PAVEMENT_DEVICE", "auto")
DEFAULT_OUTPUT_WIDTH = 1000
DEFAULT_OUTPUT_HEIGHT = 1000
MAX_OUTPUT_DIMENSION = 3000
MIN_QUADRILATERAL_AREA_RATIO = 0.01
AUTOMATIC_CONFIDENCE_THRESHOLD = 0.55

RETENTION_DAYS = int(os.environ.get("PAVEMENT_RETENTION_DAYS", "30"))
PUBLIC_DEMO_MODE = os.environ.get("PAVEMENT_PUBLIC_DEMO", "").lower() in {"1", "true", "yes"}
CORS_ORIGINS = [o.strip() for o in os.environ.get("PAVEMENT_CORS_ORIGINS", "").split(",") if o.strip()]

# Reuse the proven crack_analysis settings (mask selection, measurement).
_crack_settings: dict[str, Any] | None = None


def crack_settings() -> dict[str, Any]:
    """Load and cache the crack_analysis settings used for SAM + measurement."""
    global _crack_settings
    if _crack_settings is None:
        _crack_settings = load_settings()
    return _crack_settings


def mask_selection_config() -> dict[str, Any]:
    return dict(crack_settings().get("sam", {}))


def measurement_config() -> dict[str, Any]:
    return dict(crack_settings().get("measurement", {}))


@dataclass
class RuntimeSettings:
    default_model: str = DEFAULT_MODEL
    confidence: float = DEFAULT_CONFIDENCE
    iou: float = DEFAULT_IOU
    imgsz: int = DEFAULT_IMGSZ
    device: str = DEFAULT_DEVICE
    output_width: int = DEFAULT_OUTPUT_WIDTH
    output_height: int = DEFAULT_OUTPUT_HEIGHT
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    retention_days: int = RETENTION_DAYS
    public_demo_mode: bool = PUBLIC_DEMO_MODE
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_model": self.default_model,
            "confidence": self.confidence,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "device": self.device,
            "output_width": self.output_width,
            "output_height": self.output_height,
            "max_upload_bytes": self.max_upload_bytes,
            "retention_days": self.retention_days,
            "public_demo_mode": self.public_demo_mode,
        }


runtime = RuntimeSettings()
SETTINGS_FILE = DATA_ROOT / "settings.json"


def load_runtime_settings() -> RuntimeSettings:
    """Load persisted user settings over the defaults, if present."""
    if SETTINGS_FILE.is_file():
        try:
            import json

            with SETTINGS_FILE.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            for key in (
                "default_model",
                "confidence",
                "iou",
                "imgsz",
                "device",
                "output_width",
                "output_height",
                "retention_days",
            ):
                if key in data and data[key] is not None:
                    setattr(runtime, key, data[key])
        except (OSError, ValueError):
            pass
    return runtime


def save_runtime_settings() -> None:
    import json

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    with SETTINGS_FILE.open("w", encoding="utf-8") as handle:
        json.dump(runtime.to_dict(), handle, indent=2)


def ensure_directories() -> None:
    ANALYSES_ROOT.mkdir(parents=True, exist_ok=True)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
