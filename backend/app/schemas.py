"""Pydantic request/response schemas for the public API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .config import DEFAULT_CONFIDENCE, DEFAULT_IMGSZ, DEFAULT_IOU


class Point(BaseModel):
    x: float
    y: float


class ManualHomographyRequest(BaseModel):
    points: list[Point] = Field(..., min_length=4, max_length=4)
    physical_width_m: float | None = Field(default=None, gt=0, le=1000)
    physical_length_m: float | None = Field(default=None, gt=0, le=10000)
    output_width: int | None = Field(default=None, ge=64, le=3000)
    output_height: int | None = Field(default=None, ge=64, le=3000)

    @field_validator("points")
    @classmethod
    def _four_points(cls, value: list[Point]) -> list[Point]:
        if len(value) != 4:
            raise ValueError("Exactly four points are required")
        return value


class AutomaticHomographyRequest(BaseModel):
    force: bool = Field(
        default=False,
        description="Generate a BEV even when automatic confidence is low.",
    )
    physical_width_m: float | None = Field(default=None, gt=0, le=1000)
    physical_length_m: float | None = Field(default=None, gt=0, le=10000)
    output_width: int | None = Field(default=None, ge=64, le=3000)
    output_height: int | None = Field(default=None, ge=64, le=3000)
    roi_top: float = Field(default=0.25, ge=0.05, le=0.60)
    contrast: int = Field(default=35, ge=5, le=150)
    s_max: int = Field(default=60, ge=0, le=255)
    v_min: int = Field(default=90, ge=0, le=255)
    dash_index: int = Field(default=2, ge=1, le=20)
    inset: float = Field(default=0.0, ge=0.0, le=0.25)
    max_asym: float = Field(default=1.8, ge=1.0, le=5.0)


class DetectionRequest(BaseModel):
    model: str | None = None
    confidence: float = Field(default=DEFAULT_CONFIDENCE, ge=0.0, le=1.0)
    iou: float = Field(default=DEFAULT_IOU, ge=0.0, le=1.0)
    imgsz: int = Field(default=DEFAULT_IMGSZ, ge=320, le=1920)
    classes: list[int] | None = None
    device: str | None = None


class SegmentationRequest(BaseModel):
    detection_ids: list[int] | None = None
    mask_selection: dict[str, Any] | None = None
    device: str | None = None


class FullAnalysisRequest(BaseModel):
    homography_method: Literal["manual", "automatic"] = "manual"
    points: list[Point] | None = None
    force_automatic: bool = False
    physical_width_m: float | None = Field(default=None, gt=0, le=1000)
    physical_length_m: float | None = Field(default=None, gt=0, le=10000)
    output_width: int | None = Field(default=None, ge=64, le=3000)
    output_height: int | None = Field(default=None, ge=64, le=3000)
    roi_top: float = Field(default=0.25, ge=0.05, le=0.60)
    contrast: int = Field(default=35, ge=5, le=150)
    s_max: int = Field(default=60, ge=0, le=255)
    v_min: int = Field(default=90, ge=0, le=255)
    dash_index: int = Field(default=2, ge=1, le=20)
    inset: float = Field(default=0.0, ge=0.0, le=0.25)
    max_asym: float = Field(default=1.8, ge=1.0, le=5.0)
    detection: DetectionRequest = Field(default_factory=DetectionRequest)
    segmentation: SegmentationRequest = Field(default_factory=SegmentationRequest)

    @field_validator("points")
    @classmethod
    def _points_if_manual(cls, value: list[Point] | None, info) -> list[Point] | None:
        if value is not None and len(value) != 4:
            raise ValueError("Exactly four points are required")
        return value


class ManualEnvelope(ManualHomographyRequest):
    analysis_id: str


class AutomaticEnvelope(AutomaticHomographyRequest):
    analysis_id: str


class DetectionEnvelope(DetectionRequest):
    analysis_id: str


class SegmentationEnvelope(SegmentationRequest):
    analysis_id: str


class AnalysisIdEnvelope(BaseModel):
    analysis_id: str


class FullEnvelope(FullAnalysisRequest):
    analysis_id: str


class SettingsUpdate(BaseModel):
    default_model: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    iou: float | None = Field(default=None, ge=0.0, le=1.0)
    imgsz: int | None = Field(default=None, ge=320, le=1920)
    device: str | None = None
    output_width: int | None = Field(default=None, ge=64, le=3000)
    output_height: int | None = Field(default=None, ge=64, le=3000)
    retention_days: int | None = Field(default=None, ge=0, le=3650)
