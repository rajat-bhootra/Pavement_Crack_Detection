"""HTTP API routes. Computer-vision logic lives in ``app.services``."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import FileResponse

from ..config import runtime, save_runtime_settings
from ..errors import ServiceError
from ..schemas import (
    AnalysisIdEnvelope,
    AutomaticEnvelope,
    AutomaticHomographyRequest,
    DetectionEnvelope,
    DetectionRequest,
    FullAnalysisRequest,
    FullEnvelope,
    ManualEnvelope,
    ManualHomographyRequest,
    SegmentationEnvelope,
    SegmentationRequest,
    SettingsUpdate,
)
from ..services.analysis_service import analysis_service
from ..services.sam_service import sam_status
from ..services.yolo_service import device_status, model_manager
from ..storage import store

router = APIRouter(prefix="/api")


@router.get("/health")
def health() -> dict:
    device = device_status()
    sam = sam_status()
    models = model_manager.available_models()
    return {
        "status": "ok",
        "application": "Pavement AI — Crack Detection & Measurement",
        "device": device,
        "sam": sam,
        "models": {
            "count": len(models),
            "available": sum(1 for model in models if model["has_checkpoint"]),
            "default": runtime.default_model,
        },
        "loaded_yolo_models": device["loaded_yolo_models"],
        "settings": runtime.to_dict(),
    }


@router.get("/models")
def list_models() -> dict:
    return {"models": model_manager.available_models(), "default": runtime.default_model}


@router.get("/models/{model_id}")
def model_info(model_id: str) -> dict:
    return model_manager.model_info(model_id)


@router.get("/settings")
def get_settings() -> dict:
    return {
        "settings": runtime.to_dict(),
        "device": device_status(),
        "sam": sam_status(),
        "models": model_manager.available_models(),
    }


@router.post("/settings")
def update_settings(update: SettingsUpdate) -> dict:
    for key, value in update.model_dump(exclude_none=True).items():
        setattr(runtime, key, value)
    save_runtime_settings()
    return {"settings": runtime.to_dict()}


@router.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    record = analysis_service.upload(file.filename or "upload", data)
    return record


@router.get("/analyses")
def list_analyses() -> dict:
    return {"analyses": analysis_service.list()}


@router.get("/analysis/{analysis_id}")
def get_analysis(analysis_id: str) -> dict:
    return analysis_service.get(analysis_id)


@router.delete("/analysis/{analysis_id}")
def delete_analysis(analysis_id: str) -> dict:
    analysis_service.delete(analysis_id)
    return {"deleted": True, "analysis_id": analysis_id}


@router.get("/analysis/{analysis_id}/results")
def get_results(analysis_id: str) -> dict:
    return analysis_service.get_results(analysis_id)


@router.get("/analysis/{analysis_id}/report/{report_format}")
def download_report(analysis_id: str, report_format: str) -> FileResponse:
    if report_format not in {"csv", "json"}:
        raise ServiceError("Report format must be csv or json", 400, "invalid_format")
    filename = "measurements.csv" if report_format == "csv" else "results.json"
    path = store.path(analysis_id, "results", filename)
    if not path.is_file():
        raise ServiceError(
            "Report has not been generated yet. Run the results step first.",
            404,
            "report_missing",
        )
    media = "text/csv" if report_format == "csv" else "application/json"
    return FileResponse(path, media_type=media, filename=f"pavement_{analysis_id[:8]}_{filename}")


# --------------------------------------------------------------- path-based steps
@router.post("/analysis/{analysis_id}/homography/automatic")
def automatic_for_analysis(analysis_id: str, request: AutomaticHomographyRequest) -> dict:
    return analysis_service.automatic_homography(analysis_id, request)


@router.post("/analysis/{analysis_id}/homography/manual")
def manual_for_analysis(analysis_id: str, request: ManualHomographyRequest) -> dict:
    return analysis_service.manual_homography(analysis_id, request)


@router.post("/analysis/{analysis_id}/detection")
def detect_for_analysis(analysis_id: str, request: DetectionRequest) -> dict:
    return analysis_service.detect(analysis_id, request)


@router.post("/analysis/{analysis_id}/segmentation")
def segment_for_analysis(analysis_id: str, request: SegmentationRequest) -> dict:
    return analysis_service.segment(analysis_id, request)


@router.post("/analysis/{analysis_id}/measurement")
def measurement_for_analysis(analysis_id: str) -> dict:
    return analysis_service.build_results(analysis_id)


@router.post("/analysis/{analysis_id}/run")
def run_for_analysis(analysis_id: str, request: FullAnalysisRequest) -> dict:
    return analysis_service.run_full(analysis_id, request)


# ------------------------------------------------------------ spec-style aliases
@router.post("/homography/automatic")
def automatic_alias(request: AutomaticEnvelope) -> dict:
    payload = request.model_dump(exclude={"analysis_id"})
    return analysis_service.automatic_homography(
        request.analysis_id, AutomaticHomographyRequest(**payload)
    )


@router.post("/homography/manual")
def manual_alias(request: ManualEnvelope) -> dict:
    payload = request.model_dump(exclude={"analysis_id"})
    return analysis_service.manual_homography(
        request.analysis_id, ManualHomographyRequest(**payload)
    )


@router.post("/detection")
def detection_alias(request: DetectionEnvelope) -> dict:
    payload = request.model_dump(exclude={"analysis_id"})
    return analysis_service.detect(request.analysis_id, DetectionRequest(**payload))


@router.post("/segmentation")
def segmentation_alias(request: SegmentationEnvelope) -> dict:
    payload = request.model_dump(exclude={"analysis_id"})
    return analysis_service.segment(
        request.analysis_id, SegmentationRequest(**payload)
    )


@router.post("/measurement")
def measurement_alias(request: AnalysisIdEnvelope) -> dict:
    return analysis_service.build_results(request.analysis_id)


@router.post("/analysis")
def full_alias(request: FullEnvelope) -> dict:
    payload = request.model_dump(exclude={"analysis_id"})
    return analysis_service.run_full(request.analysis_id, FullAnalysisRequest(**payload))
