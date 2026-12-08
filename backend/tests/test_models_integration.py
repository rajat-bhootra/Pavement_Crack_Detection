import importlib.util

import numpy as np
import pytest

from backend.app.config import DEFAULT_MODEL, MODEL_DIR, SAM_CHECKPOINT
from backend.app.services.sam_service import sam_manager, sam_status
from backend.app.services.yolo_service import model_manager

MODEL_INTEGRATION_READY = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("ultralytics") is not None
    and importlib.util.find_spec("mobile_sam") is not None
    and SAM_CHECKPOINT.is_file()
    and MODEL_DIR.is_dir()
    and any(MODEL_DIR.rglob("*.pt"))
)
pytestmark = pytest.mark.skipif(
    not MODEL_INTEGRATION_READY,
    reason="real-model integration tests require installed model dependencies and checkpoints",
)


def test_available_models_show_fine_tuned_checkpoints_with_legacy_names():
    models = {model["id"]: model for model in model_manager.available_models()}
    assert DEFAULT_MODEL in models
    assert models[DEFAULT_MODEL]["name"] == DEFAULT_MODEL.removesuffix("_rigidmix-ft")
    assert models[DEFAULT_MODEL]["has_checkpoint"] is True
    assert "yolov8n_bev_finetune-2_rigidmix-ft" in models
    assert models["yolov8n_bev_finetune-2_rigidmix-ft"]["name"] == "yolov8n_bev_finetune-2"
    assert "yolov8n_bev_finetune-2" not in models


def test_available_models_hide_removed_models():
    models = {model["id"] for model in model_manager.available_models()}
    assert "yolov8s_960_rigidmix-ft" not in models
    assert "yolov8n_hard_negative_v1_rigidmix-ft" not in models
    assert "yolov8n_baseline-2_rigidmix-ft" not in models


def test_checkpoint_metadata_has_expected_classes():
    info = model_manager.model_info("yolov8n_bev_finetune-2")
    names = list(info["class_names"].values())
    assert info["num_classes"] == 4
    assert names == [
        "longitudinal_crack",
        "transverse_crack",
        "alligator_crack",
        "pothole",
    ]


def test_real_yolo_detection_output(bev_image):
    result = model_manager.detect(
        "yolov8n_bev_finetune-2",
        bev_image,
        confidence=0.25,
        iou=0.70,
        imgsz=640,
        device="cpu",
    )
    assert result["device"] == "cpu"
    assert result["detections"], "Expected pothole detections on img13_bev"
    detection = result["detections"][0]
    for key in (
        "detection_id",
        "class_id",
        "class_name",
        "confidence",
        "box_xyxy",
        "yolo_bbox_width_px",
        "yolo_bbox_height_px",
    ):
        assert key in detection
    assert detection["yolo_bbox_width_px"] > 0
    assert 0.0 <= detection["confidence"] <= 1.0


def test_real_mobilesam_box_prompt(bev_image):
    assert sam_status()["checkpoint_present"] is True
    detection_result = model_manager.detect(
        "yolov8n_bev_finetune-2",
        bev_image,
        confidence=0.25,
        iou=0.70,
        imgsz=640,
        device="cpu",
    )
    detections = detection_result["detections"][:1]
    assert detections

    result = sam_manager.segment(bev_image, detections, device="cpu")
    assert result["checkpoint"] == "mobile_sam.pt"
    assert len(result["items"]) == 1
    item = result["items"][0]
    assert item["candidate_count"] >= 1
    assert item["status"] in {"success", "failed"}
    if item["status"] == "success":
        assert item["mask"] is not None
        assert item["mask"].shape == bev_image.shape[:2]
        assert item["mask"].dtype == bool
        assert item["mask"].sum() > 0
    else:
        assert item["reason"]
