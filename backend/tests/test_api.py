import cv2
import numpy as np
import pytest

from backend.app.services import analysis_service as analysis_module


def _fake_detection():
    return {
        "detection_id": 1,
        "class_id": 1,
        "class_name": "transverse_crack",
        "confidence": 0.82,
        "box_xyxy": [100.0, 200.0, 400.0, 240.0],
        "x1": 100.0,
        "y1": 200.0,
        "x2": 400.0,
        "y2": 240.0,
        "yolo_bbox_width_px": 300.0,
        "yolo_bbox_height_px": 40.0,
        "yolo_box_area_px": 12000.0,
    }


def _fake_detect_result(**kwargs):
    return {
        "detections": [_fake_detection()],
        "inference_time_s": 0.01,
        "model": kwargs.get("model_id"),
        "model_id": kwargs.get("model_id"),
        "device": "cpu",
        "device_description": "cpu",
        "class_names": {0: "longitudinal_crack", 1: "transverse_crack"},
        "num_classes": 4,
        "confidence": kwargs.get("confidence"),
        "iou": kwargs.get("iou"),
        "imgsz": kwargs.get("imgsz"),
    }


def _fake_no_detection(**kwargs):
    result = _fake_detect_result(**kwargs)
    result["detections"] = []
    return result


def _fake_sam_segment(image, detections, selection_config=None, device=None):
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[210:232, 110:390] = True
    items = []
    for detection in detections:
        items.append(
            {
                **detection,
                "status": "success",
                "reason": None,
                "mask": mask,
                "predicted_score": 0.91,
                "selection_score": 0.84,
                "selected_index": 0,
                "candidate_count": 3,
                "candidates": [],
            }
        )
    return {
        "items": items,
        "sam_time_s": 0.02,
        "device": "cpu",
        "device_description": "cpu",
        "checkpoint": "mobile_sam.pt",
        "multimask_output": True,
    }


def _manual_corners(width, height):
    return [
        {"x": 5, "y": 5},
        {"x": width - 6, "y": 5},
        {"x": width - 6, "y": height - 6},
        {"x": 5, "y": height - 6},
    ]


def test_health_reports_device_and_models(client, monkeypatch):
    from backend.app.api import routes

    monkeypatch.setattr(
        routes,
        "device_status",
        lambda: {"cuda_available": False, "loaded_yolo_models": []},
    )
    monkeypatch.setattr(routes, "sam_status", lambda: {"checkpoint_present": False})
    monkeypatch.setattr(
        routes.model_manager,
        "available_models",
        lambda: [{"has_checkpoint": True}],
    )

    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "cuda_available" in body["device"]
    assert body["models"]["count"] >= 1


def test_upload_rejects_unsupported_extension(client):
    response = client.post(
        "/api/upload", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file_type"


def test_upload_rejects_invalid_image_bytes(client):
    response = client.post(
        "/api/upload", files={"file": ("fake.jpg", b"not an image", "image/jpeg")}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_upload_returns_metadata_and_original_url(client, tiny_jpeg):
    response = client.post(
        "/api/upload", files={"file": ("road.jpg", tiny_jpeg, "image/jpeg")}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["image_width"] == 160
    assert body["image_height"] == 120
    assert body["original_url"].endswith("original.jpg")
    assert body["status"] == "uploaded"


def test_missing_analysis_returns_404(client):
    response = client.get("/api/analysis/not-a-real-id")
    assert response.status_code == 404


def test_detection_requires_bev(client, uploaded_analysis):
    analysis_id = uploaded_analysis["analysis_id"]
    response = client.post(
        f"/api/analysis/{analysis_id}/detection", json={"confidence": 0.25}
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "bev_missing"


def test_invalid_manual_quadrilateral_returns_details(client, uploaded_analysis):
    analysis_id = uploaded_analysis["analysis_id"]
    response = client.post(
        f"/api/analysis/{analysis_id}/homography/manual",
        json={
            "points": [
                {"x": 5, "y": 5},
                {"x": 100, "y": 100},
                {"x": 100, "y": 5},
                {"x": 5, "y": 100},
            ]
        },
    )
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "invalid_quadrilateral"
    assert body["error"]["details"]["errors"]


def test_manual_homography_generates_bev(client, uploaded_analysis):
    analysis_id = uploaded_analysis["analysis_id"]
    response = client.post(
        f"/api/analysis/{analysis_id}/homography/manual",
        json={
            "points": _manual_corners(160, 120),
            "physical_width_m": 3.0,
            "physical_length_m": 4.0,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success"
    assert body["bev_url"].split("?", 1)[0].endswith("bev.png")
    assert body["calibration_status"] == "calibrated"
    assert body["bev_height"] > body["bev_width"]


def test_full_flow_with_fakes(client, uploaded_analysis, monkeypatch):
    analysis_id = uploaded_analysis["analysis_id"]
    monkeypatch.setattr(
        analysis_module.model_manager, "detect", _fake_detect_result
    )
    monkeypatch.setattr(
        analysis_module.sam_manager, "segment", _fake_sam_segment
    )

    homography = client.post(
        f"/api/analysis/{analysis_id}/homography/manual",
        json={"points": _manual_corners(160, 120), "physical_width_m": 3.0},
    )
    assert homography.status_code == 200

    detection = client.post(
        f"/api/analysis/{analysis_id}/detection", json={"confidence": 0.25}
    )
    assert detection.status_code == 200
    assert detection.json()["detection"]["count"] == 1

    segmentation = client.post(
        f"/api/analysis/{analysis_id}/segmentation", json={}
    )
    assert segmentation.status_code == 200, segmentation.text
    body = segmentation.json()["segmentation"]
    assert body["successes"] == 1
    assert body["items"][0]["mask_url"]
    assert body["items"][0]["measurement"]["mask_area_px"] > 0

    results = client.get(f"/api/analysis/{analysis_id}/results")
    assert results.status_code == 200
    summary = results.json()["summary"]
    assert summary["detection_count"] == 1
    assert summary["segmentation_successes"] == 1

    report = client.get(f"/api/analysis/{analysis_id}/report/csv")
    assert report.status_code == 200
    assert "text/csv" in report.headers["content-type"]
    assert "detection_id" in report.text


def test_no_detection_flow_skips_segmentation(client, uploaded_analysis, monkeypatch):
    analysis_id = uploaded_analysis["analysis_id"]
    monkeypatch.setattr(
        analysis_module.model_manager, "detect", _fake_no_detection
    )
    client.post(
        f"/api/analysis/{analysis_id}/homography/manual",
        json={"points": _manual_corners(160, 120)},
    )
    detection = client.post(
        f"/api/analysis/{analysis_id}/detection", json={"confidence": 0.9}
    )
    assert detection.status_code == 200
    assert detection.json()["detection"]["count"] == 0

    results = client.get(f"/api/analysis/{analysis_id}/results")
    assert results.status_code == 200
    summary = results.json()["summary"]
    assert summary["detection_count"] == 0
    assert summary["segmentation_attempted"] == 0


def test_segmentation_without_detections_returns_409(client, uploaded_analysis):
    analysis_id = uploaded_analysis["analysis_id"]
    response = client.post(f"/api/analysis/{analysis_id}/segmentation", json={})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "no_detections"


def test_spec_style_manual_endpoint(client, uploaded_analysis):
    analysis_id = uploaded_analysis["analysis_id"]
    response = client.post(
        "/api/homography/manual",
        json={
            "analysis_id": analysis_id,
            "points": _manual_corners(160, 120),
        },
    )
    assert response.status_code == 200
    assert response.json()["bev_url"]


def test_settings_update(client):
    response = client.post("/api/settings", json={"confidence": 0.33})
    assert response.status_code == 200
    assert response.json()["settings"]["confidence"] == 0.33
    client.post("/api/settings", json={"confidence": 0.25})
