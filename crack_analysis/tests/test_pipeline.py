import copy
import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from crack_analysis.src.calibration import Calibration
from crack_analysis.src.config import load_settings
from crack_analysis.src.pipeline import run_pipeline


NAMES = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole",
}


def make_detection(detection_id, class_id, box, confidence=0.8):
    x1, y1, x2, y2 = [float(value) for value in box]
    return {
        "detection_id": detection_id,
        "class_id": class_id,
        "class_name": NAMES[class_id],
        "confidence": confidence,
        "box_xyxy": [x1, y1, x2, y2],
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "yolo_bbox_width_px": x2 - x1,
        "yolo_bbox_height_px": y2 - y1,
        "yolo_box_area_px": (x2 - x1) * (y2 - y1),
    }


class FakeDetector:
    device = "cpu"
    confidence = 0.25
    iou = 0.70
    imgsz = 960
    max_det = 300
    names = NAMES
    nc = 4

    def __init__(self, detections_per_call):
        self.detections_per_call = detections_per_call
        self.calls = 0

    def detect(self, image):
        detections = self.detections_per_call[self.calls]
        self.calls += 1
        return detections, 0.001

    def release(self):
        pass


class FakeSegmenter:
    checkpoint = Path("fake_mobile_sam.pt")
    device = "cpu"
    multimask_output = True

    def segment_image(self, image, boxes):
        height, width = image.shape[:2]
        results = []
        for box in boxes:
            x1, y1, x2, y2 = [int(round(float(value))) for value in box]
            masks = np.zeros((3, height, width), dtype=bool)
            huge = np.zeros((height, width), dtype=bool)
            huge[2 : height - 2, 2 : width - 2] = True
            masks[0] = huge
            cy = (y1 + y2) // 2
            masks[1, max(0, cy - 2) : min(height, cy + 2), max(0, x1 + 5) : min(width, x2 - 5)] = True
            masks[2, max(0, cy - 1) : min(height, cy + 1), max(0, x1 + 5) : min(width, x2 - 5)] = True
            results.append(
                {
                    "masks": masks,
                    "scores": np.array([0.99, 0.80, 0.60]),
                    "box": np.asarray(box, dtype=np.float32),
                    "error": None,
                }
            )
        return results, 0.01


def _write_image(path: Path, size=(160, 160)):
    image = np.full((size[1], size[0], 3), 100, dtype=np.uint8)
    cv2.line(image, (10, 10), (150, 150), (200, 200, 200), 2)
    cv2.imwrite(str(path), image)
    return path


@pytest.fixture
def settings():
    return copy.deepcopy(load_settings())


def test_full_pipeline_handles_no_detections_and_multiple_detections(tmp_path, settings):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image1 = _write_image(image_dir / "img1_bev.jpg")
    image2 = _write_image(image_dir / "img2_bev.jpg")
    output_dir = tmp_path / "outputs"

    detections = [
        [],
        [
            make_detection(1, 0, [20, 20, 110, 60], 0.9),
            make_detection(2, 3, [20, 80, 80, 120], 0.7),
        ],
    ]
    detector = FakeDetector(detections)
    result = run_pipeline(
        images=[image1, image2],
        detector=detector,
        output_dir=output_dir,
        mode="full",
        settings=settings,
        calibration=Calibration({}),
        segmenter=FakeSegmenter(),
        model_name="fake-model",
        checkpoint=Path("fake.pt"),
        device="cpu",
    )

    assert result["summary"]["total_images"] == 2
    assert result["summary"]["images_without_detections"] == 1
    assert result["summary"]["total_detections"] == 2
    assert result["summary"]["segmentation_successes"] == 2
    assert result["summary"]["segmentation_failures"] == 0

    image_records = {record["image_stem"]: record for record in result["image_records"]}
    assert image_records["img1_bev"]["no_detection"] is True
    assert image_records["img1_bev"]["sam_visualization"] == "sam/img1_bev_sam.jpg"
    assert (output_dir / "yolo" / "img1_bev_yolo.jpg").is_file()
    assert (output_dir / "sam" / "img1_bev_sam.jpg").is_file()

    assert image_records["img2_bev"]["detection_count"] == 2
    mask_files = sorted((output_dir / "masks" / "img2_bev").glob("*_mask.png"))
    overlay_files = sorted((output_dir / "masks" / "img2_bev").glob("*_overlay.jpg"))
    assert len(mask_files) == 2
    assert len(overlay_files) == 2
    assert (output_dir / "sam" / "img2_bev_sam.jpg").is_file()

    measurements_csv = output_dir / "measurements" / "measurements.csv"
    assert measurements_csv.is_file()
    with measurements_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(row["sam_status"] == "success" for row in rows)
    assert all(row["calibration_status"] == "not_calibrated" for row in rows)
    assert all(row["physical_area_m2"] == "" for row in rows)
    assert all(row["sam_mask_path"] for row in rows)
    assert any(row["class_name"] == "pothole" for row in rows)
    assert (output_dir / "measurements" / "measurements.json").is_file()
    assert (output_dir / "diagnostics" / "img2_bev.json").is_file()


def test_detect_mode_runs_yolo_only(tmp_path, settings):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image = _write_image(image_dir / "img1_bev.jpg")
    output_dir = tmp_path / "outputs"
    detector = FakeDetector(
        [[make_detection(1, 1, [20, 20, 100, 60], 0.8), make_detection(2, 3, [30, 80, 90, 130], 0.6)]]
    )

    result = run_pipeline(
        images=[image],
        detector=detector,
        output_dir=output_dir,
        mode="detect",
        settings=settings,
        calibration=Calibration({}),
        segmenter=None,
        model_name="fake-model",
        checkpoint=Path("fake.pt"),
        device="cpu",
    )

    assert result["summary"]["total_detections"] == 2
    assert result["summary"]["segmentation_attempted"] == 0
    assert result["measurement_rows"] == []
    assert (output_dir / "measurements" / "detections.csv").is_file()
    assert not (output_dir / "sam" / "img1_bev_sam.jpg").exists()
    with (output_dir / "measurements" / "detections.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(row["sam_status"] == "not_run" for row in rows)
