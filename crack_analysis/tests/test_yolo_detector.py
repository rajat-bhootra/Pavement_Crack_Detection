from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from crack_analysis.src.utils import project_root
from crack_analysis.src.yolo_detector import (
    YOLODetector,
    checkpoint_metadata,
    extract_detections,
    resolve_device,
)


DEFAULT_CHECKPOINT = (
    project_root()
    / "runs"
    / "detect"
    / "runs"
    / "pavement"
    / "yolov8n_bev_finetune-2"
    / "weights"
    / "best.pt"
)
EXPECTED_NAMES = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole",
}


def test_resolve_device_auto_and_cpu():
    assert resolve_device("auto") in {"cpu", "cuda:0"}
    assert resolve_device("cpu") == "cpu"


def test_extract_detections_from_fake_result():
    boxes = SimpleNamespace(
        xyxy=torch.tensor([[10.0, 20.0, 110.0, 70.0], [0.0, 0.0, 5.0, 5.0]]),
        conf=torch.tensor([0.9, 0.4]),
        cls=torch.tensor([0, 3]),
    )
    result = SimpleNamespace(boxes=boxes)
    detections = extract_detections(result, EXPECTED_NAMES)

    assert len(detections) == 2
    first = detections[0]
    assert first["class_id"] == 0
    assert first["class_name"] == "longitudinal_crack"
    assert first["yolo_bbox_width_px"] == 100.0
    assert first["yolo_bbox_height_px"] == 50.0
    assert first["box_xyxy"] == [10.0, 20.0, 110.0, 70.0]
    assert detections[1]["class_name"] == "pothole"


def test_extract_detections_handles_no_boxes():
    result = SimpleNamespace(boxes=[])
    assert extract_detections(result, EXPECTED_NAMES) == []


@pytest.mark.skipif(not DEFAULT_CHECKPOINT.is_file(), reason="Default checkpoint missing")
def test_default_checkpoint_loads_and_class_mapping_matches_yaml():
    metadata = checkpoint_metadata(DEFAULT_CHECKPOINT)
    assert metadata["nc"] == 4
    assert metadata["names"] == EXPECTED_NAMES
    assert metadata["architecture"] == "yolov8n"
    assert metadata["task"] == "detect"

    data_yaml = project_root() / "datasets" / "new_ds_prepared" / "data.yaml"
    if data_yaml.is_file():
        with data_yaml.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        yaml_names = {int(key): value for key, value in config["names"].items()}
        assert yaml_names == EXPECTED_NAMES


@pytest.mark.skipif(not DEFAULT_CHECKPOINT.is_file(), reason="Default checkpoint missing")
def test_yolo_detector_constructor_loads_checkpoint():
    detector = YOLODetector(DEFAULT_CHECKPOINT, device="cpu", imgsz=320)
    try:
        assert detector.nc == 4
        assert detector.names == EXPECTED_NAMES
        assert detector.device == "cpu"
        assert detector.checkpoint.is_file()
    finally:
        detector.release()
