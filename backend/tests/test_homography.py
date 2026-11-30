import cv2
import numpy as np
import pytest

from backend.app.services.homography_service import (
    automatic_homography,
    compute_bev,
    validate_manual_points,
)
from backend.app.utils import versioned_file_url


def test_valid_manual_points():
    result = validate_manual_points(
        [[10, 10], [110, 10], [110, 110], [10, 110]], 200, 200
    )
    assert result["valid"] is True
    assert result["area_px"] == pytest.approx(10000.0)


def test_point_outside_image_is_rejected():
    result = validate_manual_points(
        [[-5, 10], [110, 10], [110, 110], [10, 110]], 200, 200
    )
    assert result["valid"] is False
    assert any("outside" in error for error in result["errors"])


def test_non_convex_quadrilateral_is_rejected():
    result = validate_manual_points(
        [[10, 10], [110, 110], [110, 10], [10, 110]], 200, 200
    )
    assert result["valid"] is False
    assert any("convex" in error for error in result["errors"])


def test_wrong_ordering_is_rejected():
    result = validate_manual_points(
        [[110, 10], [10, 10], [10, 110], [110, 110]], 200, 200
    )
    assert result["valid"] is False
    assert any("order" in error for error in result["errors"])


def test_tiny_region_is_rejected():
    result = validate_manual_points(
        [[10, 10], [15, 10], [15, 15], [10, 15]], 200, 200
    )
    assert result["valid"] is False
    assert any("too small" in error for error in result["errors"])


def test_manual_bev_without_calibration():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    result = compute_bev(image, [[10, 10], [190, 10], [190, 190], [10, 190]])
    assert result["bev"].shape[:2] == (1000, 1000)
    assert result["calibration_status"] == "not_calibrated"
    assert result["scale_x_m_per_px"] is None


def test_manual_bev_aspect_ratio_from_physical_dimensions():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    result = compute_bev(
        image,
        [[10, 10], [190, 10], [190, 190], [10, 190]],
        physical_width_m=4.0,
        physical_length_m=6.0,
    )
    width, height = result["destination_size"]
    assert width == 1000
    assert height == 1500
    assert result["calibration_status"] == "calibrated"
    assert result["scale_x_m_per_px"] == pytest.approx(0.004)
    assert result["scale_y_m_per_px"] == pytest.approx(0.004)


def test_explicit_output_size_overrides_physical_aspect_ratio():
    image = np.zeros((1000, 1000, 3), dtype=np.uint8)
    result = compute_bev(
        image,
        [[0, 0], [999, 0], [999, 999], [0, 999]],
        physical_width_m=3.0,
        physical_length_m=2.75,
        output_width=1000,
        output_height=1000,
    )
    assert list(result["destination_size"]) == [1000, 1000]
    assert result["scale_x_m_per_px"] == pytest.approx(0.003)
    assert result["scale_y_m_per_px"] == pytest.approx(0.00275)


def test_compute_bev_rejects_invalid_corners():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        compute_bev(image, [[0, 0], [1, 0], [1, 1], [0, 1]])


def test_automatic_homography_fails_cleanly_on_blank_image():
    image = np.zeros((300, 300, 3), dtype=np.uint8)
    result = automatic_homography(image)
    assert result["status"] == "failure"
    assert result["corners"] is None
    assert result["reason"]
    assert result["preview"].shape == image.shape


def test_versioned_artifact_urls_are_unique():
    first = versioned_file_url("abc123", "detection", "yolo.jpg")
    second = versioned_file_url("abc123", "detection", "yolo.jpg")
    assert first.startswith("/files/abc123/detection/yolo.jpg?v=")
    assert first != second


def test_automatic_homography_detects_synthetic_lane():
    height, width = 480, 640
    image = np.full((height, width, 3), 55, dtype=np.uint8)
    for y0 in range(int(height * 0.26), height, 55):
        y1 = min(y0 + 38, height - 1)
        left_bottom_x = 210 + int(0.45 * (height - 1 - y0))
        left_top_x = 210 + int(0.45 * (height - 1 - y1))
        right_bottom_x = width - 210 - int(0.45 * (height - 1 - y0))
        right_top_x = width - 210 - int(0.45 * (height - 1 - y1))
        cv2.line(image, (left_bottom_x, y0), (left_top_x, y1), (205, 205, 205), 7)
        cv2.line(image, (right_bottom_x, y0), (right_top_x, y1), (205, 205, 205), 7)

    result = automatic_homography(image)
    assert result["status"] == "success"
    assert np.asarray(result["corners"]).shape == (4, 2)
    assert result["guide"]["left_line"]["run_count"] >= 2
    assert result["guide"]["right_line"]["run_count"] >= 2
