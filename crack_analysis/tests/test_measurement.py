import cv2
import numpy as np

from crack_analysis.src.crack_measurement import (
    measure_mask,
    skeleton_edge_counts,
    skeleton_length_px,
)


def test_horizontal_crack_area_skeleton_and_width():
    mask = np.zeros((200, 200), dtype=bool)
    mask[50:60, 20:120] = True
    measurement = measure_mask(
        mask,
        [20, 50, 120, 60],
        "longitudinal_crack",
        {"min_component_area_px": 10},
    )

    assert measurement["mask_area_px"] == 1000
    assert measurement["mask_bbox_width_px"] == 100
    assert measurement["mask_bbox_height_px"] == 10
    assert measurement["connected_components"] == 1
    assert 90.0 <= measurement["skeleton_length_px"] <= 105.0
    assert 9.0 <= measurement["mean_width_px"] <= 11.0
    assert 9.0 <= measurement["mean_width_px"] <= measurement["max_width_px"] <= 12.0
    assert measurement["coverage_ratio_in_yolo_box"] == 1.0
    assert measurement["contour_perimeter_px"] > 200


def test_empty_mask_is_reported():
    measurement = measure_mask(
        np.zeros((50, 50), dtype=bool), [0, 0, 50, 50], "longitudinal_crack"
    )
    assert measurement["mask_is_empty"] is True
    assert measurement["mask_area_px"] == 0
    assert measurement["skeleton_length_px"] == 0.0


def test_diagonal_skeleton_length_uses_sqrt2():
    skeleton = np.eye(20, dtype=bool)
    counts = skeleton_edge_counts(skeleton)
    assert counts["diag_pos"] == 19
    assert abs(skeleton_length_px(skeleton) - 19 * np.sqrt(2)) < 1e-9


def test_pothole_equivalent_diameter():
    mask = np.zeros((200, 200), dtype=bool)
    cv2.circle(mask.view(np.uint8), (100, 100), 20, 1, -1)
    mask = mask.astype(bool)
    measurement = measure_mask(mask, [70, 70, 130, 130], "pothole")
    expected = np.sqrt(4 * measurement["mask_area_px"] / np.pi)
    assert abs(measurement["equivalent_diameter_px"] - expected) < 1e-9
    assert measurement["mask_area_px"] > 1000
    assert measurement["connected_components"] == 1


def test_alligator_reports_components_and_skeleton_note():
    mask = np.zeros((120, 120), dtype=bool)
    mask[20:100, 30:34] = True
    mask[55:59, 10:110] = True
    measurement = measure_mask(mask, [10, 20, 110, 100], "alligator_crack")
    assert measurement["connected_components"] >= 1
    assert measurement["skeleton_length_px"] > 0
    assert "indicative" in measurement["measurement_notes"]


def test_fragmented_crack_reports_multiple_components():
    mask = np.zeros((200, 200), dtype=bool)
    mask[20:25, 20:100] = True
    mask[120:125, 20:100] = True
    measurement = measure_mask(mask, [20, 20, 100, 125], "transverse_crack")
    assert measurement["connected_components"] == 2
    assert measurement["skeleton_length_px"] > 140
    assert "sum of all retained crack components" in measurement["measurement_notes"]
