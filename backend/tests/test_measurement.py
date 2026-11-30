import math

import cv2
import numpy as np
import pytest

from crack_analysis.src.mask_processing import clean_mask

from backend.app.services.measurement_service import measure, measurement_summary
from backend.app.services.skeleton_service import build_skeleton


def _horizontal_crack_mask() -> np.ndarray:
    # Explicit 5-pixel-thick, 120-pixel-long crack (cv2.line thickness is
    # ambiguous across line types, so build the rectangle directly).
    mask = np.zeros((80, 160), dtype=np.uint8)
    mask[38:43, 20:140] = 1
    return mask.astype(bool)


def _diagonal_crack_mask() -> np.ndarray:
    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.line(mask, (20, 20), (100, 100), 1, thickness=3)
    return mask.astype(bool)


def test_area_and_bbox_from_mask():
    mask = _horizontal_crack_mask()
    result = measure(mask, [0, 0, 159, 79], "transverse_crack")
    assert result["mask_area_px"] == int(mask.sum())
    assert result["bbox_width_px"] >= 120
    assert result["bbox_height_px"] >= 5
    assert result["mask_is_empty"] is False


def test_skeleton_length_of_horizontal_crack():
    mask = _horizontal_crack_mask()
    result = measure(mask, [0, 0, 159, 79], "transverse_crack")
    assert 115 <= result["skeleton_length_px"] <= 125
    assert result["skeleton_pixels"] > 0


def test_skeleton_length_accounts_for_diagonal_movement():
    mask = _diagonal_crack_mask()
    result = measure(mask, [0, 0, 119, 119], "longitudinal_crack")
    expected = math.hypot(80, 80)
    assert abs(result["skeleton_length_px"] - expected) < 10


def test_width_uses_distance_transform_and_excludes_zero():
    mask = _horizontal_crack_mask()
    result = measure(mask, [0, 0, 159, 79], "transverse_crack")
    # Distance transform is sampled at pixel centres, so a 5 px thick crack
    # reports approximately 5-7 px (2 * radius) rather than exactly 5.
    assert 4.0 <= result["mean_width_px"] <= 7.0
    assert result["max_width_px"] <= 7.0
    assert result["width_pixels_used"] > 0
    assert result["min_width_px"] > 0


def test_skeleton_is_one_pixel_wide():
    mask = _horizontal_crack_mask()
    skeleton = build_skeleton(mask)
    assert skeleton.dtype == bool
    assert skeleton.sum() > 0
    row_counts = skeleton.sum(axis=0)
    assert row_counts.max() <= 1


def test_calibrated_measurements():
    mask = _horizontal_crack_mask()
    result = measure(
        mask,
        [0, 0, 159, 79],
        "transverse_crack",
        scale_x_m_per_px=0.01,
        scale_y_m_per_px=0.01,
    )
    assert result["calibration_status"] == "calibrated"
    assert result["physical_area_m2"] == pytest.approx(
        result["mask_area_px"] * 0.0001
    )
    assert result["physical_length_m"] == pytest.approx(
        result["skeleton_length_px"] * 0.01, rel=1e-6
    )
    assert result["physical_mean_width_mm"] == pytest.approx(
        result["mean_width_px"] * 10.0, rel=1e-6
    )


def test_missing_calibration_reports_pixels_only():
    result = measure(_horizontal_crack_mask(), [0, 0, 159, 79], "transverse_crack")
    assert result["calibration_status"] == "not_calibrated"
    assert result["physical_area_m2"] is None
    assert result["physical_length_m"] is None
    assert result["physical_mean_width_mm"] is None


def test_anisotropic_calibration_uses_separate_axis_scales():
    mask = _horizontal_crack_mask()
    result = measure(
        mask,
        [0, 0, 159, 79],
        "transverse_crack",
        scale_x_m_per_px=0.02,
        scale_y_m_per_px=0.01,
    )
    assert result["calibration_status"] == "calibrated"
    assert result["physical_area_m2"] == pytest.approx(
        result["mask_area_px"] * 0.02 * 0.01
    )
    horizontal = result["skeleton_horizontal_edges"] * 0.02
    vertical = result["skeleton_vertical_edges"] * 0.01
    diagonal = (
        result["skeleton_diag_pos_edges"] + result["skeleton_diag_neg_edges"]
    ) * math.hypot(0.02, 0.01)
    assert result["physical_length_m"] == pytest.approx(
        horizontal + vertical + diagonal
    )


def test_pothole_emphasis_and_no_skeleton_length():
    mask = np.zeros((60, 60), dtype=np.uint8)
    cv2.circle(mask, (30, 30), 18, 1, -1)
    result = measure(mask.astype(bool), [10, 10, 50, 50], "pothole")
    assert result["emphasis"]["family"] == "pothole"
    assert result["emphasis"]["length_meaningful"] is False
    assert result["skeleton_length_px"] == 0
    assert result["equivalent_diameter_px"] > 0


def test_alligator_emphasis_is_area_primary():
    mask = _horizontal_crack_mask()
    result = measure(mask, [0, 0, 159, 79], "alligator_crack")
    assert result["emphasis"]["family"] == "alligator_crack"
    assert result["emphasis"]["length_meaningful"] is False
    assert result["skeleton_length_px"] > 0


def test_empty_mask_measurement():
    mask = np.zeros((40, 40), dtype=bool)
    result = measure(mask, [0, 0, 39, 39], "transverse_crack")
    assert result["mask_is_empty"] is True
    assert result["mask_area_px"] == 0


def test_measurement_summary_totals():
    mask = _horizontal_crack_mask()
    first = measure(mask, [0, 0, 159, 79], "transverse_crack", 0.01, 0.01)
    second = measure(mask, [0, 0, 159, 79], "transverse_crack", 0.01, 0.01)
    summary = measurement_summary([first, second])
    assert summary["count"] == 2
    assert summary["total_area_px"] == first["mask_area_px"] * 2
    assert summary["total_area_m2"] == pytest.approx(
        first["physical_area_m2"] * 2
    )


def _branched_crack_mask() -> np.ndarray:
    mask = np.zeros((90, 160), dtype=np.uint8)
    mask[38:42, 20:120] = 1
    mask[38:70, 72:76] = 1
    return mask.astype(bool)


def test_main_path_separates_single_crack_from_branched_network():
    result = measure(_branched_crack_mask(), [0, 0, 159, 89], "longitudinal_crack")
    assert result["main_path_length_px"] == pytest.approx(100.0, abs=10.0)
    assert result["network_length_px"] > result["main_path_length_px"] + 20.0
    assert result["pruned_network_length_px"] < result["network_length_px"]
    assert result["branch_count"] >= 1
    assert result["validation"]["status"] == "ok"


def test_anisotropic_width_uses_local_normal_scale():
    result = measure(
        _horizontal_crack_mask(),
        [0, 0, 159, 79],
        "transverse_crack",
        scale_x_m_per_px=0.02,
        scale_y_m_per_px=0.01,
    )
    assert result["physical_mean_width_mm"] == pytest.approx(
        result["mean_width_px"] * 10.0, rel=0.05
    )
    assert "local normal direction" in result["calibration_notes"]


def test_validation_flags_main_path_longer_than_slab_diagonal():
    result = measure(
        _horizontal_crack_mask(),
        [0, 0, 159, 79],
        "longitudinal_crack",
        scale_x_m_per_px=0.003,
        scale_y_m_per_px=0.003,
        slab_width_m=0.2,
        slab_length_m=0.2,
    )
    assert result["validation"]["status"] == "needs_review"
    assert any("slab diagonal" in warning for warning in result["validation"]["warnings"])


def test_mask_cleaning_removes_small_components_and_fills_holes():
    mask = np.zeros((60, 80), dtype=bool)
    mask[10:40, 10:50] = True
    mask[20:22, 25:27] = False
    mask[55, 70] = True
    processed = clean_mask(mask, min_component_area_px=5, min_hole_area_px=5)
    assert not processed[55, 70]
    assert processed[20:22, 25:27].all()
    assert processed.sum() > mask.sum()
