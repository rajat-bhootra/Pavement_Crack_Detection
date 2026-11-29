from crack_analysis.src.calibration import Calibration, CALIBRATED, NOT_CALIBRATED, PARTIAL


MEASUREMENT = {
    "mask_area_px": 10000,
    "bbox_width_px": 100,
    "bbox_height_px": 50,
    "skeleton_horizontal_edges": 10,
    "skeleton_vertical_edges": 10,
    "skeleton_diag_pos_edges": 0,
    "skeleton_diag_neg_edges": 0,
    "skeleton_length_px": 20.0,
    "mean_width_px": 4.0,
    "median_width_px": 3.0,
    "max_width_px": 6.0,
}


def test_missing_calibration_reports_pixels_only():
    calibration = Calibration({})
    result = calibration.for_image("img1_bev.jpg", 1000, 1000)
    assert result.status == NOT_CALIBRATED
    assert result.scale_x_m_per_px is None
    assert result.scale_y_m_per_px is None

    physical = calibration.convert(MEASUREMENT, result)
    assert physical["calibration_status"] == NOT_CALIBRATED
    assert physical["physical_area_m2"] is None
    assert physical["physical_length_m"] is None
    assert physical["physical_mean_width_mm"] is None
    assert "Scale not calibrated" in physical["calibration_notes"]


def test_isotropic_global_scale_conversion():
    calibration = Calibration({"default": {"scale_m_per_px": 0.003}})
    result = calibration.for_image("img1_bev.jpg", 1000, 1000)
    assert result.status == CALIBRATED
    physical = calibration.convert(MEASUREMENT, result)

    assert physical["physical_bbox_width_m"] == 0.3
    assert physical["physical_bbox_height_m"] == 0.15
    assert physical["physical_area_m2"] == 10000 * 0.003 * 0.003
    assert physical["physical_length_m"] == 20 * 0.003
    assert physical["physical_mean_width_mm"] == 4 * 0.003 * 1000
    assert physical["physical_max_width_mm"] == 6 * 0.003 * 1000


def test_anisotropic_scale_uses_axis_specific_lengths():
    calibration = Calibration(
        {"default": {"scale_x_m_per_px": 0.002, "scale_y_m_per_px": 0.004}}
    )
    result = calibration.for_image("img1_bev.jpg", 1000, 1000)
    assert result.status == CALIBRATED
    physical = calibration.convert(MEASUREMENT, result)

    assert physical["physical_bbox_width_m"] == 100 * 0.002
    assert physical["physical_bbox_height_m"] == 50 * 0.004
    assert physical["physical_area_m2"] == 10000 * 0.002 * 0.004
    assert abs(physical["physical_length_m"] - (10 * 0.002 + 10 * 0.004)) < 1e-12
    # Width uses the documented mean of X/Y scales.
    assert abs(physical["physical_mean_width_mm"] - 4 * 0.003 * 1000) < 1e-9


def test_per_image_physical_width_derives_scale():
    calibration = Calibration(
        {"images": {"img1_bev.jpg": {"physical_width_m": 3.0}}}
    )
    result = calibration.for_image("img1_bev.jpg", 1000, 1000)
    assert result.status == PARTIAL
    assert result.scale_x_m_per_px == 0.003
    assert result.scale_y_m_per_px is None

    physical = calibration.convert(MEASUREMENT, result)
    assert physical["physical_bbox_width_m"] == 0.3
    assert physical["physical_bbox_height_m"] is None
    assert physical["physical_area_m2"] is None


def test_assume_uniform_pixels_enables_partial_scale():
    calibration = Calibration(
        {
            "assume_uniform_pixels": True,
            "images": {"img1_bev.jpg": {"physical_width_m": 3.0}},
        }
    )
    result = calibration.for_image("img1_bev.jpg", 1000, 1000)
    assert result.status == CALIBRATED
    assert result.scale_y_m_per_px == 0.003


def test_per_image_override_wins_over_default():
    calibration = Calibration(
        {
            "default": {"scale_m_per_px": 0.01},
            "images": {"img2_bev.jpg": {"scale_m_per_px": 0.002}},
        }
    )
    default = calibration.for_image("img1_bev.jpg", 1000, 1000)
    override = calibration.for_image("img2_bev.jpg", 1000, 1000)
    assert default.scale_x_m_per_px == 0.01
    assert override.scale_x_m_per_px == 0.002
    assert override.matched_entry == "img2_bev.jpg"
