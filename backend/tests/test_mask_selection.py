import numpy as np

from backend.app.config import mask_selection_config
from crack_analysis.src.mask_selector import select_mask


def test_in_box_crack_mask_beats_high_score_full_image_mask():
    height, width = 200, 200
    box = np.array([60, 80, 140, 120], dtype=np.float32)

    good = np.zeros((height, width), dtype=bool)
    good[95:105, 65:135] = True

    oversized = np.ones((height, width), dtype=bool)

    masks = np.stack([good, oversized], axis=0)
    scores = np.array([0.62, 0.99])

    result = select_mask(
        masks,
        scores,
        box,
        "transverse_crack",
        (height, width),
        {"mask_selection": mask_selection_config()["mask_selection"]},
    )
    assert result["status"] == "success"
    assert result["selected_index"] == 0


def test_empty_candidate_is_rejected():
    height, width = 120, 120
    box = np.array([20, 20, 80, 80], dtype=np.float32)
    masks = np.zeros((1, height, width), dtype=bool)
    result = select_mask(
        masks,
        np.array([0.9]),
        box,
        "pothole",
        (height, width),
        {"mask_selection": mask_selection_config()["mask_selection"]},
    )
    assert result["status"] == "failed"
    assert result["mask"] is None
    assert "empty" in (result["reason"] or "")


def test_no_masks_returns_structured_failure():
    result = select_mask(
        np.zeros((0, 50, 50), dtype=bool),
        np.zeros(0),
        [5, 5, 40, 40],
        "pothole",
        (50, 50),
        {"mask_selection": mask_selection_config()["mask_selection"]},
    )
    assert result["status"] == "failed"
    assert result["reason"]


def test_high_coverage_is_warning_not_rejection():
    height, width = 200, 200
    box = np.array([50, 50, 150, 150], dtype=np.float32)
    mask = np.zeros((height, width), dtype=bool)
    mask[50:150, 50:150] = True
    result = select_mask(
        np.stack([mask]),
        np.array([0.7]),
        box,
        "longitudinal_crack",
        (height, width),
        {"mask_selection": mask_selection_config()["mask_selection"]},
    )
    assert result["status"] == "success"
    assert result["warnings"]
    assert any("preferred" in warning for warning in result["warnings"])


def test_linear_crack_selection_prefers_slender_mask_over_broad_mask():
    height, width = 200, 200
    box = np.array([50, 50, 150, 150], dtype=np.float32)
    slender = np.zeros((height, width), dtype=bool)
    slender[70:180, 65:75] = True
    broad = np.zeros((height, width), dtype=bool)
    broad[55:145, 55:135] = True
    result = select_mask(
        np.stack([slender, broad]),
        np.array([0.55, 0.85]),
        box,
        "longitudinal_crack",
        (height, width),
        {"mask_selection": mask_selection_config()["mask_selection"]},
    )
    assert result["status"] == "success"
    assert result["selected_index"] == 0
