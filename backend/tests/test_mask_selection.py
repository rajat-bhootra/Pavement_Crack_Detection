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
