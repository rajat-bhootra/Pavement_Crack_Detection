import numpy as np

from crack_analysis.src.mask_selector import select_mask
from crack_analysis.src.config import DEFAULT_SETTINGS


CONFIG = {"mask_selection": DEFAULT_SETTINGS["sam"]["mask_selection"]}
IMAGE_SHAPE = (200, 200)
BOX = [50, 50, 150, 150]


def _line_candidate(height=200, width=200):
    mask = np.zeros((height, width), dtype=bool)
    mask[98:102, 55:145] = True
    return mask


def test_selector_rejects_huge_high_iou_mask_in_favour_of_crack():
    huge = np.zeros(IMAGE_SHAPE, dtype=bool)
    huge[5:195, 5:195] = True
    crack = _line_candidate()
    masks = np.stack([huge, crack])
    scores = np.array([0.99, 0.80])

    result = select_mask(
        masks, scores, BOX, "longitudinal_crack", IMAGE_SHAPE, CONFIG
    )

    assert result["status"] == "success"
    assert result["selected_index"] == 1
    assert result["candidates"][0]["rejected"] is True
    assert "max_area_fraction" in result["candidates"][0]["rejection_reason"]


def test_selector_handles_empty_candidates():
    result = select_mask(
        np.zeros((0, 200, 200), dtype=bool),
        np.zeros(0),
        BOX,
        "pothole",
        IMAGE_SHAPE,
        CONFIG,
    )
    assert result["status"] == "failed"
    assert result["mask"] is None
    assert "no masks" in result["reason"]


def test_selector_rejects_too_many_fragments():
    mask = np.zeros(IMAGE_SHAPE, dtype=bool)
    for y in range(55, 145, 5):
        for x in range(55, 145, 5):
            mask[y : y + 4, x : x + 4] = True
    result = select_mask(
        np.stack([mask]),
        np.array([0.9]),
        BOX,
        "longitudinal_crack",
        IMAGE_SHAPE,
        CONFIG,
    )
    assert result["status"] == "failed"
    assert "components" in result["reason"]


def test_selector_rejects_mask_outside_box():
    outside = np.zeros(IMAGE_SHAPE, dtype=bool)
    outside[150:190, 150:190] = True
    result = select_mask(
        np.stack([outside]),
        np.array([0.95]),
        BOX,
        "pothole",
        IMAGE_SHAPE,
        CONFIG,
    )
    assert result["status"] == "failed"
    assert "inside padded YOLO box" in result["reason"]


def test_selector_accepts_reasonable_pothole():
    pothole = np.zeros(IMAGE_SHAPE, dtype=bool)
    pothole[70:130, 70:130] = True
    result = select_mask(
        np.stack([pothole]),
        np.array([0.7]),
        BOX,
        "pothole",
        IMAGE_SHAPE,
        CONFIG,
    )
    assert result["status"] == "success"
    assert result["selected_index"] == 0
