from pathlib import Path

import cv2
import numpy as np
import pytest

from crack_analysis.src.sam_segmenter import (
    MobileSAMSegmenter,
    clip_box_prompt,
    mask_to_binary,
)
from crack_analysis.src.utils import project_root


def test_clip_box_prompt_clips_and_sorts():
    clipped = clip_box_prompt([-10, -5, 50, 60], width=100, height=100)
    assert clipped is not None
    assert clipped.tolist() == [0.0, 0.0, 50.0, 60.0]

    reversed_box = clip_box_prompt([80, 70, 20, 30], 100, 100)
    assert reversed_box.tolist() == [20.0, 30.0, 80.0, 70.0]


def test_clip_box_prompt_rejects_degenerate_box():
    assert clip_box_prompt([10, 10, 11, 11], 100, 100, min_size=2) is None
    assert clip_box_prompt([1, 2, 3], 100, 100) is None


def test_mask_to_binary():
    mask = np.array([[True, False], [False, True]])
    binary = mask_to_binary(mask)
    assert binary.dtype == np.uint8
    assert binary.tolist() == [[255, 0], [0, 255]]


@pytest.mark.skipif(
    not (project_root() / "models" / "mobile_sam.pt").is_file(),
    reason="MobileSAM checkpoint not available",
)
def test_mobilesam_actual_box_prompt(tmp_path):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.rectangle(image, (16, 16), (48, 48), (255, 255, 255), -1)

    segmenter = MobileSAMSegmenter(device="cpu")
    try:
        results, elapsed = segmenter.segment_image(image, [[12, 12, 52, 52]])
        assert elapsed >= 0
        assert len(results) == 1
        result = results[0]
        assert result["error"] is None
        assert result["masks"].ndim == 3
        assert result["masks"].shape[1:] == image.shape[:2]
        assert result["scores"].shape[0] == result["masks"].shape[0]
        assert result["masks"].dtype == bool
        assert result["masks"].any()
    finally:
        segmenter.release()
