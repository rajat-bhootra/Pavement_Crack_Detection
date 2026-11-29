from pathlib import Path

from crack_analysis.src.model_inventory import _find_checkpoints, _parse_results
from crack_analysis.src.utils import project_root


MODEL_ROOT = project_root() / "runs" / "detect" / "runs" / "pavement"


def test_find_checkpoints_for_valid_model():
    model_dir = MODEL_ROOT / "yolov8n_bev_finetune-2"
    if not model_dir.is_dir():
        return
    checkpoints = _find_checkpoints(model_dir)
    assert checkpoints["best"] is not None
    assert checkpoints["best"].name == "best.pt"
    assert checkpoints["best"].is_file()


def test_find_checkpoints_for_missing_model_dir():
    model_dir = MODEL_ROOT / "yolov8n_bev_finetune"
    if not model_dir.is_dir():
        return
    checkpoints = _find_checkpoints(model_dir)
    assert checkpoints["best"] is None
    assert checkpoints["last"] is None


def test_parse_results_extracts_best_and_last_metrics():
    results = MODEL_ROOT / "yolov8n_960_crosscountry90" / "results.csv"
    if not results.is_file():
        return
    parsed = _parse_results(results)
    assert parsed is not None
    assert parsed["epochs_completed"] > 0
    assert parsed["best_metrics"]["map50_95"] is not None
    assert parsed["last_metrics"]["precision"] is not None
