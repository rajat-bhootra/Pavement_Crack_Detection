"""Command-line entry point for the crack analysis pipeline."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Any

from .calibration import Calibration
from .config import load_settings, resolved_paths
from .model_comparison import run_model_comparison
from .model_inventory import build_inventory, print_inventory, write_inventory
from .pipeline import run_pipeline
from .sam_segmenter import MobileSAMSegmenter
from .utils import ensure_dir, list_images, project_root, resolve_path
from .yolo_detector import YOLODetector, device_description, resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "YOLO + MobileSAM pavement damage detection and measurement on "
            "manually homographed BEV images."
        )
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["inventory", "compare", "detect", "full"],
        help=(
            "inventory: inspect checkpoints; compare: compare YOLO models; "
            "detect: YOLO only; full: YOLO + MobileSAM + measurements."
        ),
    )
    parser.add_argument("--confidence", type=float, default=None, help="YOLO confidence threshold")
    parser.add_argument("--iou", type=float, default=None, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=None, help="YOLO inference image size")
    parser.add_argument("--device", default=None, help="auto, cpu, cuda, cuda:0, 0 ...")
    parser.add_argument("--model", default=None, help="Model directory name or checkpoint path")
    parser.add_argument(
        "--classes",
        nargs="+",
        type=int,
        default=None,
        help="Only keep these class IDs (e.g. --classes 0 1 2 for cracks only)",
    )
    parser.add_argument("--models", nargs="+", default=None, help="Models to compare")
    parser.add_argument("--input", default=None, help="Input image directory")
    parser.add_argument("--output", default=None, help="Output directory")
    parser.add_argument("--settings", default=None, help="settings.yaml path")
    parser.add_argument("--calibration", default=None, help="calibration.yaml path")
    parser.add_argument("--sam-checkpoint", default=None, help="MobileSAM checkpoint path")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N images")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Comparison: annotated samples per model with detections",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose Ultralytics output")
    return parser


def _resolve_model_checkpoint(selector: str, model_dir: Path) -> tuple[Path, str]:
    direct = Path(selector).expanduser()
    if direct.is_file() and direct.suffix.lower() == ".pt":
        return direct.resolve(), direct.resolve().parent.parent.name if direct.resolve().parent.name == "weights" else direct.stem
    resolved = resolve_path(selector)
    if resolved is not None and resolved.is_file() and resolved.suffix.lower() == ".pt":
        return resolved, resolved.parent.parent.name if resolved.parent.name == "weights" else resolved.stem

    run_dir = model_dir / selector
    for name in ("best.pt", "last.pt"):
        candidate = run_dir / "weights" / name
        if candidate.is_file():
            return candidate.resolve(), selector
    if run_dir.is_dir():
        for candidate in sorted(run_dir.rglob("best.pt")) + sorted(run_dir.rglob("last.pt")):
            return candidate.resolve(), selector
    raise FileNotFoundError(
        f"Could not resolve model '{selector}'. Expected a checkpoint path or "
        f"{model_dir / selector / 'weights' / 'best.pt'}"
    )


def _print_summary(result: dict[str, Any]) -> None:
    summary = result.get("summary", {})
    print("\n=== Run summary ===")
    for key in (
        "mode",
        "total_images",
        "images_with_detections",
        "images_without_detections",
        "total_detections",
        "detections_by_class",
        "segmentation_attempted",
        "segmentation_successes",
        "segmentation_failures",
        "images_with_errors",
        "average_inference_time_s",
        "average_sam_time_s",
        "calibration_status_counts",
    ):
        if key in summary:
            print(f"  {key}: {summary[key]}")
    if result.get("report_paths"):
        print("  reports:")
        for name, path in result["report_paths"].items():
            print(f"    {name}: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = load_settings(args.settings)
    paths = resolved_paths(settings)
    detection_settings = settings.setdefault("detection", {})

    if args.confidence is not None:
        detection_settings["confidence"] = float(args.confidence)
    if args.iou is not None:
        detection_settings["iou"] = float(args.iou)
    if args.imgsz is not None:
        detection_settings["imgsz"] = int(args.imgsz)
    if args.device is not None:
        detection_settings["device"] = args.device
    if args.classes is not None:
        detection_settings["classes"] = [int(value) for value in args.classes]

    input_dir = resolve_path(args.input) or paths["input_dir"]
    output_dir = resolve_path(args.output) or paths["output_dir"]
    model_dir = paths["model_dir"]
    sam_checkpoint = resolve_path(args.sam_checkpoint) or paths["sam_checkpoint"]
    calibration_path = resolve_path(args.calibration) or paths["calibration"]
    data_yaml = paths.get("data_yaml")

    device = resolve_device(detection_settings.get("device", "auto"))
    print(f"Project root: {project_root()}")
    print(f"Device: {device_description(device)}")
    print(f"Output: {output_dir}")
    ensure_dir(output_dir)

    if not model_dir.is_dir():
        print(f"ERROR: model directory not found: {model_dir}", file=sys.stderr)
        return 1

    try:
        if args.mode == "inventory":
            inventory = build_inventory(model_dir, data_yaml)
            inventory_dir = ensure_dir(output_dir / "model_inventory")
            paths_written = write_inventory(inventory, inventory_dir)
            print_inventory(inventory)
            print("\nInventory written:")
            for name, path in paths_written.items():
                print(f"  {name}: {path}")
            return 0

        images = list_images(input_dir)
        if args.limit is not None:
            images = images[: max(0, int(args.limit))]
        if not images:
            print(f"ERROR: no images found in {input_dir}", file=sys.stderr)
            return 1
        print(f"Images: {len(images)} from {input_dir}")

        if args.mode == "compare":
            models = args.models
            if models is None and args.model is not None:
                models = [args.model]
            if models is None:
                models = list(detection_settings.get("comparison_models", []))
            if args.sample is not None:
                settings.setdefault("comparison", {})["sample_images_with_detections"] = int(args.sample)
            print(f"Comparison models: {models}")
            inventory = build_inventory(model_dir, data_yaml)
            comparison_dir = ensure_dir(output_dir / "model_comparison")
            run_model_comparison(
                images=images,
                model_names=models,
                model_dir=model_dir,
                output_dir=comparison_dir,
                settings=settings,
                inventory=inventory,
                limit=None,
            )
            print(f"\nComparison outputs: {comparison_dir}")
            return 0

        model_selector = args.model or detection_settings.get("default_model")
        if not model_selector:
            print("ERROR: no model configured", file=sys.stderr)
            return 1
        checkpoint, model_name = _resolve_model_checkpoint(str(model_selector), model_dir)
        print(f"YOLO model: {model_name}")
        print(f"Checkpoint: {checkpoint}")

        calibration = Calibration.from_file(calibration_path)
        if calibration_path is None or not calibration_path.is_file():
            print(f"WARNING: calibration file missing: {calibration_path}; pixel measurements only")
        else:
            print(f"Calibration: {calibration_path}")

        detector = YOLODetector(
            checkpoint=checkpoint,
            device=device,
            imgsz=int(detection_settings.get("imgsz", 960)),
            confidence=float(detection_settings.get("confidence", 0.25)),
            iou=float(detection_settings.get("iou", 0.70)),
            max_det=int(detection_settings.get("max_det", 300)),
            classes=detection_settings.get("classes"),
            half=bool(detection_settings.get("half", False)),
            verbose=args.verbose,
        )
        print(f"Confidence threshold: {detector.confidence}")
        print(f"IoU threshold: {detector.iou}")
        print(f"Input size: {detector.imgsz}")
        if detector.classes is not None:
            print(f"Class filter: {detector.classes}")

        segmenter = None
        if args.mode == "full":
            if sam_checkpoint is None or not sam_checkpoint.is_file():
                print(
                    f"ERROR: MobileSAM checkpoint not found: {sam_checkpoint}",
                    file=sys.stderr,
                )
                detector.release()
                return 1
            sam_settings = settings.get("sam", {})
            print(f"MobileSAM checkpoint: {sam_checkpoint}")
            segmenter = MobileSAMSegmenter(
                checkpoint=sam_checkpoint,
                model_type=sam_settings.get("model_type", "vit_t"),
                device=device,
                multimask_output=bool(sam_settings.get("multimask_output", True)),
            )

        try:
            result = run_pipeline(
                images=images,
                detector=detector,
                output_dir=output_dir,
                mode=args.mode,
                settings=settings,
                calibration=calibration,
                segmenter=segmenter,
                model_name=model_name,
                checkpoint=checkpoint,
                device=device,
            )
        finally:
            detector.release()
            if segmenter is not None:
                segmenter.release()

        _print_summary(result)
        return 0
    except Exception:
        print("FATAL ERROR:", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
