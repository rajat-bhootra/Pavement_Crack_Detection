"""Sequential YOLO model comparison on the homographed image set."""

from __future__ import annotations

import gc
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import visualization
from .reporting import write_csv
from .utils import (
    ensure_dir,
    natural_key,
    relative_to_project,
    safe_div,
    write_json,
)
from .yolo_detector import YOLODetector, resolve_device

COMPARISON_FIELDS = [
    "model_name",
    "status",
    "checkpoint",
    "checkpoint_exists",
    "total_images",
    "total_detections",
    "detections_by_class",
    "images_with_detections",
    "images_without_detections",
    "images_with_errors",
    "detections_per_image",
    "average_inference_time_s",
    "total_inference_time_s",
    "confidence_mean",
    "confidence_median",
    "confidence_min",
    "confidence_max",
    "confidence_p90",
    "confidence_histogram",
    "validation_map50",
    "validation_map50_95",
    "validation_precision",
    "validation_recall",
    "recommendation_score",
    "notes",
]


def _find_checkpoint(model_dir: Path, model_name: str) -> Path | None:
    run_dir = model_dir / model_name
    for name in ("best.pt", "last.pt"):
        candidate = run_dir / "weights" / name
        if candidate.is_file():
            return candidate
    matches = sorted(run_dir.rglob("best.pt")) if run_dir.is_dir() else []
    if matches:
        return matches[0]
    matches = sorted(run_dir.rglob("last.pt")) if run_dir.is_dir() else []
    return matches[0] if matches else None


def _confidence_stats(confidences: list[float], bins: int) -> dict[str, Any]:
    if not confidences:
        return {
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "p90": None,
            "histogram": {"bins": [index / bins for index in range(bins + 1)], "counts": [0] * bins},
        }
    values = np.asarray(confidences, dtype=float)
    counts, edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "p90": float(np.percentile(values, 90)),
        "histogram": {
            "bins": [float(value) for value in edges],
            "counts": [int(value) for value in counts],
        },
    }


def _validation_from_inventory(inventory: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if not inventory:
        return result
    for model in inventory.get("models", []):
        evaluation = model.get("evaluation") or {}
        best = evaluation.get("best_metrics") or {}
        result[str(model.get("model_dir"))] = {
            "validation_map50": best.get("map50"),
            "validation_map50_95": best.get("map50_95"),
            "validation_precision": best.get("precision"),
            "validation_recall": best.get("recall"),
            "validation_epochs": evaluation.get("epochs_completed"),
            "validation_best_epoch": evaluation.get("best_epoch"),
        }
    return result


def _minmax_normalise(values: dict[str, float | None]) -> dict[str, float]:
    finite = {key: float(value) for key, value in values.items() if value is not None}
    if not finite:
        return {key: 0.5 for key in values}
    low = min(finite.values())
    high = max(finite.values())
    if high - low < 1e-12:
        return {key: 0.5 for key in values}
    return {
        key: ((float(value) - low) / (high - low) if value is not None else 0.0)
        for key, value in values.items()
    }


def _recommend(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [
        row
        for row in rows
        if row.get("status") == "ok" and row.get("total_detections", 0) > 0
    ]
    if not usable:
        best_validation = max(
            (
                row
                for row in rows
                if row.get("validation_map50_95") is not None
            ),
            key=lambda row: row["validation_map50_95"],
            default=None,
        )
        return {
            "recommended_model": best_validation["model_name"] if best_validation else None,
            "reason": (
                "No comparison model produced detections on the 64 homographed images at "
                "the configured threshold. No model is recommended on detection evidence. "
                "The configured default remains available, but this set is effectively "
                "empty at this threshold; inspect the confidence distribution and consider "
                "a lower threshold before drawing conclusions."
            ),
            "scores": {},
            "ground_truth_available": False,
        }

    map_values = {row["model_name"]: row.get("validation_map50_95") for row in usable}
    conf_values = {row["model_name"]: row.get("confidence_mean") for row in usable}
    map_norm = _minmax_normalise(map_values)
    conf_norm = _minmax_normalise(conf_values)
    total_images = max(1, usable[0].get("total_images", 1))

    scores: dict[str, float] = {}
    for row in usable:
        name = row["model_name"]
        coverage = safe_div(row.get("images_with_detections", 0), total_images)
        density = float(row.get("detections_per_image") or 0.0)
        density_quality = 1.0 / (1.0 + max(0.0, density - 2.0))
        bev_bonus = 1.0 if "bev" in name.lower() else 0.0
        score = (
            0.30 * map_norm.get(name, 0.5)
            + 0.25 * coverage
            + 0.15 * conf_norm.get(name, 0.5)
            + 0.15 * density_quality
            + 0.15 * bev_bonus
        )
        scores[name] = float(score)

    recommended = max(scores, key=scores.get)
    recommended_row = next(row for row in usable if row["model_name"] == recommended)
    runner_up = sorted(scores.items(), key=lambda item: item[1], reverse=True)[1:3]
    runner_text = ", ".join(f"{name} ({score:.3f})" for name, score in runner_up) or "none"
    reason = (
        f"Provisional recommendation: {recommended}. This is a transparent heuristic, "
        f"not an accuracy claim: 30% training-validation mAP50-95, 25% image coverage, "
        f"15% mean confidence, 15% detection-density sanity (penalise >2 boxes/image as a "
        f"false-positive proxy), 15% BEV-finetune domain bonus. It produced "
        f"{recommended_row['total_detections']} detections over "
        f"{recommended_row['images_with_detections']}/{total_images} images with mean "
        f"confidence {recommended_row.get('confidence_mean')}. Runners-up: {runner_text}. "
        "No mAP/precision/recall was computed on the 64 homographed images because no "
        "ground-truth labels exist for them. If the recommended model differs from the "
        "configured default, treat the choice as provisional and inspect the annotated "
        "samples before changing the default."
    )
    return {
        "recommended_model": recommended,
        "reason": reason,
        "scores": scores,
        "ground_truth_available": False,
    }


def _markdown(summary: dict[str, Any]) -> str:
    metadata = summary["metadata"]
    lines = [
        "# YOLO Model Comparison",
        "",
        f"- Images: {metadata['total_images']} from `{metadata['input_dir']}`",
        f"- Confidence threshold: `{metadata['confidence_threshold']}`",
        f"- IoU (NMS) threshold: `{metadata['iou_threshold']}`",
        f"- Input size: `{metadata['imgsz']}`",
        f"- Device: `{metadata['device']}`",
        f"- Ground truth on homographed images: `{summary['recommendation']['ground_truth_available']}`",
        "",
        "> mAP / precision / recall are **not** reported on the 64 homographed images because "
        "they have no ground-truth annotations. The validation columns below come from each "
        "run's own `results.csv`, for context only.",
        "",
        "| Model | Status | Detections | Images with det. | Images w/o det. | Avg time (s) | Mean conf | Val mAP50-95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in summary["models"]:
        lines.append(
            "| {name} | {status} | {det} | {with_det} | {without_det} | {time} | {conf} | {map} |".format(
                name=model["model_name"],
                status=model["status"],
                det=model.get("total_detections", "-"),
                with_det=model.get("images_with_detections", "-"),
                without_det=model.get("images_without_detections", "-"),
                time=(
                    f"{model['average_inference_time_s']:.4f}"
                    if model.get("average_inference_time_s") is not None
                    else "-"
                ),
                conf=(
                    f"{model['confidence_mean']:.4f}"
                    if model.get("confidence_mean") is not None
                    else "-"
                ),
                map=(
                    f"{model['validation_map50_95']:.4f}"
                    if model.get("validation_map50_95") is not None
                    else "-"
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Detections by class",
            "",
        ]
    )
    for model in summary["models"]:
        lines.append(f"- **{model['model_name']}**: {model.get('detections_by_class') or {}}")
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"**{summary['recommendation']['recommended_model']}**",
            "",
            summary["recommendation"]["reason"],
            "",
            "## Details",
            "",
            "- Per-model per-image predictions: `predictions/<model>/`",
            "- Annotated comparison samples: `images/<model>/`",
            "- Confidence histograms: `summary.json`",
            "",
        ]
    )
    return "\n".join(lines)


def run_model_comparison(
    images: list[Path],
    model_names: list[str],
    model_dir: str | Path,
    output_dir: str | Path,
    settings: dict[str, Any],
    inventory: dict[str, Any] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    model_dir = Path(model_dir)
    output_dir = ensure_dir(output_dir)
    predictions_root = ensure_dir(output_dir / "predictions")
    images_root = ensure_dir(output_dir / "images")

    detection_settings = settings.get("detection", {})
    comparison_settings = settings.get("comparison", {})
    confidence = float(detection_settings.get("confidence", 0.25))
    iou = float(detection_settings.get("iou", 0.70))
    imgsz = int(detection_settings.get("imgsz", 960))
    max_det = int(detection_settings.get("max_det", 300))
    device = resolve_device(detection_settings.get("device", "auto"))
    confidence_bins = int(comparison_settings.get("confidence_bins", 20))
    sample_with = int(comparison_settings.get("sample_images_with_detections", 8))
    sample_without = int(comparison_settings.get("sample_images_without_detections", 2))

    selected_images = images[:limit] if limit else list(images)
    validation = _validation_from_inventory(inventory)
    rows: list[dict[str, Any]] = []

    for model_name in model_names:
        print(f"\n[compare] {model_name}")
        checkpoint = _find_checkpoint(model_dir, model_name)
        model_predictions_dir = ensure_dir(predictions_root / model_name)
        model_images_dir = ensure_dir(images_root / model_name)
        if checkpoint is None:
            row = {
                "model_name": model_name,
                "status": "checkpoint_missing",
                "checkpoint": None,
                "checkpoint_exists": False,
                "total_images": len(selected_images),
                "total_detections": None,
                "detections_by_class": {},
                "images_with_detections": None,
                "images_without_detections": None,
                "images_with_errors": None,
                "detections_per_image": None,
                "average_inference_time_s": None,
                "total_inference_time_s": None,
                "confidence_mean": None,
                "confidence_median": None,
                "confidence_min": None,
                "confidence_max": None,
                "confidence_p90": None,
                "confidence_histogram": None,
                **(validation.get(model_name) or {}),
                "recommendation_score": None,
                "notes": "No best.pt/last.pt found; model skipped.",
            }
            rows.append(row)
            write_json(model_predictions_dir / "status.json", row)
            print("  skipped: checkpoint missing")
            continue

        detector: YOLODetector | None = None
        try:
            detector = YOLODetector(
                checkpoint=checkpoint,
                device=device,
                imgsz=imgsz,
                confidence=confidence,
                iou=iou,
                max_det=max_det,
            )
            # Warm-up (untimed) so the first model is not penalised by cuDNN /
            # kernel autotuning when comparing per-image inference time.
            if selected_images:
                warm_image = cv2.imread(str(selected_images[0]))
                if warm_image is not None:
                    detector.detect(warm_image)
            per_image: list[dict[str, Any]] = []
            all_detections: list[dict[str, Any]] = []
            confidences: list[float] = []
            class_counts: Counter[str] = Counter()
            images_with = 0
            images_without = 0
            errors = 0
            total_time = 0.0
            saved_with = 0
            saved_without = 0

            for image_path in selected_images:
                stem = image_path.stem
                image = cv2.imread(str(image_path))
                if image is None:
                    errors += 1
                    per_image.append(
                        {
                            "image_filename": image_path.name,
                            "status": "error",
                            "error": "could not read image",
                            "detection_count": 0,
                        }
                    )
                    continue
                detections, elapsed = detector.detect(image)
                total_time += elapsed
                if detections:
                    images_with += 1
                else:
                    images_without += 1
                for detection in detections:
                    confidences.append(float(detection["confidence"]))
                    class_counts[detection["class_name"]] += 1
                    all_detections.append(
                        {
                            "image_filename": image_path.name,
                            "image_stem": stem,
                            "model_name": model_name,
                            **detection,
                        }
                    )
                record = {
                    "image_filename": image_path.name,
                    "image_stem": stem,
                    "status": "ok",
                    "image_width_px": int(image.shape[1]),
                    "image_height_px": int(image.shape[0]),
                    "inference_time_s": float(elapsed),
                    "detection_count": len(detections),
                    "detections_by_class": dict(Counter(d["class_name"] for d in detections)),
                    "detections": detections,
                }
                per_image.append(record)
                write_json(model_predictions_dir / f"{stem}.json", record)

                should_save = (detections and saved_with < sample_with) or (
                    not detections and saved_without < sample_without
                )
                if should_save:
                    annotated = visualization.draw_yolo_detections(
                        image,
                        detections,
                        banner=f"{model_name} | conf={confidence:.2f} | {len(detections)} detection(s)",
                    )
                    visualization.save_image(
                        model_images_dir / f"{stem}_pred.jpg", annotated
                    )
                    if detections:
                        saved_with += 1
                    else:
                        saved_without += 1
                if len(per_image) % 16 == 0:
                    print(f"  processed {len(per_image)}/{len(selected_images)} images")

            write_json(
                model_predictions_dir / "detections.json",
                {
                    "model_name": model_name,
                    "checkpoint": str(checkpoint),
                    "confidence_threshold": confidence,
                    "iou_threshold": iou,
                    "imgsz": imgsz,
                    "images": per_image,
                    "detections": all_detections,
                },
            )
            write_csv(
                model_predictions_dir / "detections.csv",
                all_detections,
            )
            stats = _confidence_stats(confidences, confidence_bins)
            row = {
                "model_name": model_name,
                "status": "ok",
                "checkpoint": relative_to_project(checkpoint),
                "checkpoint_exists": True,
                "total_images": len(selected_images),
                "total_detections": len(all_detections),
                "detections_by_class": dict(class_counts),
                "images_with_detections": images_with,
                "images_without_detections": images_without,
                "images_with_errors": errors,
                "detections_per_image": float(safe_div(len(all_detections), len(selected_images))),
                "average_inference_time_s": float(safe_div(total_time, len(selected_images))),
                "total_inference_time_s": float(total_time),
                "confidence_mean": stats["mean"],
                "confidence_median": stats["median"],
                "confidence_min": stats["min"],
                "confidence_max": stats["max"],
                "confidence_p90": stats["p90"],
                "confidence_histogram": stats["histogram"],
                **(validation.get(model_name) or {}),
                "recommendation_score": None,
                "notes": (
                    f"Annotated samples: {saved_with} with detections, "
                    f"{saved_without} without detections."
                ),
            }
            rows.append(row)
            print(
                f"  detections={row['total_detections']} "
                f"images_with={images_with}/{len(selected_images)} "
                f"avg_time={row['average_inference_time_s']:.4f}s "
                f"mean_conf={stats['mean']}"
            )
        except Exception as error:
            row = {
                "model_name": model_name,
                "status": "error",
                "checkpoint": relative_to_project(checkpoint),
                "checkpoint_exists": True,
                "total_images": len(selected_images),
                "total_detections": None,
                "detections_by_class": {},
                "images_with_detections": None,
                "images_without_detections": None,
                "images_with_errors": len(selected_images),
                "detections_per_image": None,
                "average_inference_time_s": None,
                "total_inference_time_s": None,
                "confidence_mean": None,
                "confidence_median": None,
                "confidence_min": None,
                "confidence_max": None,
                "confidence_p90": None,
                "confidence_histogram": None,
                **(validation.get(model_name) or {}),
                "recommendation_score": None,
                "notes": f"{type(error).__name__}: {error}",
            }
            rows.append(row)
            write_json(
                model_predictions_dir / "error.json",
                {"model_name": model_name, "error": row["notes"]},
            )
            print(f"  ERROR: {row['notes']}")
        finally:
            if detector is not None:
                detector.release()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    recommendation = _recommend(rows)
    for row in rows:
        row["recommendation_score"] = recommendation.get("scores", {}).get(row["model_name"])

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(images[0].parent) if images else None,
        "total_images": len(selected_images),
        "confidence_threshold": confidence,
        "iou_threshold": iou,
        "imgsz": imgsz,
        "max_det": max_det,
        "device": device,
        "model_dir": relative_to_project(model_dir),
        "models_compared": model_names,
        "accuracy_metrics_on_homographed_images": (
            "not computed: no ground-truth annotations for datasets/homographed"
        ),
    }
    summary = {
        "metadata": metadata,
        "models": rows,
        "recommendation": recommendation,
    }
    write_json(output_dir / "comparison_summary.json", summary)
    write_csv(output_dir / "comparison_summary.csv", rows, COMPARISON_FIELDS)
    (output_dir / "comparison_summary.md").write_text(_markdown(summary), encoding="utf-8")
    write_json(output_dir / "recommendation.json", recommendation)

    print("\nRecommended model (provisional):", recommendation.get("recommended_model"))
    print("Reason:", recommendation.get("reason"))
    return summary
