"""Model checkpoint inventory and training metadata inspection."""

from __future__ import annotations

import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .reporting import write_csv
from .utils import (
    ensure_dir,
    jsonable,
    natural_key,
    relative_to_project,
    write_json,
)

ARTIFACT_NAMES = [
    "args.yaml",
    "results.csv",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "BoxPR_curve.png",
    "BoxP_curve.png",
    "BoxR_curve.png",
    "BoxF1_curve.png",
]

TRAINING_CONFIG_KEYS = [
    "task",
    "mode",
    "model",
    "data",
    "epochs",
    "patience",
    "batch",
    "imgsz",
    "device",
    "optimizer",
    "lr0",
    "lrf",
    "momentum",
    "weight_decay",
    "seed",
    "deterministic",
    "amp",
    "pretrained",
    "resume",
    "cos_lr",
    "close_mosaic",
    "mosaic",
    "fliplr",
    "flipud",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "scale",
    "translate",
    "project",
    "name",
]


def _sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _parse_results(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append({str(key).strip(): value for key, value in row.items()})
    if not rows:
        return None

    def metric(row: dict[str, str], name: str) -> float | None:
        try:
            return float(row.get(name, ""))
        except (TypeError, ValueError):
            return None

    metric_names = {
        "precision": "metrics/precision(B)",
        "recall": "metrics/recall(B)",
        "map50": "metrics/mAP50(B)",
        "map50_95": "metrics/mAP50-95(B)",
    }
    last = rows[-1]
    best = max(
        rows,
        key=lambda row: metric(row, metric_names["map50_95"]) or -1.0,
    )
    return {
        "epochs_completed": len(rows),
        "last_epoch": last.get("epoch"),
        "last_metrics": {
            key: metric(last, csv_name) for key, csv_name in metric_names.items()
        },
        "best_epoch": best.get("epoch"),
        "best_metrics": {
            key: metric(best, csv_name) for key, csv_name in metric_names.items()
        },
    }


def _find_checkpoints(model_dir: Path) -> dict[str, Path | None]:
    best = sorted(model_dir.rglob("best.pt"), key=lambda path: len(path.parts))
    last = sorted(model_dir.rglob("last.pt"), key=lambda path: len(path.parts))
    return {
        "best": best[0] if best else None,
        "last": last[0] if last else None,
    }


def _candidate_model_dirs(model_dir: Path) -> list[Path]:
    dirs = {path for path in model_dir.iterdir() if path.is_dir()}
    for checkpoint in model_dir.rglob("*.pt"):
        if checkpoint.name in {"best.pt", "last.pt"}:
            run_dir = checkpoint.parent.parent
            if run_dir.is_dir() and model_dir in run_dir.parents:
                dirs.add(run_dir)
    return sorted(dirs, key=lambda path: natural_key(path.name))


def inspect_model_directory(model_dir: Path) -> dict[str, Any]:
    checkpoints = _find_checkpoints(model_dir)
    checkpoint = checkpoints["best"] or checkpoints["last"]
    record: dict[str, Any] = {
        "model_dir": model_dir.name,
        "model_dir_path": relative_to_project(model_dir),
        "checkpoint_best": relative_to_project(checkpoints["best"]),
        "checkpoint_last": relative_to_project(checkpoints["last"]),
        "checkpoint_path": relative_to_project(checkpoint),
        "checkpoint_exists": checkpoint is not None and checkpoint.is_file(),
        "checkpoint_size_bytes": checkpoint.stat().st_size if checkpoint and checkpoint.is_file() else None,
        "checkpoint_sha256": _sha256(checkpoint) if checkpoint and checkpoint.is_file() else None,
        "status": "checkpoint_missing" if checkpoint is None else "ok",
        "architecture": None,
        "task": None,
        "nc": None,
        "class_names": {},
        "imgsz": None,
        "training_config": {},
        "evaluation": None,
        "available_artifacts": [],
    }

    args_path = model_dir / "args.yaml"
    args = _read_yaml(args_path)
    if args:
        record["training_config"] = {
            key: jsonable(args.get(key)) for key in TRAINING_CONFIG_KEYS if key in args
        }
        record["imgsz"] = jsonable(args.get("imgsz"))
    results = _parse_results(model_dir / "results.csv")
    if results is not None:
        record["evaluation"] = results
    record["available_artifacts"] = [
        name for name in ARTIFACT_NAMES if (model_dir / name).is_file()
    ]

    if checkpoint is not None and checkpoint.is_file():
        try:
            from .yolo_detector import checkpoint_metadata

            metadata = checkpoint_metadata(checkpoint)
            record.update(
                {
                    "status": "ok",
                    "architecture": metadata["architecture"],
                    "task": metadata["task"],
                    "nc": metadata["nc"],
                    "class_names": metadata["names"],
                    "depth_multiple": metadata["depth_multiple"],
                    "width_multiple": metadata["width_multiple"],
                    "checkpoint_imgsz": jsonable(metadata.get("imgsz")),
                }
            )
            if record["imgsz"] is None:
                record["imgsz"] = jsonable(metadata.get("imgsz"))
        except Exception as error:
            record["status"] = "load_failed"
            record["load_error"] = f"{type(error).__name__}: {error}"

    return record


def build_inventory(model_dir: str | Path, data_yaml: str | Path | None = None) -> dict[str, Any]:
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    records = [inspect_model_directory(path) for path in _candidate_model_dirs(model_dir)]

    data_yaml_path = Path(data_yaml) if data_yaml is not None else None
    data_config: dict[str, Any] = {
        "path": str(data_yaml_path) if data_yaml_path else None,
        "exists": bool(data_yaml_path and data_yaml_path.is_file()),
        "names": {},
        "nc": None,
        "class_mapping_consistent": None,
        "mismatches": [],
    }
    if data_yaml_path and data_yaml_path.is_file():
        loaded = _read_yaml(data_yaml_path)
        names = loaded.get("names") or {}
        if isinstance(names, list):
            names = {index: value for index, value in enumerate(names)}
        names = {int(key): str(value) for key, value in names.items()}
        data_config["names"] = names
        data_config["nc"] = loaded.get("nc", len(names))
        mismatches = []
        for record in records:
            if record.get("status") != "ok":
                continue
            checkpoint_names = {int(key): str(value) for key, value in (record.get("class_names") or {}).items()}
            if checkpoint_names != names:
                mismatches.append(
                    {
                        "model_dir": record["model_dir"],
                        "checkpoint_names": checkpoint_names,
                        "data_names": names,
                    }
                )
        data_config["class_mapping_consistent"] = not mismatches
        data_config["mismatches"] = mismatches

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_dir": relative_to_project(model_dir),
        "data_yaml": data_config,
        "models": records,
    }


def _inventory_markdown(inventory: dict[str, Any]) -> str:
    lines = [
        "# YOLO Model Inventory",
        "",
        f"- Model directory: `{inventory['model_dir']}`",
        f"- Class mapping source: `{inventory['data_yaml'].get('path')}`",
        f"- Class mapping consistent across checkpoints: `{inventory['data_yaml'].get('class_mapping_consistent')}`",
        "",
        "| Model | Status | Architecture | Classes | Names | imgsz | Epochs | Best mAP50-95 | Checkpoint |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model in inventory["models"]:
        names = ", ".join(
            f"{key}:{value}" for key, value in sorted((model.get("class_names") or {}).items())
        )
        evaluation = model.get("evaluation") or {}
        best_metrics = evaluation.get("best_metrics") or {}
        map_value = best_metrics.get("map50_95")
        lines.append(
            "| {model_dir} | {status} | {architecture} | {nc} | {names} | {imgsz} | {epochs} | {map} | `{checkpoint}` |".format(
                model_dir=model.get("model_dir"),
                status=model.get("status"),
                architecture=model.get("architecture") or "-",
                nc=model.get("nc") if model.get("nc") is not None else "-",
                names=names or "-",
                imgsz=model.get("imgsz") if model.get("imgsz") is not None else "-",
                epochs=evaluation.get("epochs_completed", "-"),
                map=f"{map_value:.4f}" if isinstance(map_value, (int, float)) else "-",
                checkpoint=model.get("checkpoint_path") or "MISSING",
            )
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- `best.pt` is used when present; `last.pt` is used only as a fallback.",
            "- Evaluation metrics come from each run's `results.csv` (training/validation split), not from the 64 homographed images.",
            "- `class_mapping_consistent` compares checkpoint metadata against the actual `data.yaml` names.",
            "",
        ]
    )
    return "\n".join(lines)


def write_inventory(inventory: dict[str, Any], output_dir: str | Path) -> dict[str, str]:
    output_dir = ensure_dir(output_dir)
    json_path = write_json(output_dir / "model_inventory.json", inventory)
    csv_path = write_csv(
        output_dir / "model_inventory.csv",
        inventory["models"],
    )
    markdown_path = output_dir / "model_inventory.md"
    markdown_path.write_text(_inventory_markdown(inventory), encoding="utf-8")
    return {
        "inventory_json": str(json_path),
        "inventory_csv": str(csv_path),
        "inventory_md": str(markdown_path),
    }


def print_inventory(inventory: dict[str, Any]) -> None:
    print(f"Model directory: {inventory['model_dir']}")
    data = inventory.get("data_yaml", {})
    print(
        "Class mapping: "
        f"nc={data.get('nc')} names={data.get('names')} "
        f"consistent={data.get('class_mapping_consistent')}"
    )
    print("")
    print(f"{'model':34s} {'status':18s} {'arch':10s} {'nc':>3s} {'epochs':>6s} {'mAP50-95':>9s}")
    print("-" * 92)
    for model in inventory["models"]:
        evaluation = model.get("evaluation") or {}
        best = (evaluation.get("best_metrics") or {}).get("map50_95")
        print(
            f"{str(model['model_dir']):34s} {str(model['status']):18s} "
            f"{str(model.get('architecture') or '-'):10s} "
            f"{str(model.get('nc') if model.get('nc') is not None else '-'):>3s} "
            f"{str(evaluation.get('epochs_completed', '-')):>6s} "
            f"{(f'{best:.4f}' if isinstance(best, (int, float)) else '-'):>9s}"
        )
