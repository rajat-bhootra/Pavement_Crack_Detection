"""Physical calibration for homographed BEV images.

Pixel measurements are always produced. Physical measurements are only
produced from explicitly configured scales or physical image dimensions; no
default scale is ever assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .utils import finite_or_none

CALIBRATED = "calibrated"
PARTIAL = "partial"
NOT_CALIBRATED = "not_calibrated"


@dataclass
class CalibrationResult:
    image_name: str
    status: str
    scale_x_m_per_px: float | None
    scale_y_m_per_px: float | None
    source: str
    notes: list[str] = field(default_factory=list)
    matched_entry: str | None = None

    @property
    def available(self) -> bool:
        return self.status != NOT_CALIBRATED

    @property
    def isotropic(self) -> bool:
        return (
            self.scale_x_m_per_px is not None
            and self.scale_y_m_per_px is not None
            and math.isclose(
                self.scale_x_m_per_px,
                self.scale_y_m_per_px,
                rel_tol=1e-9,
                abs_tol=0.0,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_name": self.image_name,
            "status": self.status,
            "scale_x_m_per_px": self.scale_x_m_per_px,
            "scale_y_m_per_px": self.scale_y_m_per_px,
            "source": self.source,
            "notes": list(self.notes),
            "matched_entry": self.matched_entry,
            "scale_configured": self.available,
        }


def _positive(value: Any) -> float | None:
    number = finite_or_none(value)
    if number is None or number <= 0:
        return None
    return number


class Calibration:
    """Loads ``calibration.yaml`` and converts pixel measurements."""

    def __init__(self, config: dict[str, Any] | None, config_path: Path | None = None):
        self.config = config or {}
        self.config_path = config_path
        self.default = dict(self.config.get("default") or {})
        self.images = dict(self.config.get("images") or {})
        self.assume_uniform = bool(self.config.get("assume_uniform_pixels", False))

    @classmethod
    def from_file(cls, path: str | Path | None) -> "Calibration":
        path = Path(path) if path is not None else None
        if path is None or not path.is_file():
            return cls({}, path)
        import yaml

        with path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        return cls(config, path)

    def _entry_for(self, image_name: str) -> tuple[dict[str, Any], str | None]:
        stem = Path(image_name).stem
        for key in (image_name, stem, Path(image_name).name):
            if key in self.images:
                entry = dict(self.images[key] or {})
                return {**self.default, **entry}, str(key)
        return dict(self.default), None

    def for_image(
        self,
        image_name: str,
        image_width_px: int | None,
        image_height_px: int | None,
    ) -> CalibrationResult:
        merged, matched = self._entry_for(image_name)
        notes: list[str] = []
        configured_note = merged.get("notes")
        if configured_note:
            notes.append(str(configured_note))

        sx = _positive(merged.get("scale_x_m_per_px"))
        sy = _positive(merged.get("scale_y_m_per_px"))
        isotropic = _positive(merged.get("scale_m_per_px"))
        if isotropic is not None:
            sx = isotropic
            sy = isotropic

        physical_width_m = _positive(merged.get("physical_width_m"))
        physical_height_m = _positive(merged.get("physical_height_m"))

        if physical_width_m is not None:
            if image_width_px:
                derived = physical_width_m / float(image_width_px)
                if sx is None:
                    sx = derived
                    notes.append(
                        f"scale_x derived from physical_width_m={physical_width_m} "
                        f"over image width {image_width_px}px"
                    )
                elif not math.isclose(sx, derived, rel_tol=0.02):
                    notes.append(
                        "physical_width_m conflicts with scale_x_m_per_px; "
                        "explicit scale_x takes precedence"
                    )
            else:
                notes.append("physical_width_m ignored because image width is unknown")

        if physical_height_m is not None:
            if image_height_px:
                derived = physical_height_m / float(image_height_px)
                if sy is None:
                    sy = derived
                    notes.append(
                        f"scale_y derived from physical_height_m={physical_height_m} "
                        f"over image height {image_height_px}px"
                    )
                elif not math.isclose(sy, derived, rel_tol=0.02):
                    notes.append(
                        "physical_height_m conflicts with scale_y_m_per_px; "
                        "explicit scale_y takes precedence"
                    )
            else:
                notes.append("physical_height_m ignored because image height is unknown")

        if self.assume_uniform:
            if sx is None and sy is not None:
                sx = sy
                notes.append("assume_uniform_pixels=true: scale_x copied from scale_y")
            elif sy is None and sx is not None:
                sy = sx
                notes.append("assume_uniform_pixels=true: scale_y copied from scale_x")
        elif (sx is None) != (sy is None):
            notes.append(
                "only one axis has a scale; physical length/area/width are left "
                "null unless assume_uniform_pixels is enabled"
            )

        if sx is None and sy is None:
            status = NOT_CALIBRATED
            notes.append("Scale not calibrated")
        elif sx is not None and sy is not None:
            status = CALIBRATED
        else:
            status = PARTIAL

        source = f"per_image:{matched}" if matched else "default"
        if self.config_path is None:
            source += " (calibration file missing)"
            notes.append("Calibration file not found; pixel-only measurements")

        return CalibrationResult(
            image_name=image_name,
            status=status,
            scale_x_m_per_px=sx,
            scale_y_m_per_px=sy,
            source=source,
            notes=notes,
            matched_entry=matched,
        )

    def convert(
        self,
        measurement: dict[str, Any] | None,
        calibration: CalibrationResult,
    ) -> dict[str, Any]:
        """Add physical fields to a measurement dictionary."""
        measurement = measurement or {}
        result: dict[str, Any] = {
            "calibration_status": calibration.status,
            "calibration_source": calibration.source,
            "calibration_notes": " | ".join(calibration.notes),
            "physical_length_m": None,
            "physical_length_mm": None,
            "physical_main_path_m": None,
            "physical_main_path_mm": None,
            "physical_network_length_m": None,
            "physical_network_length_mm": None,
            "physical_pruned_network_length_m": None,
            "physical_pruned_network_length_mm": None,
            "physical_mean_width_mm": None,
            "physical_median_width_mm": None,
            "physical_max_width_mm": None,
            "physical_min_width_mm": None,
            "physical_p95_width_mm": None,
            "physical_trimmed_mean_width_mm": None,
            "physical_area_m2": None,
            "physical_bbox_width_m": None,
            "physical_bbox_height_m": None,
        }

        if calibration.status == NOT_CALIBRATED:
            return result

        sx = calibration.scale_x_m_per_px
        sy = calibration.scale_y_m_per_px
        area_px = finite_or_none(measurement.get("mask_area_px"))
        bbox_w = finite_or_none(measurement.get("bbox_width_px"))
        bbox_h = finite_or_none(measurement.get("bbox_height_px"))

        if sx is not None and bbox_w is not None:
            result["physical_bbox_width_m"] = bbox_w * sx
        if sy is not None and bbox_h is not None:
            result["physical_bbox_height_m"] = bbox_h * sy

        if sx is None or sy is None:
            # Partial calibration: only axis-aligned bounding dimensions can be
            # converted. Areas, lengths and widths need both axes.
            return result

        if area_px is not None:
            result["physical_area_m2"] = area_px * sx * sy

        network_m = self._calibrated_edge_length(measurement, "skeleton", sx, sy)
        pruned_m = self._calibrated_edge_length(
            measurement, "pruned_network", sx, sy
        )
        main_m = self._calibrated_edge_length(measurement, "main_path", sx, sy)
        if main_m is None:
            main_m = network_m
        if network_m is not None:
            result["physical_network_length_m"] = network_m
            result["physical_network_length_mm"] = network_m * 1000.0
        if pruned_m is not None:
            result["physical_pruned_network_length_m"] = pruned_m
            result["physical_pruned_network_length_mm"] = pruned_m * 1000.0
        if main_m is not None:
            result["physical_length_m"] = main_m
            result["physical_length_mm"] = main_m * 1000.0
            result["physical_main_path_m"] = main_m
            result["physical_main_path_mm"] = main_m * 1000.0

        width_scale_m = (sx + sy) / 2.0
        precomputed_width = False
        for pixel_key, physical_key in (
            ("mean_width_px", "physical_mean_width_mm"),
            ("median_width_px", "physical_median_width_mm"),
            ("max_width_px", "physical_max_width_mm"),
            ("min_width_px", "physical_min_width_mm"),
            ("p95_width_px", "physical_p95_width_mm"),
            ("trimmed_mean_width_px", "physical_trimmed_mean_width_mm"),
        ):
            physical = finite_or_none(measurement.get(physical_key))
            if physical is not None:
                result[physical_key] = physical
                precomputed_width = True
                continue
            pixels = finite_or_none(measurement.get(pixel_key))
            if pixels is not None:
                result[physical_key] = pixels * width_scale_m * 1000.0

        if not math.isclose(sx, sy, rel_tol=1e-9, abs_tol=0.0):
            note = (
                "anisotropic pixels: width uses local normal direction"
                if precomputed_width
                else "anisotropic pixels: width uses mean of X/Y scales"
            )
            result["calibration_notes"] = (
                f"{result['calibration_notes']} | {note}".strip(" |")
            )
        return result

    @staticmethod
    def _calibrated_edge_length(
        measurement: dict[str, Any], prefix: str, sx: float, sy: float
    ) -> float | None:
        horizontal = finite_or_none(measurement.get(f"{prefix}_horizontal_edges"))
        vertical = finite_or_none(measurement.get(f"{prefix}_vertical_edges"))
        diag_pos = finite_or_none(measurement.get(f"{prefix}_diag_pos_edges"))
        diag_neg = finite_or_none(measurement.get(f"{prefix}_diag_neg_edges"))
        if None not in (horizontal, vertical, diag_pos, diag_neg):
            return (
                horizontal * sx
                + vertical * sy
                + (diag_pos + diag_neg) * math.hypot(sx, sy)
            )
        pixel_key = {
            "skeleton": "skeleton_length_px",
            "pruned_network": "pruned_network_length_px",
            "main_path": "main_path_length_px",
        }.get(prefix)
        pixels = finite_or_none(measurement.get(pixel_key)) if pixel_key else None
        if pixels is not None:
            return pixels * ((sx + sy) / 2.0)
        return None

    @staticmethod
    def _calibrated_skeleton_length(
        measurement: dict[str, Any], sx: float, sy: float
    ) -> float | None:
        return Calibration._calibrated_edge_length(measurement, "skeleton", sx, sy)
