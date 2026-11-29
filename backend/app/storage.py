"""Per-analysis filesystem isolation and metadata persistence."""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ANALYSES_ROOT, SUPPORTED_EXTENSIONS, ensure_directories
from .utils import read_json, utc_now, write_json_atomic

ANALYSIS_FILE = "analysis.json"
ORIGINAL_STEM = "original"


class AnalysisNotFoundError(KeyError):
    pass


def _validated_id(analysis_id: str) -> str:
    try:
        parsed = uuid.UUID(str(analysis_id))
    except (ValueError, AttributeError, TypeError) as error:
        raise AnalysisNotFoundError(analysis_id) from error
    return str(parsed)


class AnalysisStore:
    """Stores each analysis in its own directory keyed by a UUID."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else ANALYSES_ROOT
        ensure_directories()
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self) -> tuple[str, Path]:
        analysis_id = str(uuid.uuid4())
        directory = self.root / analysis_id
        directory.mkdir(parents=True, exist_ok=False)
        return analysis_id, directory

    def directory(self, analysis_id: str) -> Path:
        directory = self.root / _validated_id(analysis_id)
        if not directory.is_dir():
            raise AnalysisNotFoundError(analysis_id)
        return directory

    def path(self, analysis_id: str, *parts: str) -> Path:
        directory = self.directory(analysis_id)
        target = directory.joinpath(*parts).resolve()
        if directory.resolve() not in target.parents and target != directory.resolve():
            raise ValueError("Invalid analysis path")
        return target

    def exists(self, analysis_id: str) -> bool:
        try:
            self.directory(analysis_id)
            return True
        except AnalysisNotFoundError:
            return False

    def save_original(self, analysis_id: str, data: bytes, extension: str) -> Path:
        extension = extension.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {extension}")
        directory = self.directory(analysis_id)
        for existing in directory.glob(f"{ORIGINAL_STEM}.*"):
            existing.unlink(missing_ok=True)
        target = directory / f"{ORIGINAL_STEM}{extension}"
        target.write_bytes(data)
        return target

    def original_path(self, analysis_id: str) -> Path:
        directory = self.directory(analysis_id)
        matches = sorted(directory.glob(f"{ORIGINAL_STEM}.*"))
        if not matches:
            raise FileNotFoundError("Original image is missing")
        return matches[0]

    def write_analysis(self, analysis_id: str, data: dict[str, Any]) -> Path:
        data = dict(data)
        data["analysis_id"] = _validated_id(analysis_id)
        data["updated_at"] = utc_now()
        return write_json_atomic(self.path(analysis_id, ANALYSIS_FILE), data)

    def read_analysis(self, analysis_id: str) -> dict[str, Any]:
        path = self.path(analysis_id, ANALYSIS_FILE)
        if not path.is_file():
            raise AnalysisNotFoundError(analysis_id)
        return read_json(path)

    def update_analysis(self, analysis_id: str, **updates: Any) -> dict[str, Any]:
        data = self.read_analysis(analysis_id)
        data.update(updates)
        self.write_analysis(analysis_id, data)
        return data

    def list_analyses(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return records
        for directory in self.root.iterdir():
            if not directory.is_dir():
                continue
            path = directory / ANALYSIS_FILE
            if not path.is_file():
                continue
            try:
                record = read_json(path)
            except (OSError, ValueError):
                continue
            records.append(record)
        records.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
        return records

    def delete(self, analysis_id: str) -> None:
        directory = self.directory(analysis_id)
        shutil.rmtree(directory, ignore_errors=True)

    def cleanup_expired(self, retention_days: int) -> int:
        if retention_days <= 0:
            return 0
        cutoff = datetime.now(timezone.utc).timestamp() - retention_days * 86400
        removed = 0
        if not self.root.is_dir():
            return 0
        for directory in self.root.iterdir():
            if not directory.is_dir():
                continue
            try:
                modified = directory.stat().st_mtime
            except OSError:
                continue
            if modified < cutoff:
                shutil.rmtree(directory, ignore_errors=True)
                removed += 1
        return removed


store = AnalysisStore()
