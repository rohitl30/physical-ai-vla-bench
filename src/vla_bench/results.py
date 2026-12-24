"""Standardized JSONL persistence, schema validation, and run comparison."""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vla_bench.specs import DEFAULT_REPO_ROOT

DEFAULT_RESULTS_DIR = DEFAULT_REPO_ROOT / "results"


def build_run_metadata() -> dict[str, Any]:
    """Capture non-sensitive runtime metadata for reproducibility."""
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    """Write benchmark records to a UTF-8 JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=False) + "\n")
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read benchmark records from a UTF-8 JSONL file."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def load_all_results(results_dir: Path = DEFAULT_RESULTS_DIR) -> list[dict[str, Any]]:
    """Aggregate all JSONL benchmark records from results_dir."""
    directory = Path(results_dir)
    if not directory.exists():
        return []
    records: list[dict[str, Any]] = []
    for jsonl_file in sorted(directory.glob("*.jsonl")):
        for rec in read_jsonl(jsonl_file):
            rec_with_src = dict(rec)
            rec_with_src.setdefault("source_file", jsonl_file.name)
            records.append(rec_with_src)
    return records


def summarize_by_kind(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group benchmark records by `record_type`."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        key = str(rec.get("record_type", rec.get("benchmark_scope", "unknown")))
        grouped.setdefault(key, []).append(rec)
    return grouped
