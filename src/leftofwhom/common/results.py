"""Shared results CSV format (PROJECT_CONTEXT.md section 5)."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from .config import REPO_ROOT

REQUIRED_COLUMNS = ("model", "item_id", "frame", "object_type", "prediction", "gold")
OPTIONAL_COLUMNS = ("split", "prompt_variant", "seed", "mode", "raw_output")
MEMBERS = ("m1", "m2", "m3", "m4")


def results_path(member: str, experiment: str, model: str) -> Path:
    """results/<member>_<experiment>_<model>.csv, with a filesystem-safe model name."""
    if member not in MEMBERS:
        raise ValueError(f"member must be one of {MEMBERS}, got {member!r}")
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    return REPO_ROOT / "results" / f"{member}_{experiment}_{safe_model}.csv"


def write_results(rows: Iterable[Mapping[str, object]], path: str | Path) -> Path:
    """Write rows to CSV, failing if any required column is missing.

    Column order: required columns, then known optional ones, then any extras.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("no rows to write")
    keys: list[str] = []
    for row in rows:
        missing = [c for c in REQUIRED_COLUMNS if c not in row]
        if missing:
            raise ValueError(f"row {row.get('item_id')!r} missing required columns: {missing}")
        for k in row:
            if k not in keys:
                keys.append(k)
    ordered = list(REQUIRED_COLUMNS)
    ordered += [c for c in OPTIONAL_COLUMNS if c in keys]
    ordered += [c for c in keys if c not in ordered]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ordered, restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_results(path: str | Path) -> list[dict[str, str]]:
    """Read a results CSV and check its header."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} missing required columns: {missing}")
        return list(reader)
