"""Environment loading for cluster paths and tokens."""

from __future__ import annotations

import os
from pathlib import Path

from ..common.config import REPO_ROOT


def load_env(env_path: str | Path | None = None) -> dict[str, str]:
    """Load key-value pairs from a dotenv file without overwriting existing env vars."""
    path = Path(env_path) if env_path is not None else REPO_ROOT / ".env"
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)
            loaded[key] = val
    return loaded


def data_root() -> Path:
    """Return the M4 scratch/data directory."""
    val = os.environ.get("M4_DATA", "").strip()
    return Path(val) if val else REPO_ROOT / "data" / "processed" / "m4"
