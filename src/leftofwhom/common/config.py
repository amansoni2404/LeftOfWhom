"""Load the shared config, optionally merged with a member config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SHARED_CONFIG = REPO_ROOT / "configs" / "shared.yaml"


def load_config(member_config: str | Path | None = None) -> dict[str, Any]:
    """Return shared.yaml, with keys from `member_config` layered on top."""
    with open(SHARED_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if member_config is not None:
        with open(member_config, encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f) or {})
    return cfg
