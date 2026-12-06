"""Load M3 probe directions and compare with M4 steering vectors."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import numpy as np

from ..common.config import REPO_ROOT


def model_defaults(cfg: dict, model_id: str) -> tuple[str | None, list[int]]:
    """Return pinned revision and default sweep layers for a model id."""
    entry = cfg.get("models", {}).get(model_id, {})
    rev = entry.get("revision") if entry else cfg.get("revision")
    layers = entry.get("layers") if entry else cfg["sweep"]["layers"]
    return rev, [int(x) for x in layers]


def load_m3_direction(
    model_short: str,
    dataset: str,
    target: str,
    position: str = "answer",
    m3_dir: str | Path | None = None,
    git_ref: str = "origin/m3",
) -> dict[str, np.ndarray]:
    """Load an exported M3 direction npz from disk or git ref."""
    filename = f"{model_short}_{dataset}_{target}_{position}.npz"
    local_root = Path(m3_dir) if m3_dir is not None else REPO_ROOT / "results" / "m3_directions"
    local_path = local_root / filename
    if local_path.exists():
        with np.load(local_path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}

    raw = subprocess.check_output(
        ["git", "show", f"{git_ref}:results/m3_directions/{filename}"],
        cwd=REPO_ROOT,
    )
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def cosine_curve(vecs_a: np.ndarray, vecs_b: np.ndarray) -> np.ndarray:
    """Compute per-layer cosine similarity between two [layers, hidden] matrices."""
    a = vecs_a.astype(np.float64)
    b = vecs_b.astype(np.float64)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = np.maximum(na * nb, 1e-12)
    return ((a * b).sum(axis=-1) / denom).astype(np.float32)


def matched_direction(
    vec: np.ndarray,
    target_norm: float | None = None,
) -> np.ndarray:
    """Return unit-normalized vector, optionally scaled to target_norm."""
    v = vec.astype(np.float32)
    norm = float(np.linalg.norm(v))
    if norm > 0.0:
        v = v / norm
    if target_norm is not None:
        v = v * float(target_norm)
    return v
