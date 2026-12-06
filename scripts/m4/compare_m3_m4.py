"""Compare M4 difference-of-means vectors with M3 probe directions."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.results import results_path
from leftofwhom.m4_steering.directions import load_directions
from leftofwhom.m4_steering.env import data_root, load_env
from leftofwhom.m4_steering.m3_cross import cosine_curve, load_m3_direction

CONFIG = REPO_ROOT / "configs" / "m4_steering.yaml"


def git_commit() -> str:
    """Return current git HEAD hash or unknown."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    """Compute per-layer cosine similarities between M4 and M3 directions."""
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--model", default=None)
    ap.add_argument("--m4-directions", default=None)
    ap.add_argument("--m3-dir", default=None)
    ap.add_argument("--git-ref", default="origin/m3")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model_id = args.model or cfg["model"]
    short = model_id.split("/")[-1]

    m4_path = Path(args.m4_directions) if args.m4_directions else data_root() / "directions" / short / "forest_train.npz"
    m4 = load_directions(m4_path) if m4_path.exists() else None

    rows: list[dict] = []
    summary: dict[str, dict] = {}
    for dataset, target in cfg["m3_cross"]["sources"]:
        m3 = load_m3_direction(short, dataset, target, m3_dir=args.m3_dir, git_ref=args.git_ref)
        w = m3["W"]
        m3_dm = m3["diff_means"]
        cos_w_m3dm = cosine_curve(w, m3_dm)

        if m4 is not None:
            m4_dm = m4["diff_means"]
            cos_w_m4dm = cosine_curve(w, m4_dm)
            cos_m3dm_m4dm = cosine_curve(m3_dm, m4_dm)
            norm_m4 = np.linalg.norm(m4_dm, axis=-1)
        else:
            cos_w_m4dm = np.full(w.shape[0], np.nan, dtype=np.float32)
            cos_m3dm_m4dm = np.full(w.shape[0], np.nan, dtype=np.float32)
            norm_m4 = np.full(w.shape[0], np.nan, dtype=np.float32)

        for layer in range(w.shape[0]):
            rows.append(
                {
                    "model": model_id,
                    "m3_dataset": dataset,
                    "m3_target": target,
                    "layer": int(layer),
                    "m3_layer": int(m3["m3_layer"][layer]),
                    "cos_m3_W_vs_m4_dm": round(float(cos_w_m4dm[layer]), 4),
                    "cos_m3_dm_vs_m4_dm": round(float(cos_m3dm_m4dm[layer]), 4),
                    "cos_m3_W_vs_m3_dm": round(float(cos_w_m3dm[layer]), 4),
                    "norm_m4_dm": round(float(norm_m4[layer]), 4),
                    "norm_m3_W": round(float(m3["norm_W"][layer]), 4),
                    "norm_m3_dm": round(float(m3["norm_diff_means"][layer]), 4),
                }
            )

        summary[f"{dataset}_{target}"] = {
            "mean_cos_m3_W_vs_m4_dm": round(float(np.nanmean(cos_w_m4dm)), 4),
            "max_cos_m3_W_vs_m4_dm": round(float(np.nanmax(cos_w_m4dm)), 4),
            "layer_at_max": int(np.nanargmax(cos_w_m4dm)) if m4 is not None else None,
            "mean_cos_m3_W_vs_m3_dm": round(float(np.mean(cos_w_m3dm)), 4),
        }

    out_csv = _write_csv(rows, results_path("m4", "m3_cosine", short))
    meta = {
        "model": model_id,
        "m4_directions": str(m4_path) if m4 is not None else None,
        "git_ref": args.git_ref,
        "summary": summary,
        "repo_commit": git_commit(),
    }
    out_csv.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out_csv}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
