"""M3: export the probe directions M4 needs into a small, shareable folder (CPU, seconds).

    python scripts/m3/export_directions.py                  # all models in configs/m3_probing.yaml
    python scripts/m3/export_directions.py --out some/dir

Reads $M3_DATA/probes/<model>/<dataset>_directions_<target>_<position>.npz (written by probe.py) and
writes results/m3_directions/<model>_<dataset>_<target>_<position>.npz plus index.json.

Layer convention (differs from the probing files on purpose, to match M4's `forest_train.npz`):
  M3 probing files index 0 = embeddings, i = output of decoder block i-1 (HF `hidden_states[i]`).
  The export drops the embeddings, so array row i = output of decoder block i = M4's row i and the
  index M4's steering hook uses (`model.model.layers[i]`). `m3_layer` = i + 1 gives the probing layer.

Contents per file: block_index, m3_layer, W [layers, hidden] (probe weights in raw hidden-state space,
class 1 = intrinsic, 0 = relative), b, diff_means (mean intrinsic - mean relative over the probe's
training items), cos_W_diff_means, norm_W, norm_diff_means, n_train.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from leftofwhom.common.config import REPO_ROOT, load_config

# (dataset, target, position): FoREST-train directions at the answer token are the ones comparable to
# M4's difference of means (same items, same prompt, same position); the synthetic one is a cross-check.
EXPORTS = (
    ("forest", "intended", "answer"),
    ("forest", "implied_all", "answer"),
    ("synthetic", "intended", "answer"),
)


def export_one(src: Path, dst: Path) -> dict:
    z = np.load(src)
    layers = z["layers"]
    keep = layers >= 1                       # drop the embedding layer
    W, dm = z["W"][keep], z["diff_means"][keep]
    nW, nD = np.linalg.norm(W, axis=1), np.linalg.norm(dm, axis=1)
    cos = (W * dm).sum(1) / np.maximum(nW * nD, 1e-12)
    m3_layer = layers[keep]
    np.savez_compressed(dst, block_index=(m3_layer - 1).astype(np.int32), m3_layer=m3_layer.astype(np.int32),
                        W=W.astype(np.float32), b=z["b"][keep].astype(np.float32),
                        diff_means=dm.astype(np.float32), cos_W_diff_means=cos.astype(np.float32),
                        norm_W=nW.astype(np.float32), norm_diff_means=nD.astype(np.float32),
                        n_train=z["n"][keep].astype(np.int32), label_1="intrinsic", label_0="relative")
    return dict(file=dst.name, layers=int(keep.sum()), hidden=int(W.shape[1]),
                n_train=int(z["n"][keep][0]), mean_cos_W_diff_means=round(float(cos.mean()), 3),
                size_mb=round(dst.stat().st_size / 1e6, 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "m3_directions"))
    ap.add_argument("--data", default=os.environ.get("M3_DATA"), help="defaults to $M3_DATA")
    args = ap.parse_args()
    if not args.data:
        raise SystemExit("set M3_DATA (source scripts/m3/slurm/env.sh) or pass --data")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(REPO_ROOT / "configs" / "m3_probing.yaml")
    index = []
    for m in cfg["models"]:
        short = m["id"].split("/")[-1]
        for dataset, target, position in EXPORTS:
            src = Path(args.data) / "probes" / short / f"{dataset}_directions_{target}_{position}.npz"
            if not src.exists():
                print(f"missing {src}")
                continue
            info = export_one(src, out / f"{short}_{dataset}_{target}_{position}.npz")
            index.append(dict(model=m["id"], revision=m["revision"], dataset=dataset, target=target,
                              position=position, **info))
            print(info)
    (out / "index.json").write_text(json.dumps(
        dict(layer_convention="row i = output of decoder block i (hidden_states[i+1]); m3_layer = i + 1",
             sign="positive = intrinsic, negative = relative",
             trained_on={"forest": "forest_train (clear items, relatum with an intrinsic front)",
                         "synthetic": "synthetic set (all cued items with a front)"},
             files=index), indent=2), encoding="utf-8")
    print(f"{len(index)} files -> {out}")


if __name__ == "__main__":
    main()
