"""Extract FoREST train difference-of-means steering directions."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.seed import set_seed
from leftofwhom.m1_prompting.forest import FOREST_COMMIT, download, load_forest
from leftofwhom.m1_prompting.models import TextLLM
from leftofwhom.m4_steering.directions import extract_diff_means, save_directions
from leftofwhom.m4_steering.env import data_root, load_env
from leftofwhom.m4_steering.m3_cross import model_defaults

CONFIG = REPO_ROOT / "configs" / "m4_steering.yaml"


def git_commit() -> str:
    """Return current git HEAD hash or unknown."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    """Compute and save per-layer steering directions on forest_train."""
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--model", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)

    model_id = args.model or cfg["model"]
    default_rev, _ = model_defaults(cfg, model_id)
    revision = args.revision if args.revision is not None else default_rev
    bs = args.batch_size or cfg["batch_size"]["extract"]
    short = model_id.split("/")[-1]

    download()
    items = load_forest("train", subset_size=args.subset, seed=seed)

    llm = TextLLM(model_id, revision=revision, dtype=cfg.get("dtype", "float16"))
    llm.load()

    t0 = time.time()
    directions = extract_diff_means(llm, items, batch_size=bs)
    elapsed = round(time.time() - t0, 1)

    tag = f"forest_train_n{args.subset}" if args.subset else "forest_train"
    out_path = Path(args.out) if args.out else data_root() / "directions" / short / f"{tag}.npz"
    save_directions(out_path, directions)

    meta = {
        **llm.metadata(),
        "split": "train",
        "subset": args.subset,
        "seed": seed,
        "batch_size": bs,
        "n_layers": int(directions["diff_means"].shape[0]),
        "hidden_size": int(directions["diff_means"].shape[1]),
        "n_intrinsic": int(directions["n_intrinsic"]),
        "n_relative": int(directions["n_relative"]),
        "forest_commit": FOREST_COMMIT,
        "repo_commit": git_commit(),
        "seconds": elapsed,
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"saved {out_path} ({meta['n_layers']} layers, intrinsic={meta['n_intrinsic']}, "
        f"relative={meta['n_relative']}, {elapsed} s)"
    )


if __name__ == "__main__":
    main()
