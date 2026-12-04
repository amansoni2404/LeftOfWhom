"""Build held-out spatial and general QA side-effect sets."""

from __future__ import annotations

import argparse
from pathlib import Path

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.seed import set_seed
from leftofwhom.m1_prompting.forest import download
from leftofwhom.m4_steering.env import load_env
from leftofwhom.m4_steering.side_effects import build_side_effect_set, save_side_effects

CONFIG = REPO_ROOT / "configs" / "m4_steering.yaml"


def main() -> None:
    """Build and write dev and test side-effect JSONL files."""
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "processed" / "m4"))
    ap.add_argument("--splits", nargs="+", default=["dev", "test"], choices=["dev", "test"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)
    se_cfg = cfg["side_effects"]

    download()
    out_dir = Path(args.out_dir)

    for split in args.splits:
        n_sp = int(se_cfg[f"n_spatial_{split}"])
        n_gen = int(se_cfg[f"n_general_{split}"])
        items = build_side_effect_set(
            split=split,
            n_spatial=n_sp,
            n_general=n_gen,
            seed=seed,
            dataset_name=se_cfg["general_dataset"],
            config_name=se_cfg["general_config"],
        )
        out_path = save_side_effects(items, out_dir / f"side_effects_{split}.jsonl")
        print(f"wrote {len(items)} items to {out_path}")


if __name__ == "__main__":
    main()
