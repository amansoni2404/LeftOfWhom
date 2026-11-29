"""Create fixed FoREST train/dev/test splits (FoREST ships no dev split).

Splits are by scenario (a FoREST id without its _front/_left/... suffix), so all orientations and
both question perspectives of one scene land in the same split. Shuffled separately within the
A-split (ambiguous) and C-split (clear) scenarios so both are split in the same proportions.

PROPOSAL FOR THE TEAM: M3 and M4 also use FoREST, so agree on the seed and ratios once, run this
once, and commit data/splits/forest_*.txt. Do not regenerate afterwards.

    python scripts/m1/make_forest_splits.py --seed <shared seed>
"""

from __future__ import annotations

import argparse
import random

from leftofwhom.common.config import REPO_ROOT
from leftofwhom.m1_prompting.forest import FOREST_COMMIT, download, load_all


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ratios", type=float, nargs=3, default=(0.6, 0.2, 0.2), metavar=("TRAIN", "DEV", "TEST"))
    p.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = p.parse_args()

    out_dir = REPO_ROOT / "data" / "splits"
    if any(out_dir.glob("forest_*.txt")) and not args.force:
        raise SystemExit("FoREST splits already exist; they are fixed once. Use --force only if the team agrees.")

    download()
    scenarios: dict[str, set[str]] = {"ambiguous": set(), "clear": set()}
    for it in load_all():
        scenarios[it.cue].add(it.scenario_id)

    rng = random.Random(args.seed)
    splits = {"train": [], "dev": [], "test": []}
    for cue in sorted(scenarios):
        ids = sorted(scenarios[cue])
        rng.shuffle(ids)
        n_train = round(args.ratios[0] * len(ids))
        n_dev = round(args.ratios[1] * len(ids))
        splits["train"] += ids[:n_train]
        splits["dev"] += ids[n_train : n_train + n_dev]
        splits["test"] += ids[n_train + n_dev :]

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        (out_dir / f"forest_{name}.txt").write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8")
    (out_dir / "forest_README.md").write_text(
        f"FoREST splits by scenario id. seed={args.seed}, ratios={tuple(args.ratios)}, "
        f"FoREST commit {FOREST_COMMIT}. Created by scripts/m1/make_forest_splits.py.\n"
        + "".join(f"- {k}: {len(v)} scenarios\n" for k, v in splits.items()),
        encoding="utf-8",
    )
    print({k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
