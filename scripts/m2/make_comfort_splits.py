"""Create the fixed COMFORT dev/test split (COMFORT ships none). Run once; commit data/splits/comfort_*.txt.

Split by reference object, so both facings, all relations and all 36 target positions of an object are in
the same split. Nothing is trained, so dev is small (prompt checks only) and test gets the rest.

    python scripts/m2/make_comfort_splits.py
"""

from __future__ import annotations

import random

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.m2_vlm.comfort import HF_REVISION, load_all, split_key

N_DEV = {"ball": 1, "car": 2}


def main() -> None:
    out = REPO_ROOT / "data" / "splits"
    if any(out.glob("comfort_*.txt")):
        raise SystemExit("COMFORT splits already exist; they are fixed once.")
    seed = load_config()["seed"]
    rng = random.Random(seed)
    keys = sorted({split_key(it) for it in load_all()})
    dev = []
    for group, n in N_DEV.items():
        dev += rng.sample([k for k in keys if k.startswith(group + "/")], n)
    test = [k for k in keys if k not in dev]
    for name, ks in (("dev", dev), ("test", test)):
        (out / f"comfort_{name}.txt").write_text("\n".join(sorted(ks)) + "\n", encoding="utf-8")
    (out / "comfort_README.md").write_text(
        f"COMFORT splits by reference object. seed={seed}, HF revision {HF_REVISION}. "
        f"Created by scripts/m2/make_comfort_splits.py.\n- dev: {len(dev)} objects\n- test: {len(test)} objects\n",
        encoding="utf-8")
    print("dev", sorted(dev), "\ntest", sorted(test))


if __name__ == "__main__":
    main()
