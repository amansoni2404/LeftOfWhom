"""M3: write the synthetic frame-of-reference set to a file and print its composition.

    python scripts/m3/make_synthetic.py            # -> data/processed/m3/synthetic_v1.jsonl

Extraction regenerates the same items in memory (generation is deterministic), so this file is for
inspection and for releasing the set.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.m3_probing import synthetic as S

CONFIG = REPO_ROOT / "configs" / "m3_probing.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(CONFIG)
    seed, per_scene = cfg["seed"], cfg["synthetic"]["phrasings_per_scene"]
    items = S.generate(seed, per_scene)
    out = args.out or REPO_ROOT / "data" / "processed" / "m3" / f"synthetic_{S.GENERATOR_VERSION}.jsonl"
    path = S.save(items, out)
    meta = dict(generator_version=S.GENERATOR_VERSION, seed=seed, phrasings_per_scene=per_scene,
                n_items=len(items), n_scenes=len({it.scene_id for it in items}))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"wrote {len(items)} items to {path}")
    print("by object_type x cue_frame:", dict(Counter((it.object_type, it.cue_frame) for it in items)))
    front = [it for it in items if it.object_type == "with_intrinsic_front"]
    print("with-front items whose answer reveals the frame:",
          sum(it.distinguishable for it in front), "of", len(front))
    for it in items[:3] + [it for it in items if it.object_type == "without_intrinsic_front"][:1]:
        print(f"\n[{it.item_id}] frame={it.frame} gold={it.gold_answers}\n  {it.context}\n  {it.question}")


if __name__ == "__main__":
    main()
