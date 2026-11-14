"""M1: run one model x prompt variant on FoREST and write results/m1_<experiment>_<model>.csv.

Example:
    python scripts/m1/run_eval.py --model <hf-id> --variant standard --subset 50
"""

from __future__ import annotations

import argparse

from leftofwhom.common.config import load_config
from leftofwhom.common.results import results_path, write_results
from leftofwhom.common.seed import set_seed
from leftofwhom.m1_prompting.forest import load_forest
from leftofwhom.m1_prompting.models import TextLLM
from leftofwhom.m1_prompting.prompts import build_prompt


def parse_answer(raw: str) -> str:
    """TODO: map raw generation to an answer in FoREST's label space."""
    return raw.strip().split("\n")[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/m1_prompting.yaml")
    p.add_argument("--model", required=True)
    p.add_argument("--variant", default="standard")
    p.add_argument("--split", default=None)
    p.add_argument("--subset", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    if not isinstance(seed, int):
        raise SystemExit("Set `seed` in configs/shared.yaml first (still TBD).")
    set_seed(seed)

    split = args.split or cfg["split"]
    items = load_forest(split, args.subset or cfg.get("subset_size"))
    llm = TextLLM(args.model, dtype=cfg.get("dtype", "float16"))
    gen = cfg.get("generation", {})

    rows = []
    for it in items:
        raw = llm.generate(build_prompt(args.variant, it.context, it.question), **gen)
        rows.append(dict(
            model=args.model, item_id=it.item_id, frame=it.frame, object_type=it.object_type,
            prediction=parse_answer(raw), gold=it.gold,
            split=split, prompt_variant=args.variant, seed=seed, raw_output=raw,
        ))

    experiment = f"{cfg['experiment']}_{args.variant}"
    out = write_results(rows, results_path("m1", experiment, args.model.split("/")[-1]))
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
