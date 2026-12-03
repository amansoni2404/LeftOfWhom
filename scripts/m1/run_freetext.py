"""M1 robustness check: standard prompt with a short free-text answer instead of forced choice.

Same items, same user prompt; the model generates greedily with no "Answer:" prefix and the reply is
parsed strictly (parsing.py). Unparsed replies count as wrong and are reported.
Writes results/m1_freetext_standard_<split>_<model>.csv + .meta.json. Existing outputs are skipped.

    python scripts/m1/run_freetext.py --split test            # all models in configs/m1_prompting.yaml
    python scripts/m1/run_freetext.py --split dev --subset 50 --models Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import torch
from tqdm import tqdm

from run_eval import batched, git_commit

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.results import results_path, write_results
from leftofwhom.common.seed import set_seed
from leftofwhom.m1_prompting import prompts as P
from leftofwhom.m1_prompting.forest import FOREST_COMMIT, load_forest
from leftofwhom.m1_prompting.models import TextLLM
from leftofwhom.m1_prompting.parsing import UNPARSED, parse_free_text

MAX_NEW_TOKENS = 24


def run(model: str, items, cfg: dict, split: str, subset: int | None) -> None:
    experiment = f"freetext_standard_{split}" + (f"_n{subset}" if subset else "")
    out = results_path("m1", experiment, model.split("/")[-1])
    if out.exists():
        print(f"skip {out.name}: already exists")
        return
    llm = TextLLM(model, dtype=cfg.get("dtype", "float16"))
    llm.load()
    rows, t0 = [], time.time()
    for batch in tqdm(list(batched(items, cfg["batch_size"]["generate"])), desc=model.split("/")[-1]):
        prompts = [llm.format_chat(P.user_message("standard", i.context, i.question, i.obj2)) for i in batch]
        for it, raw in zip(batch, llm.generate(prompts, MAX_NEW_TOKENS)):
            pred = parse_free_text(raw)
            rows.append(dict(
                model=model, item_id=it.item_id, frame=it.frame, object_type=it.object_type,
                prediction=pred, gold="|".join(it.gold_answers), split=split,
                prompt_variant="standard_freetext", seed=cfg["seed"], raw_output=raw,
                correct=int(pred in it.gold_answers), implied_frame=it.implied_frame(pred),
                cue=it.cue, perspective=it.perspective,
            ))
    write_results(rows, out)
    meta = dict(llm.metadata(), variant="standard_freetext", prompt_version=P.PROMPT_VERSION, split=split,
                n_items=len(rows), max_new_tokens=MAX_NEW_TOKENS, seed=cfg["seed"],
                forest_commit=FOREST_COMMIT, repo_commit=git_commit(), seconds=round(time.time() - t0, 1),
                parse_rate=sum(r["prediction"] != UNPARSED for r in rows) / len(rows),
                accuracy=sum(r["correct"] for r in rows) / len(rows))
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {out} (parsed {meta['parse_rate']:.3f}, accuracy {meta['accuracy']:.3f})")
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--subset", type=int, default=None)
    args = p.parse_args()
    cfg = load_config(REPO_ROOT / "configs" / "m1_prompting.yaml")
    set_seed(cfg["seed"])
    items = load_forest(args.split, args.subset, seed=cfg["seed"])
    for model in args.models or cfg["models"]:
        run(model, items, cfg, args.split, args.subset)


if __name__ == "__main__":
    main()
