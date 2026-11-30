"""M1: run one model x prompt variant on a FoREST split.

Writes results/m1_<experiment>_<variant>_<split>_<model>.csv (+ a .meta.json next to it).

    python scripts/m1/run_eval.py --model Qwen/Qwen2.5-7B-Instruct --variant standard --split dev --subset 50
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

from tqdm import tqdm

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.results import results_path, write_results
from leftofwhom.common.seed import set_seed
from leftofwhom.m1_prompting import prompts as P
from leftofwhom.m1_prompting.forest import FOREST_COMMIT, load_forest
from leftofwhom.m1_prompting.models import TextLLM


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "m1_prompting.yaml"))
    p.add_argument("--model", required=True, help="Hugging Face model id")
    p.add_argument("--revision", default=None, help="HF revision/commit to pin")
    p.add_argument("--variant", default="standard", choices=list(P.USER_TEMPLATES))
    p.add_argument("--split", default=None, help="train|dev|test (default from config)")
    p.add_argument("--subset", type=int, default=None, help="random subset size for quick checks")
    p.add_argument("--tag", default="", help="optional suffix for the output file name")
    args = p.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed")
    if not isinstance(seed, int):
        raise SystemExit("Set an integer `seed` in configs/shared.yaml first (still TBD).")
    set_seed(seed)

    split = args.split or cfg["split"]
    items = load_forest(split, args.subset or cfg.get("subset_size"), seed=seed)
    gen_cfg, bs = cfg["generation"], cfg["batch_size"]

    short = args.model.split("/")[-1]
    experiment = f"forest_{args.variant}_{split}" + (f"_{args.tag}" if args.tag else "")
    if args.subset:
        experiment += f"_n{args.subset}"
    out_path = results_path("m1", experiment, short)

    # Resume: rows finished by an earlier (timed-out) job are kept in a .partial.jsonl file.
    partial = out_path.with_suffix(".partial.jsonl")
    rows = []
    if partial.exists():
        rows = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines() if line]
        done = {r["item_id"] for r in rows}
        items = [it for it in items if it.item_id not in done]
        print(f"resuming: {len(rows)} rows already done, {len(items)} to go")

    llm = TextLLM(args.model, revision=args.revision, dtype=cfg.get("dtype", "float16"))
    llm.load()

    reasoning = args.variant in P.REASONING_VARIANTS
    t0 = time.time()
    for batch in tqdm(list(batched(items, bs["generate"] if reasoning else bs["score"])), desc=args.variant):
        new_rows = []
        users = [P.user_message(args.variant, it.context, it.question, it.obj2) for it in batch]
        if reasoning:
            raws = llm.generate([llm.format_chat(u) for u in users], gen_cfg["max_new_tokens"])
            prefixes = [llm.format_chat(u, r.rstrip() + P.FINAL_PREFIX) for u, r in zip(users, raws)]
        else:
            raws = [""] * len(batch)
            prefixes = [llm.format_chat(u, P.ANSWER_PREFIX) for u in users]

        scores = []
        for chunk in batched(prefixes, bs["score"]):
            scores += llm.score_options(chunk, P.OPTIONS)

        for it, raw, sc in zip(batch, raws, scores):
            pred = P.OPTIONS[max(range(len(sc)), key=sc.__getitem__)]
            new_rows.append(dict(
                model=args.model, item_id=it.item_id, frame=it.frame, object_type=it.object_type,
                prediction=pred, gold="|".join(it.gold_answers),
                split=split, prompt_variant=args.variant, seed=seed, raw_output=raw,
                correct=int(pred in it.gold_answers),
                implied_frame=it.implied_frame(pred),
                stated_frame=P.stated_frame(raw, it.obj2) if args.variant == "viewpoint_first" else "",
                cue=it.cue, perspective=it.perspective, obj2_dir=it.obj2_dir,
                forest_labels="|".join(it.forest_labels),
                answer_if_relative=it.frame_answers.get("relative") or "",
                answer_if_intrinsic=it.frame_answers.get("intrinsic") or "",
                option_logprobs=json.dumps(dict(zip(P.OPTIONS, (round(s, 4) for s in sc)))),
            ))
        with open(partial, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in new_rows)
        rows += new_rows

    out = write_results(rows, out_path)
    partial.unlink(missing_ok=True)
    meta = dict(
        llm.metadata(), variant=args.variant, prompt_version=P.PROMPT_VERSION, split=split,
        n_items=len(rows), subset=args.subset, seed=seed, generation=gen_cfg,
        forest_commit=FOREST_COMMIT, repo_commit=git_commit(),
        seconds_last_job=round(time.time() - t0, 1),
        accuracy=round(sum(int(r["correct"]) for r in rows) / max(len(rows), 1), 4),
    )
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {out}  (accuracy {meta['accuracy']}, {meta['seconds_last_job']} s)")


if __name__ == "__main__":
    main()
