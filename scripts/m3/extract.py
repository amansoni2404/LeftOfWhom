"""M3: extract hidden states (every layer, three positions) and the model's own answers.

    python scripts/m3/extract.py --model Qwen/Qwen2.5-7B-Instruct --subset 64             # smoke test
    python scripts/m3/extract.py --model Qwen/Qwen2.5-7B-Instruct                         # synthetic set
    python scripts/m3/extract.py --model Qwen/Qwen2.5-7B-Instruct --dataset forest_test   # FoREST test split
    python scripts/m3/extract.py --model Qwen/Qwen2.5-7B-Instruct --add-position question_end  # one more position

Datasets: synthetic | forest_train | forest_test (FoREST dev is reserved for M4's steering tuning).

Writes under $M3_DATA/hidden/<model>/<dataset>[_n<subset>]/ (personal scratch):
  answer.npy, context_end.npy, question_end.npy
                               float16 [n_items, n_layers + 1, hidden]; row i <-> rows.csv row i.
                               Layer index 0 = embeddings (transformers `output_hidden_states`).
  rows.csv                     item labels + the model's answer
  meta.json                    written last: its presence marks a complete run
and results/m3_<dataset>[_n<subset>]_<model>.csv (+ .meta.json) in the shared results format.

For forest_test, the model's answers are also compared item by item with M1's `standard` run
(results/m1_forest_standard_test_<model>.csv): same prompt and scoring, so they should agree.

--add-position NAME adds one more position to an extraction that is already complete (it re-runs the
forward passes but writes only NAME.npy and updates meta.json; rows.csv and results/ are untouched).
The model's answers from the new pass are compared with rows.csv as a determinism check.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.results import read_results, results_path, write_results
from leftofwhom.common.seed import set_seed
from leftofwhom.m1_prompting import prompts as P
from leftofwhom.m1_prompting.models import TextLLM
from leftofwhom.m3_probing import datasets as D
from leftofwhom.m3_probing import extract as X
from leftofwhom.m3_probing import synthetic as S

CONFIG = REPO_ROOT / "configs" / "m3_probing.yaml"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def summarize(rows: list[dict]) -> None:
    # Synthetic rows are grouped by the cue in the context; FoREST rows by FoREST's intended frame.
    key = "cue_frame" if "cue_frame" in rows[0] else "frame"

    def acc(rs):
        return f"{sum(r['correct'] for r in rs) / len(rs):.3f} (n={len(rs)})" if rs else "n/a"

    print(f"\naccuracy by {key} x object_type:")
    for k in sorted({(r[key], r["object_type"]) for r in rows}):
        print(f"  {k}: {acc([r for r in rows if (r[key], r['object_type']) == k])}")
    reveal = [r for r in rows if r["distinguishable"]]
    print(f"implied frame on items whose answer reveals the frame ({key} x question perspective):")
    for g in sorted({r[key] for r in reveal}):
        for persp in ("camera", "relatum"):
            c = Counter(r["implied_frame"] for r in reveal if r[key] == g and r["perspective"] == persp)
            if c:
                print(f"  {g:9s} {persp:7s} {dict(c)}")


def compare_with_m1(rows: list[dict], short: str) -> dict | None:
    """Item-level agreement with M1's standard-prompt predictions on the same items."""
    path = results_path("m1", "forest_standard_test", short)
    if not path.exists():
        print(f"\nno M1 file to compare with ({path.name})")
        return None
    m1 = {r["item_id"]: r for r in read_results(path)}
    common = [r for r in rows if r["item_id"] in m1]
    if not common:
        return None
    out = dict(
        m1_file=path.name, n_common=len(common),
        agreement=round(sum(r["prediction"] == m1[r["item_id"]]["prediction"] for r in common) / len(common), 4),
        m3_accuracy=round(sum(r["correct"] for r in common) / len(common), 4),
        m1_accuracy=round(sum(int(m1[r["item_id"]]["correct"]) for r in common) / len(common), 4),
    )
    print(f"\nagreement with M1 on {out['n_common']} items: {out['agreement']:.4f} "
          f"(accuracy M3 {out['m3_accuracy']:.4f} vs M1 {out['m1_accuracy']:.4f})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id from configs/m3_probing.yaml")
    ap.add_argument("--revision", default=None, help="override the revision pinned in the config")
    ap.add_argument("--dataset", default="synthetic", choices=D.DATASETS)
    ap.add_argument("--subset", type=int, default=None, help="random subset size for smoke tests")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--add-position", default=None, choices=X.POSITIONS,
                    help="add this position to a complete extraction (writes only NAME.npy)")
    args = ap.parse_args()

    cfg = load_config(CONFIG)
    seed = cfg["seed"]
    set_seed(seed)
    revisions = {m["id"]: m.get("revision") for m in cfg["models"]}
    if args.model not in revisions and not args.revision:
        raise SystemExit(f"{args.model} is not in {CONFIG.name}; add it or pass --revision")
    revision = args.revision or revisions.get(args.model)
    bs = args.batch_size or cfg["extraction"]["batch_size"]
    if not os.environ.get("M3_DATA"):
        raise SystemExit("M3_DATA is not set (source scripts/m3/slurm/env.sh)")

    items = D.load_items(args.dataset, seed, cfg["synthetic"]["phrasings_per_scene"])
    if args.subset:
        keep = sorted(random.Random(seed).sample(range(len(items)), args.subset))
        items = [items[i] for i in keep]
    short = args.model.split("/")[-1]
    tag = args.dataset + (f"_n{args.subset}" if args.subset else "")
    out_dir = Path(os.environ["M3_DATA"]) / "hidden" / short / tag
    if args.add_position:
        if not (out_dir / "meta.json").exists():
            raise SystemExit(f"{out_dir} has no complete extraction to add a position to")
        if (out_dir / f"{args.add_position}.npy").exists() and not args.overwrite:
            raise SystemExit(f"{args.add_position}.npy already exists; pass --overwrite to redo it")
        positions = (args.add_position,)
    else:
        if (out_dir / "meta.json").exists() and not args.overwrite:
            raise SystemExit(f"{out_dir} already complete; pass --overwrite to redo it")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "meta.json").unlink(missing_ok=True)
        positions = X.POSITIONS
    print(f"{len(items)} items -> {out_dir}  (model {args.model} @ {revision or 'latest'}, batch {bs})")

    llm = TextLLM(args.model, revision=revision, dtype=cfg.get("dtype", "float16"))
    llm.load()
    t0 = time.time()
    encs = [X.encode(llm, it.context, it.question, D.relatum(it)) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(encs[i].ids))  # less padding per batch
    print(f"tokenized in {time.time() - t0:.0f} s; prompt length {len(encs[order[0]].ids)}-{len(encs[order[-1]].ids)} tokens")

    # States are collected in RAM and written once at the end: scattered writes into a memory-mapped
    # file on GPFS scratch were ~13x slower than the forward passes themselves.
    arrays: dict[str, np.ndarray] = {}
    scores: list[list[float] | None] = [None] * len(items)
    n_fallback, t_forward = 0, 0.0
    for start in tqdm(range(0, len(order), bs), desc="extract", mininterval=30):
        idx = order[start : start + bs]
        tb = time.time()
        states, sc, nf = X.run_batch(llm, [encs[i] for i in idx], positions)
        t_forward += time.time() - tb
        if not arrays:  # shapes known after the first batch
            for name, a in states.items():
                arrays[name] = np.empty((len(items), *a.shape[1:]), dtype=np.float16)
            print(f"holding {sum(a.nbytes for a in arrays.values()) / 1e9:.1f} GB of states in RAM", flush=True)
        for name, a in states.items():
            arrays[name][idx] = a
        for i, s in zip(idx, sc):
            scores[i] = s
        n_fallback += nf
    seconds = time.time() - t0
    tw = time.time()
    for name, a in arrays.items():  # one sequential write per file; rename so a partial file never looks complete
        tmp = out_dir / f"{name}.tmp.npy"
        np.save(tmp, a)
        tmp.replace(out_dir / f"{name}.npy")
    t_write = time.time() - tw
    print(f"forward passes {t_forward:.0f} s, all extraction {seconds:.0f} s, writing {t_write:.0f} s", flush=True)

    if args.add_position:
        old = read_results(out_dir / "rows.csv")
        preds = [P.OPTIONS[max(range(len(sc)), key=sc.__getitem__)] for sc in scores]
        agree = sum(p == r["prediction"] for p, r in zip(preds, old)) / len(old)
        meta_path = out_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["positions"] = sorted(set(meta["positions"]) | {args.add_position}, key=X.POSITIONS.index)
        meta.setdefault("added_positions", {})[args.add_position] = dict(
            repo_commit=git_commit(), seconds=round(seconds, 1), answer_agreement_with_rows_csv=round(agree, 4))
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"added {args.add_position} to {out_dir}; answers agree with rows.csv on {agree:.4f} of {len(old)} items")
        return

    split = {"forest_train": "train", "forest_test": "test"}.get(args.dataset)
    rows = []
    for i, (it, sc) in enumerate(zip(items, scores)):
        pred = P.OPTIONS[max(range(len(sc)), key=sc.__getitem__)]
        rows.append(dict(
            model=args.model, item_id=it.item_id, frame=it.frame, object_type=it.object_type,
            prediction=pred, gold="|".join(it.gold_answers),
            **({"split": split} if split else {}),
            prompt_variant=X.PROMPT_VARIANT, seed=seed,
            correct=int(pred in it.gold_answers), implied_frame=it.implied_frame(pred),
            distinguishable=int(D.distinguishable(it)), dataset=args.dataset, row=i,
            **D.item_columns(it),
            option_logprobs=json.dumps(dict(zip(P.OPTIONS, (round(s, 4) for s in sc)))),
            context=it.context, question=it.question,
        ))
    write_results(rows, out_dir / "rows.csv")
    res = write_results(rows, results_path("m3", tag, short))

    n_layers_p1, hidden = arrays["answer"].shape[1:]
    meta = dict(
        llm.metadata(), dataset=args.dataset, n_items=len(items), subset=args.subset, seed=seed,
        prompt_variant=X.PROMPT_VARIANT, prompt_version=P.PROMPT_VERSION,
        positions=list(positions), n_layers_plus_embeddings=int(n_layers_p1), hidden_size=int(hidden),
        stored_dtype="float16", batch_size=bs, n_option_scoring_fallback=n_fallback,
        hidden_dir=str(out_dir), repo_commit=git_commit(), seconds=round(seconds, 1),
        seconds_forward=round(t_forward, 1), seconds_write=round(t_write, 1),
        accuracy=round(sum(r["correct"] for r in rows) / len(rows), 4),
    )
    if args.dataset == "synthetic":
        meta.update(generator_version=S.GENERATOR_VERSION,
                    phrasings_per_scene=cfg["synthetic"]["phrasings_per_scene"])
    else:
        from leftofwhom.m1_prompting.forest import FOREST_COMMIT
        meta.update(forest_commit=FOREST_COMMIT)

    size_gb = sum((out_dir / f"{n}.npy").stat().st_size for n in positions) / 1e9
    print(f"\nwrote {len(rows)} rows to {res}")
    print(f"hidden states: {size_gb:.2f} GB in {out_dir}; {n_layers_p1} layers x {hidden} dims; "
          f"{seconds:.0f} s; option-scoring fallbacks: {n_fallback}")
    summarize(rows)
    if args.dataset == "forest_test":
        meta["m1_comparison"] = compare_with_m1(rows, short)

    for p in (res.with_suffix(".meta.json"), out_dir / "meta.json"):  # scratch meta last = complete
        p.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
