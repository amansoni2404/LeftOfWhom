"""M2: run one VLM over modes x prompt variants on a COMFORT split (model loaded once).

Writes results/m2_comfort_<mode>_<variant>_<split>_<model>.csv (+ .meta.json). Finished runs are skipped and
interrupted runs resume from their .partial.jsonl, so the same command can simply be submitted again.

    python scripts/m2/run_eval.py --model llava-hf/llava-1.5-7b-hf --split dev --subset 64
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
from leftofwhom.m2_vlm import prompts as P
from leftofwhom.m2_vlm.comfort import HF_REVISION, load_comfort
from leftofwhom.m2_vlm.models import VLM


def repo_commit() -> str:
    """HEAD of the source repo. Jobs run from a copy without .git, so submit.sh records it in a file."""
    f = REPO_ROOT / ".source_commit"
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


def run(vlm: VLM, items, mode: str, variant: str, split: str, seed: int, cfg: dict, subset: int | None) -> None:
    name = f"comfort_{mode}_{variant}_{split}" + (f"_n{subset}" if subset else "")
    out_path = results_path("m2", name, vlm.model_id.split("/")[-1])
    if out_path.exists() and out_path.with_suffix(".meta.json").exists():
        print(f"skip (done): {out_path.name}", flush=True)
        return
    partial = out_path.with_suffix(".partial.jsonl")
    rows = []
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:   # last line cut off when a job was killed
                break
        partial.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        done = {r["item_id"] for r in rows}
        items = [it for it in items if it.item_id not in done]
        print(f"resuming {out_path.name}: {len(rows)} done, {len(items)} to go", flush=True)

    reasoning = variant in P.REASONING_VARIANTS
    bs, img = cfg["batch_size"], mode == "image"
    t0 = time.time()
    for batch in tqdm(list(batched(items, bs["generate"] if reasoning else bs["score"])),
                      desc=f"{mode}/{variant}", mininterval=30):
        users = [P.user_message(variant, it.question, it.obj2, it.facing is not None,
                                it.scene_text(mode)) for it in batch]
        images = [it.image for it in batch] if img else None
        if reasoning:
            raws, cut = vlm.generate([vlm.format_chat(u, img) for u in users], images,
                                     cfg["generation"]["max_new_tokens"])
            prefix = P.FINAL_PREFIX
            texts = [vlm.format_chat(u, img, r.strip() + prefix) for u, r in zip(users, raws)]
        else:
            raws, cut = [""] * len(batch), [False] * len(batch)
            prefix = P.ANSWER_PREFIX
            texts = [vlm.format_chat(u, img, prefix) for u in users]
        scores = vlm.score_yes(texts, images, prefix)

        new = []
        for it, raw, c, (p_yes, mass) in zip(batch, raws, cut, scores):
            pred = "yes" if p_yes > 0.5 else "no"
            new.append(dict(
                model=vlm.model_id, item_id=it.item_id, frame=it.frame, object_type=it.object_type,
                prediction=pred, gold="|".join(it.gold_answers), split=split, prompt_variant=variant,
                seed=seed, mode=mode, raw_output=raw.strip(), correct=int(pred in it.gold_answers),
                p_yes=round(p_yes, 6), option_mass=round(mass, 6), truncated=int(c),
                stated_viewpoint=P.stated_viewpoint(raw, it.obj2) if variant == "viewpoint_first" else "",
                written_answer=P.final_yes_no(raw) if reasoning else "",
                viewpoint=it.viewpoint, cue=it.cue, scene=it.scene, dataset=it.dataset, relation=it.relation,
                angle=it.angle, facing=it.facing or "", reference=it.obj2,
                **{f"answer_{v}": it.answers.get(v, "") for v in ("camera", "addressee", "reference")},
            ))
        with open(partial, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in new)
        rows += new

    rows.sort(key=lambda r: r["item_id"])
    write_results(rows, out_path)
    meta = dict(
        vlm.metadata(), mode=mode, variant=variant, prompt_version=P.PROMPT_VERSION, split=split,
        n_items=len(rows), subset=subset, seed=seed, generation=cfg["generation"], batch_size=bs,
        comfort_revision=HF_REVISION, repo_commit=repo_commit(), seconds_last_job=round(time.time() - t0, 1),
    )
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    partial.unlink(missing_ok=True)
    clear = [r["correct"] for r in rows if r["cue"] == "clear"]
    print(f"wrote {out_path.name}: n={len(rows)} clear-item accuracy={sum(clear) / max(len(clear), 1):.3f} "
          f"yes-rate={sum(r['prediction'] == 'yes' for r in rows) / len(rows):.3f} "
          f"({meta['seconds_last_job']} s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "m2_vlm.yaml"))
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--modes", nargs="+", default=None)
    p.add_argument("--variants", nargs="+", default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    revision = {m["id"]: m["revision"] for m in cfg["models"]}.get(args.model)
    seed = cfg["seed"]
    set_seed(seed)
    items = load_comfort(args.split, args.subset, seed)
    print(f"{args.model}@{revision}: {len(items)} {args.split} items", flush=True)
    vlm = VLM(args.model, revision, cfg["dtype"])
    vlm.load()
    # Cheap runs first, so a timeout costs the least.
    for variant in args.variants or cfg["prompt_variants"]:
        for mode in args.modes or cfg["modes"]:
            if mode == "blind" and variant != "standard":
                continue   # blind is only a floor for the answer prior
            run(vlm, items, mode, variant, args.split, seed, cfg, args.subset)


if __name__ == "__main__":
    main()
