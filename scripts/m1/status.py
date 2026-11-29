"""M1 run status on Great Lakes, and (optionally) submit the test runs that are still missing.

    python scripts/m1/status.py            # report only
    python scripts/m1/status.py --submit   # also submit missing test runs that pass the gates

For every model in configs/m1_prompting.yaml x prompt variant it reports the test run as
DONE / PARTIAL (checkpoint from a timed-out job) / RUNNING / PENDING / FAILED / MISSING.

A missing test run is only submitted when:
- the model's weights are in $HF_HOME (all safetensors shards resolve), and
- a 50-item dev check for that model finished (results/m1_forest_*_dev_n50_<model>.csv), and
- for viewpoint_first: at least 80% of that model's dev check rows have a parsed "Perspective:" line.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.m1_prompting.forest import load_split_ids
from leftofwhom.m1_prompting.prompts import PROMPT_VERSION

csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)

RESULTS = REPO_ROOT / "results"
LOGS = REPO_ROOT / "logs"
MIN_PERSPECTIVE_RATE = 0.8


def sh(cmd: list[str]) -> str:
    if shutil.which(cmd[0]) is None:
        return ""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return ""


def short(model: str) -> str:
    return model.split("/")[-1]


def read_rows(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def prompt_version(csv_path) -> str | None:
    meta = csv_path.with_suffix(".meta.json")
    try:
        return json.loads(meta.read_text(encoding="utf-8")).get("prompt_version")
    except Exception:
        return None


def weights_ok(model: str) -> tuple[bool, str]:
    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        return False, "HF_HOME not set (source scripts/m1/slurm/env.sh)"
    snap = glob.glob(f"{hf_home}/hub/models--{model.replace('/', '--')}/snapshots/*/")
    shards = [p for s in snap for p in glob.glob(s + "*.safetensors")]
    if not shards:
        return False, "not downloaded"
    broken = [p for p in shards if not os.path.exists(os.path.realpath(p))]
    if broken:
        return False, f"{len(broken)} shard link(s) broken"
    return True, f"{len(shards)} shards"


def slurm_jobs() -> dict[str, tuple[str, str]]:
    """job name -> (state, job id) for queued/running jobs of this user."""
    out = sh(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j|%T|%i"])
    jobs = {}
    for line in out.splitlines():
        name, state, jid = line.split("|")
        jobs[name] = (state, jid)
    return jobs


def failed_jobs() -> dict[str, tuple[str, str]]:
    """job name -> (state, job id) of the most recent finished-but-unsuccessful job (last 7 days)."""
    out = sh(["sacct", "-u", os.environ.get("USER", ""), "-X", "-n", "-P", "-S", "now-7days",
              "--format=JobName,State,JobID"])
    last = {}
    for line in out.splitlines():
        name, state, jid = line.split("|")
        last[name] = (state.split()[0], jid)  # sacct lists oldest first, so later rows win
    return {n: v for n, v in last.items() if v[0] not in ("COMPLETED", "RUNNING", "PENDING")}


def log_tail(jid: str, n: int = 6) -> str:
    logs = glob.glob(str(LOGS / f"*-{jid}.out"))
    if not logs:
        return "    (no log found)"
    with open(logs[0], encoding="utf-8", errors="replace") as f:
        return "".join("    | " + l for l in f.readlines()[-n:])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--submit", action="store_true", help="submit missing test runs that pass the gates")
    p.add_argument("--split", default="test")
    p.add_argument("--time", default="02:00:00")
    args = p.parse_args()

    cfg = load_config(REPO_ROOT / "configs" / "m1_prompting.yaml")
    models, variants = cfg["models"], cfg["prompt_variants"]
    seed = cfg["seed"]
    try:
        expected = None
        ids = load_split_ids(args.split)
        from leftofwhom.m1_prompting.forest import load_all
        expected = sum(it.scenario_id in ids for it in load_all())
    except Exception as e:  # FoREST not downloaded or no splits
        print(f"(cannot compute expected row count: {e})")

    queued, failed = slurm_jobs(), failed_jobs()
    to_submit = []

    print(f"== M1 status: split={args.split}, seed={seed}, expected rows per run={expected}\n")
    for model in models:
        s = short(model)
        ok, wmsg = weights_ok(model)
        dev_files = sorted(glob.glob(str(RESULTS / f"m1_forest_*_dev_n50_{s}.csv")))
        vf_dev = RESULTS / f"m1_forest_viewpoint_first_dev_n50_{s}.csv"
        vf_rate, vf_note = None, ""
        if vf_dev.exists():
            pv = prompt_version(vf_dev)
            if pv != PROMPT_VERSION:
                vf_note = f" | viewpoint_first dev check is prompt {pv}, need {PROMPT_VERSION}: rerun it"
            else:
                rows = read_rows(vf_dev)
                vf_rate = sum(r.get("stated_frame", "none") not in ("", "none") for r in rows) / max(len(rows), 1)
                vf_note = f" | viewpoint_first 'Perspective:' parsed: {vf_rate:.0%} ({PROMPT_VERSION})"
        print(f"## {model}")
        print(f"   weights: {'OK' if ok else 'NO'} ({wmsg}) | dev checks: {len(dev_files)} file(s)" + vf_note)

        for v in variants:
            name = f"m1-{s}-{v}-{args.split}"
            out = RESULTS / f"m1_forest_{v}_{args.split}_{s}.csv"
            partial = out.with_suffix(".partial.jsonl")
            if out.exists():
                rows = read_rows(out)
                acc = sum(r["correct"] in ("1", "True") for r in rows) / max(len(rows), 1)
                complete = expected is None or len(rows) == expected
                pv = prompt_version(out)
                status = f"DONE    {len(rows)} rows, accuracy {acc:.3f}, prompt {pv}"
                if not complete:
                    status += "  <-- row count differs from expected!"
                if v == "viewpoint_first" and pv != PROMPT_VERSION:
                    status += f"  <-- old prompt; delete this file and rerun with {PROMPT_VERSION}"
            elif name in queued:
                state, jid = queued[name]
                status = f"{state:<8}job {jid}"
                if partial.exists():
                    status += f" (resuming, {sum(1 for _ in open(partial, encoding='utf-8'))} rows checkpointed)"
            elif partial.exists():
                status = f"PARTIAL {sum(1 for _ in open(partial, encoding='utf-8'))} rows checkpointed; resubmit to resume"
            else:
                status = "MISSING"
            if name in failed and not out.exists() and name not in queued:
                st, jid = failed[name]
                status += f"  [last job {jid}: {st}]\n" + log_tail(jid)
            print(f"   {v:<17} {status}")

            needs_run = not out.exists() and name not in queued
            if needs_run:
                why = []
                if not ok:
                    why.append("weights missing")
                if not dev_files:
                    why.append("no dev check yet")
                if v == "viewpoint_first" and (vf_rate is None or vf_rate < MIN_PERSPECTIVE_RATE):
                    why.append("viewpoint_first dev check missing or <80% parsed")
                if why:
                    print(f"   {'':<17} -> not submitting: {', '.join(why)}")
                else:
                    to_submit.append((model, v))
        print()

    print("== disk:", sh(["home-quota"]).strip() or "(home-quota not available)")

    if to_submit:
        print(f"\n== {len(to_submit)} run(s) ready to submit: " + ", ".join(f"{short(m)}/{v}" for m, v in to_submit))
        if args.submit:
            for m, v in to_submit:
                subprocess.run(["bash", str(REPO_ROOT / "scripts/m1/slurm/submit.sh"), "--split", args.split,
                                "--variants", v, "--time", args.time, m], check=False)
        else:
            print("   (rerun with --submit to start them)")
    else:
        print("\n== nothing to submit")


if __name__ == "__main__":
    main()
