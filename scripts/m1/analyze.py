"""M1: summarize results/m1_forest_*.csv into tables.

Outputs (in results/):
- m1_summary_accuracy.csv       accuracy + 95% bootstrap CI per model x variant x cue x perspective x frame x object_type
- m1_summary_default_frame.csv  A-split (ambiguous) items where the readings disagree: share of answers
                                implying each frame = the model's default frame (RQ1)
- m1_summary_confusion.csv      C-split (clear) items: intended frame vs frame the answer implies

    python scripts/m1/analyze.py                 # all m1_forest_* result files
    python scripts/m1/analyze.py --split test
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter

from leftofwhom.common.config import REPO_ROOT
from leftofwhom.common.results import read_results
from leftofwhom.m1_prompting.metrics import bootstrap_ci, group, is_correct

RESULTS = REPO_ROOT / "results"
BASE = ("model", "prompt_variant", "split")


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path.relative_to(REPO_ROOT)} ({len(rows)} rows)")


def fmt(x):
    return f"{x:.4f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default=None)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--include-subsets", action="store_true", help="also read quick-check files (..._n50_...)")
    args = p.parse_args()

    rows = []
    for f in sorted(RESULTS.glob("m1_forest_*.csv")):
        if re.search(r"_n\d+_", f.name) and not args.include_subsets:
            continue
        rows += read_results(f)
    if args.split:
        rows = [r for r in rows if r["split"] == args.split]
    if not rows:
        raise SystemExit("no m1_forest_* results found")

    # 1. accuracy breakdowns (with marginal "all" rows for each level)
    keys = ("cue", "perspective", "frame", "object_type")
    out = []
    for depth in range(len(keys) + 1):
        ks = BASE + keys[:depth]
        for g, rs in group(rows, ks).items():
            vals = [is_correct(r) for r in rs]
            lo, hi = bootstrap_ci(vals, args.n_boot)
            padded = list(g) + ["all"] * (len(keys) - depth)
            out.append(padded + [len(rs), fmt(sum(vals) / len(vals)), fmt(lo), fmt(hi)])
    write_csv(RESULTS / "m1_summary_accuracy.csv",
              list(BASE + keys) + ["n", "accuracy", "ci_low", "ci_high"], out)

    # 2. default frame on ambiguous items where relative and intrinsic readings give different answers
    amb = [r for r in rows if r["cue"] == "ambiguous" and r["implied_frame"] != "indistinguishable"
           and r["answer_if_intrinsic"] and r["answer_if_relative"] != r["answer_if_intrinsic"]]
    out = []
    for g, rs in group(amb, BASE + ("perspective",)).items():
        c = Counter(r["implied_frame"] for r in rs)
        n = len(rs)
        rel = [r["implied_frame"] == "relative" for r in rs]
        lo, hi = bootstrap_ci(rel, args.n_boot)
        out.append(list(g) + [n] + [fmt(c[k] / n) for k in ("relative", "intrinsic", "neither")] + [fmt(lo), fmt(hi)])
    write_csv(RESULTS / "m1_summary_default_frame.csv",
              list(BASE) + ["perspective", "n", "share_relative", "share_intrinsic", "share_neither",
                            "relative_ci_low", "relative_ci_high"], out)

    # 3. confusion on clear items: intended frame vs implied frame
    clear = [r for r in rows if r["cue"] == "clear"]
    out = []
    for g, rs in group(clear, BASE + ("perspective", "frame")).items():
        c = Counter(r["implied_frame"] for r in rs)
        for implied in ("relative", "intrinsic", "indistinguishable", "neither"):
            out.append(list(g) + [implied, c[implied], fmt(c[implied] / len(rs))])
    write_csv(RESULTS / "m1_summary_confusion.csv",
              list(BASE) + ["perspective", "intended_frame", "implied_frame", "count", "share"], out)


if __name__ == "__main__":
    main()
