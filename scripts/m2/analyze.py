"""M2 analysis: results/m2_comfort_*_<split>_*.csv -> results/m2_analysis_*.csv and results/m2_analysis.md.

    python scripts/m2/analyze.py                # test split
    python scripts/m2/analyze.py --split dev --subset 256
Numbers only; interpretation belongs in the write-up. Definitions: src/leftofwhom/m2_vlm/metrics.py.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.results import read_results
from leftofwhom.m2_vlm.metrics import FLAT_EPS, VIEWS, auc, curve_table, scene_bootstrap

RESULTS = REPO_ROOT / "results"
KEY = ["model", "mode", "prompt_variant"]


def load(split: str, subset: int | None) -> pd.DataFrame:
    cfg = load_config(REPO_ROOT / "configs" / "m2_vlm.yaml")
    frames = []
    for m in cfg["models"]:
        short = m["id"].split("/")[-1]
        for mode in cfg["modes"]:
            for v in cfg["prompt_variants"]:
                if mode == "blind" and v != "standard":
                    continue
                tag = f"_n{subset}" if subset else ""
                f = RESULTS / f"m2_comfort_{mode}_{v}_{split}{tag}_{short}.csv"
                if f.exists():
                    frames.append(pd.DataFrame(read_results(f)))
                else:
                    print("missing:", f.name)
    df = pd.concat(frames, ignore_index=True)
    df["model"] = df.model.str.split("/").str[-1]
    for c in ("correct", "p_yes", "option_mass", "truncated", "angle"):
        df[c] = pd.to_numeric(df[c])
    df["y"] = (df.gold == "yes").astype(int)
    df["yes"] = (df.prediction == "yes").astype(int)
    df["axis"] = np.where(df.relation.isin(["totheleft", "totheright"]), "left_right", "front_back")
    df["camera_conflict"] = np.where(df.gold == df.answer_camera, "same_as_camera", "differs_from_camera")
    for c, order in (("mode", cfg["modes"]), ("prompt_variant", cfg["prompt_variants"])):
        df[c] = pd.Categorical(df[c], order, ordered=True)
    return df


def ci(x):
    return f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"


def groups(df, keys):
    return df.groupby(keys, observed=True, sort=True)


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    clear = df[df.cue == "clear"]
    slices = [
        ("all clear", clear, None),
        ("viewpoint", clear[clear.dataset != "ball"], "viewpoint"),
        ("object_type", clear[clear.viewpoint == "camera"], "object_type"),   # same question type, both object types
        ("axis", clear, "axis"),
        ("camera_conflict", clear[clear.viewpoint.isin(["addressee", "reference"])], "camera_conflict"),
        ("viewpoint x conflict", clear[clear.viewpoint.isin(["addressee", "reference"])].assign(
            vc=lambda d: d.viewpoint + ": " + d.camera_conflict), "vc"),
        ("ambiguous (any reading accepted)", df[(df.cue == "ambiguous")], "object_type"),
    ]
    rows = []
    for name, d, col in slices:
        for k, g in groups(d, KEY + ([col] if col else [])):
            acc = scene_bootstrap(g, "correct")
            single = ~g.gold.str.contains("|", regex=False)
            rows.append(dict(zip(KEY, k), slice=name, level=k[3] if col else "all", n=len(g), n_scenes=g.scene.nunique(),
                             accuracy=acc[0], ci_low=acc[1], ci_high=acc[2], yes_rate=g.yes.mean(),
                             gold_yes_rate=g.y[single].mean(), auc=auc(g.p_yes[single].to_numpy(), g.y[single].to_numpy())))
    return pd.DataFrame(rows)


def paired_row(d: pd.DataFrame, a: str, b: str, **info) -> dict:
    d = d.assign(diff=d[f"{a}_c"] - d[f"{b}_c"])
    m = scene_bootstrap(d, "diff")
    return dict(info, comparison=f"{a} - {b}", n=len(d), n_scenes=d.scene.nunique(), acc_a=d[f"{a}_c"].mean(),
                acc_b=d[f"{b}_c"].mean(), diff=m[0], ci_low=m[1], ci_high=m[2],
                same_answer=(d[f"{a}_p"] == d[f"{b}_p"]).mean(),
                both_right=((d[f"{a}_c"] == 1) & (d[f"{b}_c"] == 1)).mean(),
                both_wrong=((d[f"{a}_c"] == 0) & (d[f"{b}_c"] == 0)).mean())


def paired_table(df: pd.DataFrame, factor: str, pairs: list[tuple[str, str]], fixed: list[str]) -> pd.DataFrame:
    """Same items under two levels of `factor` (mode or prompt_variant)."""
    clear = df[df.cue == "clear"]
    rows = []
    for k, g in groups(clear, fixed):
        wide_c = g.pivot(index=["item_id", "scene", "viewpoint", "dataset"], columns=factor, values="correct")
        wide_p = g.pivot(index=["item_id", "scene", "viewpoint", "dataset"], columns=factor, values="prediction")
        w = wide_c.add_suffix("_c").join(wide_p.add_suffix("_p")).reset_index()
        for a, b in pairs:
            if f"{a}_c" not in w or f"{b}_c" not in w or w[[f"{a}_c", f"{b}_c"]].isna().any().any():
                continue
            subsets = [("all clear", w)] + [(v, w[(w.viewpoint == v) & (w.dataset != "ball")]) for v in VIEWS]
            for name, s in subsets:
                rows.append(paired_row(s, a, b, **dict(zip(fixed, k)), subset=name))
    return pd.DataFrame(rows)


def eps_table(curves: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for k, g in groups(curves, KEY + ["viewpoint"]):
        r = dict(zip(KEY + ["viewpoint"], k), n_curves=len(g))
        for c in cols:
            m = scene_bootstrap(g, c)
            r |= {c: m[0], f"{c}_low": m[1], f"{c}_high": m[2]}
        best = min(cols, key=lambda c: r[c])
        r["lowest"] = best.removeprefix("eps_") if r[best] < FLAT_EPS else "none"   # same cut-off as `implied`
        rows.append(r)
    return pd.DataFrame(rows)


def implied_table(curves: pd.DataFrame) -> pd.DataFrame:
    d = curves[curves.distinguishable.astype(bool)]
    t = groups(d, KEY + ["viewpoint"]).implied.value_counts().unstack(fill_value=0)
    t = t.reindex(columns=[*VIEWS, "none"], fill_value=0)
    t["n_curves"] = t.sum(axis=1)
    return t.reset_index()


def stated_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df.prompt_variant == "viewpoint_first")]
    rows = []
    for k, g in groups(d, ["model", "mode", "object_type", "viewpoint"]):
        s = g.stated_viewpoint
        rows.append(dict(zip(["model", "mode", "object_type", "question_viewpoint"], k), n=len(g),
                         **{f"stated_{v}": (s == v).mean() for v in (*VIEWS, "none")},
                         acc_if_stated_matches=g[s == k[3]].correct.mean(), acc_if_not=g[s != k[3]].correct.mean()))
    return pd.DataFrame(rows)


def validity_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, g in groups(df, KEY):
        w = g[g.written_answer.isin(["yes", "no"])]
        rows.append(dict(zip(KEY, k), n=len(g), median_option_mass=g.option_mass.median(), yes_rate=g.yes.mean(),
                         truncated=g.truncated.mean(), written_answer_parsed=len(w) / len(g) if len(w) else np.nan,
                         written_matches_scored=(w.written_answer == w.prediction).mean() if len(w) else np.nan))
    return pd.DataFrame(rows)


def md(df: pd.DataFrame, digits: int = 3) -> str:
    d = df.copy()
    for c in d.select_dtypes("number"):
        d[c] = d[c].map(lambda x: "" if pd.isna(x) else (f"{x:.{digits}f}" if isinstance(x, float) else str(x)))
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns)
    return head + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.astype(str).to_numpy())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--subset", type=int, default=None)
    args = p.parse_args()
    df = load(args.split, args.subset)
    tag = "" if args.split == "test" and not args.subset else f"_{args.split}" + (f"_n{args.subset}" if args.subset else "")
    curves = curve_table(df, KEY) if not args.subset else pd.DataFrame()

    tables = {"accuracy": accuracy_table(df)}
    tables["image_vs_text"] = paired_table(df, "mode", [("image", "text_camera"), ("image", "text_only"), ("image", "blind"),
                                                        ("text_camera", "text_only"), ("text_camera", "blind"), ("text_only", "blind")],
                                           ["model", "prompt_variant"])
    tables["prompting"] = paired_table(df, "prompt_variant", [("chain_of_thought", "standard"), ("viewpoint_first", "standard"),
                                                              ("viewpoint_first", "chain_of_thought")], ["model", "mode"])
    if len(curves):
        car, ball = curves[curves.dataset != "ball"], curves[curves.dataset == "ball"]
        tables["frame_error"] = eps_table(car, [f"eps_{v}" for v in VIEWS])
        tables["implied_frame"] = implied_table(car)
        tables["convention"] = eps_table(ball, ["eps_reflected", "eps_rotated", "eps_translated"])
        tables["curves"] = curves
    tables["stated_viewpoint"] = stated_table(df)
    tables["validity"] = validity_table(df)

    titles = {
        "accuracy": "Accuracy, yes-rate and AUC by slice (clear items unless stated)",
        "image_vs_text": "RQ2: same model and items, image vs text-only vs blind (paired)",
        "prompting": "RQ4: prompt variants vs standard (paired)",
        "frame_error": "RQ1: COMFORT epsilon to each frame, car scenes (lower = P(yes) follows that frame)",
        "implied_frame": "RQ1: frame implied by the answers (curves where the three frames differ)",
        "convention": "Camera convention on ball scenes (reflected = English)",
        "stated_viewpoint": "Viewpoint-first: stated vs question viewpoint",
        "validity": "Validity checks",
    }
    out = [f"# M2 analysis ({args.split} split{f', subset {args.subset}' if args.subset else ''})", "",
           "Generated by `scripts/m2/analyze.py`. Numbers only. Definitions: `src/leftofwhom/m2_vlm/metrics.py`. "
           "CIs resample scenes (reference object x facing), 2000 bootstrap samples.", ""]
    for name, t in tables.items():
        t.to_csv(RESULTS / f"m2_analysis{tag}_{name}.csv", index=False, float_format="%.6f")
        if name in titles:
            show = t
            if name == "accuracy":
                show = t.assign(accuracy=[ci(x) for x in zip(t.accuracy, t.ci_low, t.ci_high)]).drop(columns=["ci_low", "ci_high"])
            elif {"diff", "ci_low"} <= set(t.columns):
                show = t.assign(diff=[ci(x) for x in zip(t["diff"], t.ci_low, t.ci_high)]).drop(columns=["ci_low", "ci_high"])
            out += [f"## {titles[name]}", "", md(show), ""]
    metas = [json.loads(f.read_text()) for f in sorted(RESULTS.glob(f"m2_comfort_*_{args.split}*_*.meta.json"))
             if (f"_n{args.subset}_" in f.name) == bool(args.subset)]
    out += ["## Runs", "", md(pd.DataFrame(metas)[["model_id", "resolved_commit", "mode", "variant", "prompt_version", "n_items",
                                                  "dtype", "torch", "transformers", "gpu", "repo_commit"]]), ""]
    (RESULTS / f"m2_analysis{tag}.md").write_text("\n".join(out), encoding="utf-8")
    print(f"wrote results/m2_analysis{tag}.md and {len(tables)} tables")


if __name__ == "__main__":
    main()
