"""M1 analysis on the final test runs (extends analyze.py).

    python scripts/m1/deep_analysis.py [--split test] [--n-boot 2000]

Reads results/m1_forest_<variant>_<split>_<model>.csv (quick-check *_n50_* files are skipped) and joins
each row back to its FoREST item for the relation word and scenario. Writes to results/:

  m1_analysis_accuracy.csv        accuracy by slice, 95% CI from a scenario-level (cluster) bootstrap
  m1_analysis_paired.csv          prompt-variant comparisons per model on the same items: accuracy
                                  difference with cluster-bootstrap CI, exact McNemar p, Holm-adjusted p
  m1_analysis_default_frame.csv   ambiguous items where the readings differ: share of answers implying
                                  each frame, per question perspective (cluster CI)
  m1_analysis_echo.csv            share of answers that repeat the context's relation word
  m1_analysis_stated_vs_implied.csv  viewpoint_first: declared perspective vs perspective the answer implies
  m1_analysis_answer_dist.csv     distribution of predicted answer words vs gold
  m1_analysis_confusion.csv       clear items where the readings differ: intended vs implied frame
  m1_analysis_option_mass.csv     probability the model puts on the four options (forced-choice validity)
  m1_analysis_freetext.csv        standard prompt, free text vs forced choice (only if m1_freetext_* exist)
  m1_analysis_freetext_subsets.csv  the same comparison against every prompt, by item subset
  m1_error_examples.md            seeded sample of wrong answers per error type, with model reasoning
  m1_analysis.md                  all key tables in one file

Definitions
- echo: the prediction equals the relation word in the context ("A is LEFT of B" -> "left").
- needs_transform (clear items only): the gold answer differs from the relation word, i.e. the model
  must convert between the camera's and the relatum's viewpoint. On ambiguous items the echo answer is
  always one of the accepted answers (relative reading for camera questions, intrinsic reading for
  relatum questions), so ambiguous-item accuracy cannot separate frame choice from echoing.
"""

from __future__ import annotations

import argparse
import json
import math
import re

import numpy as np
import pandas as pd

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.m1_prompting.forest import load_all

RESULTS = REPO_ROOT / "results"
VARIANTS = ["standard", "chain_of_thought", "viewpoint_first"]
PAIRS = [("standard", "chain_of_thought"), ("standard", "viewpoint_first"), ("chain_of_thought", "viewpoint_first")]


# ----------------------------------------------------------------------------- loading
def load(split: str) -> pd.DataFrame:
    frames = []
    for f in sorted(RESULTS.glob(f"m1_forest_*_{split}_*.csv")):
        if re.search(r"_n\d+_", f.name):
            continue
        frames.append(pd.read_csv(f, dtype=str, keep_default_na=False))
    if not frames:
        raise SystemExit(f"no m1_forest_*_{split}_* results in {RESULTS}")
    df = pd.concat(frames, ignore_index=True)

    items = {it.item_id: it for it in load_all()}
    missing = set(df.item_id) - set(items)
    if missing:
        raise SystemExit(f"{len(missing)} item ids not found in FoREST, e.g. {sorted(missing)[:3]}")
    df["scenario"] = df.item_id.map(lambda i: items[i].scenario_id)
    df["relation"] = df.item_id.map(lambda i: items[i].relation)
    df["context"] = df.item_id.map(lambda i: items[i].context)
    df["question"] = df.item_id.map(lambda i: items[i].question)
    df["model_short"] = df.model.str.split("/").str[-1]
    df["correct"] = df.correct.astype(int)
    df["echo"] = (df.prediction == df.relation).astype(int)
    df["needs_transform"] = np.where(
        df.cue == "clear", np.where(df.gold != df.relation, "transform", "no_transform"), "n/a (ambiguous)"
    )
    order = load_config(REPO_ROOT / "configs" / "m1_prompting.yaml")["models"]
    df["model"] = pd.Categorical(df.model, [m for m in order if m in set(df.model)] or sorted(set(df.model)))
    df["prompt_variant"] = pd.Categorical(df.prompt_variant, VARIANTS)
    return df


# ------------------------------------------------------------------------- statistics
def cluster_boot(values: pd.Series, clusters: pd.Series, n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a 0/1 series with a 95% CI that resamples whole scenarios."""
    g = pd.DataFrame({"v": values.to_numpy(), "c": clusters.to_numpy()}).groupby("c").v.agg(["sum", "count"])
    s, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cluster_boot_diff(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int = 0):
    """Paired difference mean(a) - mean(b) with a scenario-level bootstrap CI."""
    g = pd.DataFrame({"d": a - b, "c": clusters}).groupby("c").d.agg(["sum", "count"])
    s, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    tail = math.exp(m) * sum(math.exp(x - m) for x in logs)
    return min(1.0, 2 * tail)


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=pvals.__getitem__)
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


# --------------------------------------------------------------------------- analyses
def accuracy_table(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    slices = {
        "all": None,
        "cue": ["cue"],
        "cue x perspective": ["cue", "perspective"],
        "clear: frame": ["frame"],
        "clear: needs_transform": ["needs_transform"],
        "clear: frame x needs_transform": ["frame", "needs_transform"],
        "object_type": ["object_type"],
    }
    out = []
    for (model, variant), g in df.groupby(["model", "prompt_variant"], observed=True):
        for name, keys in slices.items():
            sub = g[g.cue == "clear"] if name.startswith("clear") else g
            groups = [("all", sub)] if keys is None else [(" / ".join(map(str, k if isinstance(k, tuple) else (k,))), s)
                                                          for k, s in sub.groupby(keys)]
            for level, s in groups:
                acc, lo, hi = cluster_boot(s.correct, s.scenario, n_boot)
                out.append(dict(model=model, prompt_variant=variant, slice=name, level=level, n=len(s),
                                accuracy=acc, ci_low=lo, ci_high=hi))
    return pd.DataFrame(out)


def paired_table(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    out = []
    for subset, sub in [("all", df), ("ambiguous", df[df.cue == "ambiguous"]), ("clear", df[df.cue == "clear"])]:
        for model, g in sub.groupby("model", observed=True):
            wide = g.pivot_table(index=["item_id", "scenario"], columns="prompt_variant", values="correct",
                                 observed=True).reset_index()
            for a, b in PAIRS:
                if a not in wide or b not in wide:
                    continue
                x, y = wide[a].to_numpy(int), wide[b].to_numpy(int)
                d, lo, hi = cluster_boot_diff(y, x, wide.scenario.to_numpy(), n_boot)
                b_only, a_only = int(((x == 0) & (y == 1)).sum()), int(((x == 1) & (y == 0)).sum())
                out.append(dict(subset=subset, model=model, comparison=f"{b} - {a}", n=len(wide),
                                acc_a=x.mean(), acc_b=y.mean(), diff=d, diff_ci_low=lo, diff_ci_high=hi,
                                only_b_correct=b_only, only_a_correct=a_only,
                                mcnemar_p=mcnemar_exact(b_only, a_only)))
    res = pd.DataFrame(out)
    # Holm correction within each subset family (3 models x 3 comparisons)
    res["mcnemar_p_holm"] = res.groupby("subset").mcnemar_p.transform(lambda p: holm(list(p)))
    return res


def default_frame_table(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    amb = df[(df.cue == "ambiguous") & (df.answer_if_intrinsic != "") & (df.answer_if_intrinsic != df.answer_if_relative)]
    out = []
    for (model, variant, persp), g in amb.groupby(["model", "prompt_variant", "perspective"], observed=True):
        row = dict(model=model, prompt_variant=variant, perspective=persp, n=len(g))
        for f in ("relative", "intrinsic", "neither"):
            m, lo, hi = cluster_boot((g.implied_frame == f).astype(int), g.scenario, n_boot)
            row.update({f"share_{f}": m, f"{f}_ci_low": lo, f"{f}_ci_high": hi})
        row["share_echo"] = g.echo.mean()
        out.append(row)
    return pd.DataFrame(out)


def echo_table(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    out = []
    for (model, variant), g in df.groupby(["model", "prompt_variant"], observed=True):
        for name, s in [("all", g), ("ambiguous", g[g.cue == "ambiguous"]), ("clear", g[g.cue == "clear"]),
                        ("clear: needs transform", g[g.needs_transform == "transform"])]:
            m, lo, hi = cluster_boot(s.echo, s.scenario, n_boot)
            out.append(dict(model=model, prompt_variant=variant, subset=name, n=len(s), echo_rate=m,
                            ci_low=lo, ci_high=hi))
    return pd.DataFrame(out)


def stated_vs_implied_table(df: pd.DataFrame) -> pd.DataFrame:
    vf = df[df.prompt_variant == "viewpoint_first"]
    out = []
    for (model, cue), g in vf.groupby(["model", "cue"], observed=True):
        declared = g[g.stated_frame.isin(["relative", "intrinsic"])]
        decisive = declared[declared.implied_frame.isin(["relative", "intrinsic"])]
        q_frame = declared.perspective.map({"camera": "relative", "relatum": "intrinsic"})
        row = dict(model=model, cue=cue, n=len(g), declared_rate=len(declared) / max(len(g), 1),
                   stated_relative=(declared.stated_frame == "relative").mean() if len(declared) else np.nan,
                   # Does the declared perspective just restate the question's perspective?
                   stated_matches_question=(declared.stated_frame == q_frame).mean() if len(declared) else np.nan,
                   n_decisive=len(decisive),
                   answer_follows_stated=(decisive.stated_frame == decisive.implied_frame).mean() if len(decisive) else np.nan)
        if cue == "clear":
            row["stated_matches_intended"] = (declared.stated_frame == declared.frame).mean() if len(declared) else np.nan
            ok = declared[declared.stated_frame == declared.frame]
            bad = declared[declared.stated_frame != declared.frame]
            row["acc_when_stated_right"] = ok.correct.mean() if len(ok) else np.nan
            row["acc_when_stated_wrong"] = bad.correct.mean() if len(bad) else np.nan
        out.append(row)
    return pd.DataFrame(out)


def answer_dist_table(df: pd.DataFrame) -> pd.DataFrame:
    words = ["left", "right", "front", "back"]
    out = []
    for (model, variant), g in df.groupby(["model", "prompt_variant"], observed=True):
        c = g.prediction.value_counts(normalize=True)
        out.append(dict(model=model, prompt_variant=variant, **{w: c.get(w, 0.0) for w in words}))
    single = df[(df.model == df.model.cat.categories[0]) & (df.prompt_variant == "standard") & ~df.gold.str.contains(r"\|")]
    c = single.gold.value_counts(normalize=True)
    out.append(dict(model="(gold, single-answer items)", prompt_variant="", **{w: c.get(w, 0.0) for w in words}))
    return pd.DataFrame(out)


def confusion_table(df: pd.DataFrame) -> pd.DataFrame:
    """Clear items whose two readings give different answers, so the implied frame is identifiable."""
    d = df[(df.cue == "clear") & (df.answer_if_intrinsic != "") & (df.answer_if_relative != "")
           & (df.answer_if_intrinsic != df.answer_if_relative)]
    out = []
    for (model, variant, frame), g in d.groupby(["model", "prompt_variant", "frame"], observed=True):
        for implied in ("relative", "intrinsic", "neither"):
            c = int((g.implied_frame == implied).sum())
            out.append(dict(model=model, prompt_variant=variant, intended=frame, implied=implied,
                            count=c, n=len(g), share=c / len(g)))
    return pd.DataFrame(out)


def option_mass_table(df: pd.DataFrame) -> pd.DataFrame:
    mass = df.option_logprobs.map(lambda s: sum(math.exp(v) for v in json.loads(s).values()))
    g = mass.groupby([df.model, df.prompt_variant], observed=True)
    return pd.DataFrame({"median_mass": g.median(), "p10_mass": g.quantile(0.1)}).reset_index()


def freetext_table(df: pd.DataFrame, split: str, n_boot: int) -> pd.DataFrame:
    """Free-text vs forced-choice answers to the standard prompt, on the same items."""
    out = []
    for f in sorted(RESULTS.glob(f"m1_freetext_standard_{split}_*.csv")):
        if re.search(r"_n\d+_", f.name):
            continue
        ft = pd.read_csv(f, dtype=str, keep_default_na=False).set_index("item_id")
        model = ft.model.iloc[0]
        base = df[df.model == model]
        std = base[base.prompt_variant == "standard"].set_index("item_id")
        if set(std.index) != set(ft.index):
            raise SystemExit(f"{f.name}: items differ from the forced-choice run")
        ft = ft.loc[std.index]
        ok, pred = ft.correct.astype(int), ft.prediction
        parsed = pred != "unparsed"
        tr, nt = std.needs_transform == "transform", std.needs_transform == "no_transform"
        acc, lo, hi = cluster_boot(ok, std.scenario, n_boot)
        row = dict(model=model, n=len(ft), parse_rate=parsed.mean(),
                   agree_with_forced_if_parsed=(pred == std.prediction)[parsed].mean(),
                   acc_forced=std.correct.mean(), acc_freetext=acc, ci_low=lo, ci_high=hi,
                   forced_no_transform=std.correct[nt].mean(), freetext_no_transform=ok[nt].mean(),
                   forced_transform=std.correct[tr].mean(), freetext_transform=ok[tr].mean(),
                   forced_echo_transform=std.echo[tr].mean(), freetext_echo_transform=(pred == std.relation)[tr].mean())
        for w in ("left", "right", "front", "back"):
            row[f"freetext_share_{w}"] = (pred == w).mean()
        for v in ("chain_of_thought", "viewpoint_first"):
            other = base[base.prompt_variant == v].set_index("item_id").loc[std.index]
            d, l, h = cluster_boot_diff(other.correct.to_numpy(), ok.to_numpy(), std.scenario.to_numpy(), n_boot)
            row.update({f"{v}_minus_freetext": d, f"{v}_diff_ci_low": l, f"{v}_diff_ci_high": h})
        out.append(row)
    return pd.DataFrame(out)


def freetext_subset_table(df: pd.DataFrame, split: str, n_boot: int) -> pd.DataFrame:
    """Reasoning prompts (forced choice) minus standard (free text), by item subset; unparsed = wrong."""
    out = []
    for f in sorted(RESULTS.glob(f"m1_freetext_standard_{split}_*.csv")):
        if re.search(r"_n\d+_", f.name):
            continue
        ft = pd.read_csv(f, dtype=str, keep_default_na=False).set_index("item_id")
        base = df[df.model == ft.model.iloc[0]]
        std = base[base.prompt_variant == "standard"].set_index("item_id")
        ok = ft.loc[std.index].correct.astype(int)
        subsets = {"ambiguous": std.cue == "ambiguous", "clear": std.cue == "clear",
                   "clear_no_transform": std.needs_transform == "no_transform",
                   "clear_transform": std.needs_transform == "transform"}
        for name, k in subsets.items():
            for v in VARIANTS:
                other = base[base.prompt_variant == v].set_index("item_id").loc[std.index]
                d, l, h = cluster_boot_diff(other.correct[k].to_numpy(), ok[k].to_numpy(),
                                            std.scenario[k].to_numpy(), n_boot)
                out.append(dict(model=ft.model.iloc[0], subset=name, forced_choice_variant=v, n=int(k.sum()),
                                acc_freetext_standard=ok[k].mean(), acc_variant=other.correct[k].mean(),
                                diff=d, ci_low=l, ci_high=h))
    return pd.DataFrame(out)


def error_examples(df: pd.DataFrame, k: int = 3, seed: int = 595) -> str:
    vf = df[(df.prompt_variant == "viewpoint_first") & df.stated_frame.isin(["relative", "intrinsic"])]
    std = df[df.prompt_variant == "standard"]
    cats = {
        "Viewpoint stated correctly, answer still wrong (clear items)":
            vf[(vf.cue == "clear") & (vf.stated_frame == vf.frame) & (vf.correct == 0)],
        "Answer contradicts the stated viewpoint":
            vf[vf.implied_frame.isin(["relative", "intrinsic"]) & (vf.stated_frame != vf.implied_frame)],
        "Wrong viewpoint stated on a clear item":
            vf[(vf.cue == "clear") & (vf.stated_frame != vf.frame)],
        "Echo error: repeats the relation word where a viewpoint conversion is needed (standard prompt)":
            std[(std.needs_transform == "transform") & (std.echo == 1)],
    }
    lines = ["# M1 error examples (test split)", "",
             f"Seeded sample (seed {seed}), up to {k} per model and category. Generated by scripts/m1/deep_analysis.py.", ""]
    for title, sub in cats.items():
        lines += [f"## {title}", ""]
        for model, g in sub.groupby("model", observed=True):
            lines.append(f"### {model}  ({len(g)} items in this category)")
            for _, r in g.sample(min(k, len(g)), random_state=seed).iterrows():
                lines += [
                    f"- **{r.item_id}** ({r.cue}, {r.perspective} question, intended frame: {r.frame})",
                    f"  - Context: {r.context}",
                    f"  - Question: {r.question}",
                    f"  - Gold: `{r.gold}` | prediction: `{r.prediction}` | implied: {r.implied_frame}"
                    + (f" | stated: {r.stated_frame}" if r.stated_frame else ""),
                ]
                if r.raw_output:
                    text = " ".join(r.raw_output.split())
                    lines.append(f"  - Model output: {text[:600]}{'...' if len(text) > 600 else ''}")
            lines.append("")
    return "\n".join(lines)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    fmt = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else str(v)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args()

    df = load(args.split)
    print(f"loaded {len(df)} rows: {df.groupby(['model', 'prompt_variant'], observed=True).size().to_dict()}")

    acc = accuracy_table(df, args.n_boot)
    paired = paired_table(df, args.n_boot)
    dflt = default_frame_table(df, args.n_boot)
    echo = echo_table(df, args.n_boot)
    svi = stated_vs_implied_table(df)
    dist = answer_dist_table(df)
    conf, mass = confusion_table(df), option_mass_table(df)
    free = freetext_table(df, args.split, args.n_boot)
    free_sub = freetext_subset_table(df, args.split, args.n_boot)

    for name, t in [("accuracy", acc), ("paired", paired), ("default_frame", dflt), ("echo", echo),
                    ("stated_vs_implied", svi), ("answer_dist", dist),
                    ("confusion", conf), ("option_mass", mass)] + (
                        [("freetext", free), ("freetext_subsets", free_sub)] if len(free) else []):
        t.to_csv(RESULTS / f"m1_analysis_{name}.csv", index=False, float_format="%.4f")
    (RESULTS / "m1_error_examples.md").write_text(error_examples(df), encoding="utf-8")

    def short(t):
        t = t.copy()
        t["model"] = t.model.astype(str).str.split("/").str[-1]
        return t

    ci = lambda t, a, lo, hi: t.assign(**{a: [f"{x:.3f} [{l:.3f}, {h:.3f}]" for x, l, h in zip(t[a], t[lo], t[hi])]}).drop(columns=[lo, hi])
    md = [f"# M1 analysis ({args.split} split)", "",
          "Generated by `scripts/m1/deep_analysis.py`. 95% CIs resample whole FoREST scenarios "
          f"({args.n_boot} bootstrap samples). Numbers only; interpretation belongs in the write-up.", ""]
    for title, sl in [("Overall accuracy", "all"), ("Accuracy by cue", "cue"),
                      ("Clear items: accuracy by whether a viewpoint conversion is needed", "clear: needs_transform"),
                      ("Clear items: accuracy by intended frame", "clear: frame"),
                      ("Accuracy by object type", "object_type")]:
        t = short(acc[acc.slice == sl].drop(columns=["slice"]))
        md += [f"## {title}", "", md_table(ci(t, "accuracy", "ci_low", "ci_high")), ""]
    t = short(paired[paired.subset == "all"].drop(columns=["subset"]))
    t = ci(t, "diff", "diff_ci_low", "diff_ci_high")
    md += ["## Prompt-variant comparisons (same items; positive diff = second variant better)", "",
           md_table(t, "{:.4g}"), ""]
    t = short(dflt)[["model", "prompt_variant", "perspective", "n", "share_relative", "share_intrinsic", "share_neither", "share_echo"]]
    md += ["## Ambiguous items where the readings differ: frame implied by the answer", "",
           "For camera questions the relative reading equals the relation word; for relatum questions the "
           "intrinsic reading does. Compare with share_echo.", "", md_table(t), ""]
    t = short(echo)
    md += ["## Echo rate (answer = relation word in the context)", "", md_table(ci(t, "echo_rate", "ci_low", "ci_high")), ""]
    md += ["## Viewpoint-first: stated vs implied perspective", "", md_table(short(svi)), ""]
    md += ["## Predicted answer distribution", "", md_table(short(dist)), ""]
    md += ["## Clear items where the readings differ: intended vs implied frame", "", md_table(short(conf)), ""]
    md += ["## Forced-choice validity: probability on the four options", "",
           "A low value means the model wanted to say something else, so forced choice may not reflect its answer.",
           "", md_table(short(mass)), ""]
    md += ["## Standard prompt: free text vs forced choice", "",
           md_table(short(free).set_index("model").T.reset_index()) if len(free) else "Not run yet (scripts/m1/run_freetext.py).", "",
           "### Forced-choice variant minus free-text standard, by subset (scene-level 95% CI; unparsed = wrong)", "",
           md_table(short(free_sub)) if len(free_sub) else "Not run yet.", ""]
    (RESULTS / "m1_analysis.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote results/m1_analysis_*.csv, results/m1_error_examples.md, results/m1_analysis.md")


if __name__ == "__main__":
    main()
