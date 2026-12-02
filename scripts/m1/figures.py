"""M1 figures for the report, from the tables written by deep_analysis.py.

    python scripts/m1/figures.py          # writes figures/m1_fig_*.pdf and .png

Design: one fixed colour per prompt variant everywhere (validated categorical slots 1-3, all-pairs
CVD-safe), plus a redundant hatch/marker per variant so the figures survive grayscale printing.
One y-axis per panel, thin bars, recessive grid, 95% scenario-level bootstrap CIs as error bars.
Exact numbers are in results/m1_analysis.md (the table view).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from leftofwhom.common.config import REPO_ROOT, load_config

RESULTS, FIGS = REPO_ROOT / "results", REPO_ROOT / "figures"

VARIANTS = ["standard", "chain_of_thought", "viewpoint_first"]
LABEL = {"standard": "Standard", "chain_of_thought": "Chain-of-thought", "viewpoint_first": "Viewpoint-first"}
COLOR = {"standard": "#257de0", "chain_of_thought": "#f47230", "viewpoint_first": "#00b894"}
HATCH = {"standard": "", "chain_of_thought": "////", "viewpoint_first": "\\\\\\\\"}
LOW_MASS = 0.05  # median probability on the four options below which a run is flagged
MARKER = {"standard": "o", "chain_of_thought": "s", "viewpoint_first": "D"}
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "hatch.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def models() -> list[str]:
    return [m.split("/")[-1] for m in load_config(REPO_ROOT / "configs" / "m1_prompting.yaml")["models"]]


def short_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["model"] = df.model.astype(str).str.split("/").str[-1]
    return df


def pretty(m: str) -> str:
    """Short name; a dagger marks models with a run whose forced-choice answers are doubtful."""
    t = short_names(pd.read_csv(RESULTS / "m1_analysis_option_mass.csv"))
    low = (t[t.model == m].median_mass < LOW_MASS).any()
    return m.replace("-Instruct", "").replace("-v0.3", "") + ("†" if low else "")


def style_axis(ax, ylabel=None, ylim=(0, 1)):
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    if ylabel:
        ax.set_ylabel(ylabel)


def bars(ax, x0, width, rows, value, lo, hi):
    """One bar per variant at x0 + offset, with CI whiskers."""
    for i, v in enumerate(VARIANTS):
        r = rows[rows.prompt_variant == v]
        if r.empty:
            continue
        y, l, h = float(r[value].iloc[0]), float(r[lo].iloc[0]), float(r[hi].iloc[0])
        x = x0 + (i - 1) * width
        ax.bar(x, y, width * 0.92, color=COLOR[v], hatch=HATCH[v], edgecolor="white", linewidth=0.6, zorder=2)
        ax.errorbar(x, y, yerr=[[y - l], [h - y]], fmt="none", ecolor=TEXT, elinewidth=0.7, capsize=1.5, zorder=3)


def legend(fig, **kw):
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLOR[v], hatch=HATCH[v], edgecolor="white") for v in VARIANTS]
    fig.legend(handles, [LABEL[v] for v in VARIANTS], frameon=False, ncol=3, handlelength=1.4, **kw)


def save(fig, name: str):
    FIGS.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf/.png")


# ---------------------------------------------------------------------------- figures
def fig_transform(acc: pd.DataFrame):
    """Clear items: accuracy when the answer is / is not the relation word (viewpoint conversion)."""
    t = acc[acc.slice == "clear: needs_transform"]
    ms = models()
    fig, axes = plt.subplots(1, len(ms), figsize=(6.3, 2.1), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), ms):
        for j, level in enumerate(["no_transform", "transform"]):
            bars(ax, j, 0.26, t[(t.model == m) & (t.level == level)], "accuracy", "ci_low", "ci_high")
        ax.axhline(0.25, color=REF, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        ax.set_xticks([0, 1], ["No conversion\nneeded", "Conversion\nneeded"])
        ax.set_title(pretty(m), color=TEXT)
        style_axis(ax, "Accuracy (clear items)" if ax is np.atleast_1d(axes)[0] else None)
    np.atleast_1d(axes)[-1].text(1.45, 0.25, "chance", color=TEXT2, fontsize=7, va="center", ha="left")
    legend(fig, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    save(fig, "m1_fig_transform")


def fig_echo(echo: pd.DataFrame):
    """Share of answers that repeat the context's relation word where that is always wrong."""
    t = echo[echo.subset == "clear: needs transform"]
    ms = models()
    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    for j, m in enumerate(ms):
        bars(ax, j, 0.26, t[t.model == m], "echo_rate", "ci_low", "ci_high")
    ax.set_xticks(range(len(ms)), [pretty(m) for m in ms])
    style_axis(ax, "Answers repeating the\nrelation word")
    ax.set_title("Clear items that need a viewpoint conversion", color=TEXT)
    legend(fig, loc="upper center", bbox_to_anchor=(0.55, 1.13))
    save(fig, "m1_fig_echo")


def fig_prompt_effect(paired: pd.DataFrame):
    """Accuracy change vs the standard prompt, per model (paired on the same items)."""
    t = paired[(paired.subset == "all") & paired.comparison.str.endswith("- standard")]
    ms = models()
    fig, ax = plt.subplots(figsize=(3.1, 1.9))
    for i, v in enumerate(["chain_of_thought", "viewpoint_first"]):
        r = t[t.comparison == f"{v} - standard"].set_index("model").reindex(ms)
        y = np.arange(len(ms)) + (i - 0.5) * 0.28
        ax.errorbar(r["diff"], y, xerr=[r["diff"] - r.diff_ci_low, r.diff_ci_high - r["diff"]], fmt=MARKER[v],
                    color=COLOR[v], markersize=5, elinewidth=1.2, capsize=0, label=LABEL[v],
                    markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    ax.axvline(0, color=REF, linewidth=0.8, zorder=1)
    ax.set_yticks(range(len(ms)), [pretty(m) for m in ms])
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("Accuracy change vs standard prompt")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.2f}" if v else "0"))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.22), ncol=2, handletextpad=0.3)
    save(fig, "m1_fig_prompt_effect")


def fig_stated(svi: pd.DataFrame):
    """Viewpoint-first, clear items: does the declared perspective follow the question or the context?"""
    t = svi[svi.cue == "clear"].set_index("model").reindex(models())
    fig, ax = plt.subplots(figsize=(3.1, 1.9))
    x = np.arange(len(t))
    w = 0.34
    specs = [("stated_matches_question", "Matches the question's perspective", "#6b6b6b", ""),
             ("stated_matches_intended", "Matches the context's frame (correct)", COLOR["viewpoint_first"], "\\\\\\\\")]
    for i, (col, lab, c, h) in enumerate(specs):
        xs = x + (i - 0.5) * w
        ax.bar(xs, t[col], w * 0.92, color=c, hatch=h, edgecolor="white", linewidth=0.6, label=lab, zorder=2)
        for xi, val in zip(xs, t[col]):
            ax.text(xi, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=6.5, color=TEXT2)
    ax.axhline(0.5, color=REF, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    ax.text(len(t) - 0.5, 0.5, " chance", color=TEXT2, fontsize=7, va="center", ha="left")
    ax.set_xticks(x, [pretty(m).rstrip("†") for m in t.index])  # viewpoint-first runs only
    style_axis(ax, "Share of declared\nperspectives", (0, 1.08))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.3), ncol=1, handlelength=1.4)
    save(fig, "m1_fig_stated_perspective")


def fig_confusion(conf: pd.DataFrame, mass: pd.DataFrame):
    """Intended vs implied frame on clear items whose two readings differ (row-normalised)."""
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])
    ms, rows, cols = models(), ["relative", "intrinsic"], ["relative", "intrinsic", "neither"]
    fig, axes = plt.subplots(len(ms), 3, figsize=(6.3, 4.6), layout="constrained")
    for i, m in enumerate(ms):
        for j, v in enumerate(VARIANTS):
            ax = axes[i, j]
            g = conf[(conf.model == m) & (conf.prompt_variant == v)]
            z = g.pivot(index="intended", columns="implied", values="share").loc[rows, cols].to_numpy()
            im = ax.imshow(z, cmap=cmap, vmin=0, vmax=1, aspect="auto")
            for y in range(2):
                for x in range(3):
                    ax.text(x, y, f"{z[y, x]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if z[y, x] > 0.6 else TEXT)
            ax.set_xticks(range(3), [c.capitalize() for c in cols] if i == len(ms) - 1 else [""] * 3)
            ax.set_yticks(range(2), [r.capitalize() for r in rows] if j == 0 else [""] * 2)
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
            ax.set_xticks([0.5, 1.5], minor=True)
            ax.set_yticks([0.5], minor=True)
            ax.grid(which="minor", color="white", linewidth=2)
            ax.tick_params(which="minor", length=0)
            low = float(mass[(mass.model == m) & (mass.prompt_variant == v)].median_mass.iloc[0]) < LOW_MASS
            name = m.replace("-Instruct", "").replace("-v0.3", "")
            ax.set_title(f"{name}, {LABEL[v].lower()}{'†' if low else ''}", fontsize=7.5)
    fig.supxlabel("Frame implied by the answer", fontsize=8, color=TEXT2)
    fig.supylabel("Intended frame", fontsize=8, color=TEXT2)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, label="Share of items in row")
    cb.outline.set_visible(False)
    save(fig, "m1_fig_confusion")


def main() -> None:
    fig_confusion(short_names(pd.read_csv(RESULTS / "m1_analysis_confusion.csv")),
                  short_names(pd.read_csv(RESULTS / "m1_analysis_option_mass.csv")))
    acc = short_names(pd.read_csv(RESULTS / "m1_analysis_accuracy.csv"))
    fig_transform(acc)
    fig_echo(short_names(pd.read_csv(RESULTS / "m1_analysis_echo.csv")))
    fig_prompt_effect(short_names(pd.read_csv(RESULTS / "m1_analysis_paired.csv")))
    fig_stated(short_names(pd.read_csv(RESULTS / "m1_analysis_stated_vs_implied.csv")))


if __name__ == "__main__":
    main()
