"""M3: figures and the headline table for RQ3 (local, reads results/m3_summary_probe_*.csv).

    python scripts/m3/figures.py

Writes figures/m3_intended_layers.png, figures/m3_implied_layers.png, figures/m3_probe_vs_baseline.png
and results/m3_summary_headline.csv (peak layer, accuracy at the peak and the median over the middle half
of the layers, which is not affected by picking the best layer on the test set).
"""

from __future__ import annotations

import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from leftofwhom.common.config import REPO_ROOT  # noqa: E402

RES, FIG = REPO_ROOT / "results", REPO_ROOT / "figures"
MODELS = ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3"]
TITLES = {"Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
          "Mistral-7B-Instruct-v0.3": "Mistral-7B-v0.3"}

# validated categorical slots 1-3 (blue, orange, aqua), light surface; see the dataviz palette
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white"})


def load() -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(RES / "m3_summary_probe_*.csv"))):
        d = pd.read_csv(f)
        d["dataset"] = Path(f).stem.split("_")[3]          # m3_summary_probe_<dataset>_<model>
        d["short"] = d.model.str.split("/").str[-1]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def sel(d, model, target, scheme, src_train, position):
    s = d[(d.short == model) & (d.target == target) & (d.scheme == scheme) & (d.src_train == src_train)
          & (d.position == position)]
    return s.sort_values("layer")


def style_axes(ax, ylim=(0.4, 1.02)):
    ax.set_ylim(*ylim)
    ax.set_xlabel("layer (0 = embeddings)")
    ax.tick_params(length=0)


def line(ax, s, col, color, marker, ls="-", label=None):
    ax.plot(s.layer, s[col], color=color, lw=2, ls=ls, marker=marker, ms=6, markevery=4,
            markeredgecolor="white", markeredgewidth=1.5, label=label, solid_capstyle="round")


def layer_figure(d, name, target, series, ylim, title, baseline):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, m in zip(axes, MODELS):
        for label, scheme, src, pos, col, color, marker, ls in series:
            s = sel(d, m, target, scheme, src, pos)
            line(ax, s, col, color, marker, ls, label)
        if baseline:
            s = sel(d, m, target, *baseline)
            ax.axhline(s.acc_symbolic_baseline.iloc[0], color=GREY, lw=1.5, ls="--", label="linear symbolic baseline (answer + setup, no hidden states)")
        ax.axhline(0.5, color=MUTED, lw=1, ls=":", label="chance")
        ax.set_title(TITLES[m], loc="left", fontsize=14, fontweight="bold")
        style_axes(ax, ylim)
    axes[0].set_ylabel("balanced accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3 if len(l) > 4 else len(l), frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def bars_figure(d, name):
    cats = [("Synthetic\nscene CV", "implied_all", "scene_cv", "synthetic"),
            ("Synthetic\nunseen orientation", "implied_all", "heldout_orientation", "synthetic"),
            ("Synthetic\nunseen perspective", "implied_all", "heldout_perspective", "synthetic"),
            ("FoREST\ntrain to test", "implied_all", "train_test", "forest_train"),
            ("FoREST\nsynthetic to test", "implied_all", "transfer", "synthetic")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for ax, m in zip(axes, MODELS):
        for i, (lab, target, scheme, src) in enumerate(cats):
            s = sel(d, m, target, scheme, src, "answer")
            s1 = s[s.layer > 0]
            b = s1.loc[s1.acc.idxmax()]
            y = len(cats) - 1 - i
            ax.barh(y + 0.19, b.acc, height=0.34, color=BLUE, zorder=3)
            ax.barh(y - 0.19, b.acc_symbolic_baseline, height=0.34, color=GREY, zorder=3)
            ax.text(b.acc + 0.01, y + 0.19, f"{b.acc:.2f}", va="center", fontsize=10, color=INK)
            ax.text(b.acc_symbolic_baseline + 0.01, y - 0.19, f"{b.acc_symbolic_baseline:.2f}", va="center",
                    fontsize=10, color=MUTED)
        ax.axvline(0.5, color=MUTED, lw=1, ls=":")
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels([c[0] for c in cats][::-1], fontsize=10.5)
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("balanced accuracy")
        ax.set_title(TITLES[m], loc="left", fontsize=14, fontweight="bold")
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=BLUE), Patch(color=GREY)], ["probe on hidden states (best layer)",
              "linear symbolic baseline (model's answer + setup)"], loc="lower center", ncol=2, frameon=False,
              fontsize=11, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Implied frame: gains over the answer-only baseline are inconsistent, and the probe fails across perspective and dataset",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def headline(d) -> pd.DataFrame:
    rows = []
    for (m, ds, target, scheme, src, pos), g in d.groupby(["short", "dataset", "target", "scheme", "src_train", "position"]):
        g = g.sort_values("layer")
        n = g.layer.max()
        g1 = g[g.layer > 0]
        b = g1.loc[g1.acc.idxmax()]
        mid = g[(g.layer >= n // 4) & (g.layer <= 3 * n // 4)]
        rows.append(dict(model=m, dataset=ds, target=target, scheme=scheme, src_train=src, position=pos,
                         peak_layer=int(b.layer), acc_peak=b.acc, acc_median_mid_layers=round(mid.acc.median(), 4),
                         acc_hewitt_liang_at_peak=b.acc_hewitt_liang, selectivity_at_peak=b.selectivity_hewitt_liang,
                         acc_symbolic_baseline=b.acc_symbolic_baseline, n_test=b.n_test))
    return pd.DataFrame(rows).round(4)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    d = load()
    layer_figure(d, "m3_intended_layers.png", "intended",
                 [("FoREST train to test", "train_test", "forest_train", "answer", "acc", BLUE, "o", "-"),
                  ("synthetic to FoREST test", "transfer", "synthetic", "answer", "acc", ORANGE, "s", "-"),
                  ("synthetic, unseen cue phrasing", "heldout_phrasing", "synthetic", "answer", "acc", AQUA, "^", "-"),
                  ("control task (Hewitt & Liang), FoREST", "train_test", "forest_train", "answer", "acc_hewitt_liang", GREY, None, "--")],
                 (0.4, 1.03), "The cue's frame is decodable from layer 1 on; probes trained on synthetic data transfer to FoREST from the middle layers", None)
    layer_figure(d, "m3_implied_layers.png", "implied_all",
                 [("FoREST train to test, answer token", "train_test", "forest_train", "answer", "acc", BLUE, "o", "-"),
                  ("synthetic to FoREST test, answer token", "transfer", "synthetic", "answer", "acc", ORANGE, "s", "-"),
                  ("FoREST train to test, last context token", "train_test", "forest_train", "context_end", "acc", AQUA, "^", "-")],
                 (0.4, 1.0), "The implied frame is readable only at the answer token, and only slightly above the answer-based baseline",
                 ("train_test", "forest_train", "answer"))
    bars_figure(d, "m3_probe_vs_baseline.png")
    h = headline(d)
    h.to_csv(RES / "m3_summary_headline.csv", index=False)
    print(h[h.scheme.isin(["train_test", "transfer", "scene_cv"])].to_string(index=False))


if __name__ == "__main__":
    main()
