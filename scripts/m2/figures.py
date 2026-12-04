"""M2 figures for the report, from the tables written by analyze.py.

    python scripts/m2/figures.py          # writes figures/m2_fig_*.pdf and .png

Colours: prompt variants keep M1's colours; modes (image / text-only / blind) have their own pair plus gray, with
hatches or markers as a second cue. Error bars are 95% scene-level bootstrap CIs. Exact numbers: results/m2_analysis.md.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.m2_vlm.comfort import shift
from leftofwhom.m2_vlm.metrics import distinguishable

RESULTS, FIGS = REPO_ROOT / "results", REPO_ROOT / "figures"
CFG = load_config(REPO_ROOT / "configs" / "m2_vlm.yaml")
MODELS = [m["id"].split("/")[-1] for m in CFG["models"]]
PRETTY = {m: m.replace("-Instruct", "").replace("-hf", "").replace("llava-1.5-7b", "LLaVA-1.5-7B") for m in MODELS}

MODES = ["image", "text_camera", "text_only", "blind"]
SCENE_MODES = MODES[:3]   # modes that contain the scene
MODE_LABEL = {"image": "Image", "text_camera": "Text, camera view", "text_only": "Text, compass", "blind": "Neither (blind)"}
MODE_COLOR = {"image": "#6a4ce2", "text_camera": "#ee7fac", "text_only": "#f2a600", "blind": "#9c9c9c"}
MODE_HATCH = {"image": "", "text_camera": "\\\\\\\\", "text_only": "////", "blind": ".."}
MODE_LINE = {"image": "-", "text_camera": (0, (1, 1)), "text_only": (0, (4, 1.5))}
VAR_LABEL = {"chain_of_thought": "Chain-of-thought", "viewpoint_first": "Viewpoint-first"}
VAR_COLOR = {"chain_of_thought": "#f47230", "viewpoint_first": "#00b894"}   # as in M1's figures
VAR_MARKER = {"chain_of_thought": "s", "viewpoint_first": "D"}
VIEWS = ["camera", "addressee", "reference"]
VIEW_LABEL = {"none": "not stated", "camera": "camera", "addressee": "woman", "reference": "object"}
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
ALWAYS_NO = 1 - 17 / 36   # a relation holds at 17 of 36 positions

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "hatch.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"m2_analysis_{name}.csv")


def save(fig, name: str) -> None:
    FIGS.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf/.png")


def fig_accuracy() -> None:
    """Accuracy per question viewpoint and mode, standard prompt, scenes whose reference object has a front."""
    t = table("accuracy").query("slice == 'viewpoint' and prompt_variant == 'standard'")
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6.3, 2.2), sharey=True)
    w = 0.2
    for ax, m in zip(axes, MODELS):
        for i, mode in enumerate(MODES):
            r = t[(t.model == m) & (t["mode"] == mode)].set_index("level").reindex(VIEWS)
            x = np.arange(3) + (i - 1.5) * w
            ax.bar(x, r.accuracy, w * 0.92, color=MODE_COLOR[mode], hatch=MODE_HATCH[mode], edgecolor="white", linewidth=0.6, zorder=2)
            ax.errorbar(x, r.accuracy, yerr=[r.accuracy - r.ci_low, r.ci_high - r.accuracy], fmt="none", ecolor=TEXT,
                        elinewidth=0.7, capsize=1.5, zorder=3)
        ax.axhline(ALWAYS_NO, color=REF, linewidth=0.8, linestyle=(0, (3, 2)), zorder=4)
        ax.set_xticks(range(3), [VIEW_LABEL[v] for v in VIEWS])
        ax.set_xlabel("Viewpoint named in the question")
        ax.set_title(PRETTY[m])
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Accuracy")
    axes[-1].annotate('always "no"', (2.43, ALWAYS_NO), xytext=(3, 0), textcoords="offset points", fontsize=7, color=TEXT2,
                      va="center", annotation_clip=False)
    fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor=MODE_COLOR[k], hatch=MODE_HATCH[k], edgecolor="white") for k in MODES],
               [MODE_LABEL[k] for k in MODES], frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    save(fig, "m2_fig_accuracy")


def raw_rows() -> pd.DataFrame:
    """Standard-prompt rows on scenes where the three frames predict different answers."""
    out = []
    for m in MODELS:
        for mode in SCENE_MODES:
            d = pd.read_csv(RESULTS / f"m2_comfort_{mode}_standard_test_{m}.csv",
                            usecols=["dataset", "relation", "facing", "viewpoint", "angle", "p_yes", "scene"], keep_default_na=False)
            d = d[d.dataset != "ball"].assign(model=m, mode=mode)
            out.append(d[[distinguishable(r, f) for r, f in zip(d.relation, d.facing)]])
    return pd.concat(out)


def fig_curves() -> None:
    """Mean P(yes) around the circle, rotated so the camera's answer peaks at 0, the woman's at -90, the object's at +90."""
    d = raw_rows()
    sh = [shift("camera", r, f) for r, f in zip(d.relation, d.facing)]
    d["x"] = (d.angle + np.array(sh) + 180) % 360 - 180
    cols = ["none", *VIEWS]
    peak = {"camera": 0, "addressee": -90, "reference": 90}
    fig, axes = plt.subplots(len(MODELS), 4, figsize=(6.6, 2.9), sharex=True, sharey=True)
    for i, (row, m) in enumerate(zip(axes, MODELS)):
        for ax, v in zip(row, cols):
            for mode in SCENE_MODES:
                c = d[(d.model == m) & (d["mode"] == mode) & (d.viewpoint == v)].groupby("x").p_yes.mean()
                c = pd.concat([c, pd.Series({180: c.get(-180)})])
                ax.plot(c.index, c, color=MODE_COLOR[mode], linewidth=1.6, linestyle=MODE_LINE[mode], zorder=3)
            for k, p in peak.items():
                hit = k == v
                ax.axvline(p, color=TEXT if hit else GRID, linewidth=0.9 if hit else 0.7, zorder=1)
            ax.set_ylim(0, 1)
            ax.set_xticks([-90, 0, 90], ["W", "C", "O"])
            ax.tick_params(length=0)
            if i == 0:
                ax.set_title("No viewpoint stated" if v == "none" else f"Asked: {VIEW_LABEL[v]}")
        row[0].set_ylabel(f"{PRETTY[m]}\nmean P(yes)")
    fig.supxlabel("Target position around the object; relation holds best there for W = woman, C = camera, O = object", fontsize=8, color=TEXT2, y=-0.03)
    fig.legend([plt.Line2D([], [], color=MODE_COLOR[k], linewidth=1.6, linestyle=MODE_LINE[k]) for k in SCENE_MODES]
               + [plt.Line2D([], [], color=TEXT, linewidth=0.9)],
               [*(MODE_LABEL[k] for k in SCENE_MODES), "correct peak"], frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    save(fig, "m2_fig_curves")


def fig_implied() -> None:
    """Share of curves whose best-fitting frame is each frame (rows: viewpoint asked), standard prompt."""
    t = table("implied_frame").query("prompt_variant == 'standard'")
    cols, rows = [*VIEWS, "none"], ["none", *VIEWS]
    fig, axes = plt.subplots(len(MODELS), 3, figsize=(5.6, 3.5), sharex=True, sharey=True)
    for ax, (m, mode) in zip(axes.flat, [(m, k) for m in MODELS for k in SCENE_MODES]):
        r = t[(t.model == m) & (t["mode"] == mode)].set_index("viewpoint").reindex(rows)
        z = r[cols].div(r.n_curves, axis=0).to_numpy(float)
        ax.imshow(z, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#257de0", "#0e3d7e"]), vmin=0, vmax=1, aspect="auto")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{z[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if z[i, j] > 0.45 else TEXT)
            if i:
                ax.add_patch(plt.Rectangle((i - 1.5, i - 0.5), 1, 1, fill=False, edgecolor=TEXT, linewidth=1))
        ax.set_xticks(range(4), ["camera", "woman", "object", "no fit"], rotation=35, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(4), [VIEW_LABEL[v] for v in rows])
        ax.set_title(f"{PRETTY[m]}\n{MODE_LABEL[mode]}", fontsize=8)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Viewpoint asked")
    fig.tight_layout()
    fig.supxlabel(f"Frame the answers follow (n = {int(t.n_curves.min())} curves per row; boxes = correct)", fontsize=8, color=TEXT2, y=-0.04)
    save(fig, "m2_fig_implied_frame")


def fig_prompt_effect() -> None:
    """Accuracy change vs the standard prompt on the same items."""
    t = table("prompting")
    t = t[t.comparison.str.endswith("- standard") & t["mode"].isin(SCENE_MODES)]
    subsets = ["all clear", *VIEWS]
    labels = ["all", *(VIEW_LABEL[v] for v in VIEWS)]
    fig, axes = plt.subplots(len(MODELS), 3, figsize=(6.8, 3.2), sharex=True, sharey=True)
    for row, m in zip(axes, MODELS):
        for ax, mode in zip(row, SCENE_MODES):
            for i, v in enumerate(VAR_LABEL):
                r = t[(t.model == m) & (t["mode"] == mode) & (t.comparison == f"{v} - standard")].set_index("subset").reindex(subsets)
                y = np.arange(4) + (i - 0.5) * 0.3
                ax.errorbar(r["diff"], y, xerr=[r["diff"] - r.ci_low, r.ci_high - r["diff"]], fmt=VAR_MARKER[v], color=VAR_COLOR[v],
                            markersize=5, elinewidth=1.2, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
            ax.axvline(0, color=REF, linewidth=0.8, zorder=1)
            ax.set_title(f"{PRETTY[m]}\n{MODE_LABEL[mode]}")
            ax.xaxis.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.set_yticks(range(4), labels)
    axes[0, 0].invert_yaxis()
    axes[0, 0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    for ax in axes[:, 0]:
        ax.set_ylabel("Viewpoint asked")
    for ax in axes[-1]:
        ax.set_xlabel("Accuracy change\nvs standard prompt")
    fig.tight_layout()
    fig.legend([plt.Line2D([], [], color=VAR_COLOR[v], marker=VAR_MARKER[v], linestyle="") for v in VAR_LABEL], list(VAR_LABEL.values()),
               frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "m2_fig_prompt_effect")


if __name__ == "__main__":
    fig_accuracy()
    fig_curves()
    fig_implied()
    fig_prompt_effect()
