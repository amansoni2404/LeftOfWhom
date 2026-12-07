"""Generate publication figures for M4 activation steering results."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from leftofwhom.common.config import REPO_ROOT

RESULTS = REPO_ROOT / "results"
FIGS = REPO_ROOT / "figures"

MODELS = [
    ("Qwen2.5-7B-Instruct", "Qwen2.5-7B", 20, 5.0),
    ("Llama-3.1-8B-Instruct", "Llama-3.1-8B", 15, 6.0),
    ("Mistral-7B-Instruct-v0.3", "Mistral-7B-v0.3", 16, 3.0),
]

TEXT, TEXT2, GRID, REF = "#191919", "#555555", "#e6e6e6", "#999999"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "text.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "hatch.linewidth": 0.6,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    }
)


def _save(fig, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def _load_dev_layer_curve(short: str, layer: int) -> pd.DataFrame:
    frames = []
    for pat in (
        f"m4_dev_sweep_uniform_n512_{short}.csv",
        f"m4_dev_sweep_uniform_n512_highalpha_{short}.csv",
        f"m4_dev_sweep_uniform_n512_refine_{short}.csv",
        f"m4_dev_sweep_uniform_n512_peak15_{short}.csv",
    ):
        p = RESULTS / pat
        if p.exists():
            frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    base = df[df["alpha"] == 0.0].iloc[[0]].copy()
    base["layer"] = layer
    sub = df[(df["layer"] == layer) & (df["alpha"] != 0.0)]
    combined = pd.concat([base, sub], ignore_index=True)
    return combined.drop_duplicates(subset=["alpha"], keep="last").sort_values("alpha")


def fig_dev_curves() -> None:
    """Plot dev accuracy and ARC-Easy side effects vs steering strength alpha."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
    for ax, (short, label, layer, chosen) in zip(axes, MODELS):
        curve = _load_dev_layer_curve(short, layer)
        ax.plot(curve["alpha"], curve["accuracy"] * 100, marker="o", ms=4, lw=1.8, color="#257de0", label="FoREST dev (n=512)")
        ax.plot(curve["alpha"], curve["acc_general_qa"] * 100, marker="s", ms=4, lw=1.6, ls="--", color="#00b894", label="ARC-Easy (n=200)")
        ax.plot(curve["alpha"], curve["acc_spatial_nofront"] * 100, marker="^", ms=4, lw=1.3, ls=":", color="#f47230", label="Spatial no-front (n=200)")
        ax.axvline(0.0, color=REF, lw=0.8, ls=":")
        ax.axvline(chosen, color="#d63031", lw=1.0, ls="-.")
        ax.text(chosen + 0.15, 36, f"chosen\nalpha={chosen:g}", color="#d63031", fontsize=7)
        ax.set_title(f"{label} (Layer {layer})")
        ax.set_xlabel("Steering strength (alpha)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_ylim(30, 103)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    _save(fig, "m4_fig_dev_curves")


def fig_test_comparison() -> None:
    """Plot forest_test accuracy across methods and side-effect stability."""
    acc_df = pd.read_csv(RESULTS / "m4_analysis_accuracy.csv")
    m1_df = pd.read_csv(RESULTS / "m1_analysis_accuracy.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [1.65, 1.0]})
    x = np.arange(len(MODELS))
    methods = [
        ("baseline", "Baseline (standard)", "#95a5a6", ""),
        ("m1_cot", "Chain-of-thought", "#f47230", "////"),
        ("m1_vf", "Viewpoint-first", "#e17055", "\\\\\\\\"),
        ("m3_steered", "Probe-weight steering", "#6c5ce7", ".."),
        ("m4_steered", "Diff-of-means steering", "#257de0", ""),
    ]
    width = 0.155
    for idx, (key, title, color, hatch) in enumerate(methods):
        vals, errs_lo, errs_hi = [], [], []
        for short, _, _, _ in MODELS:
            if key in ("m1_cot", "m1_vf"):
                pv = "chain_of_thought" if key == "m1_cot" else "viewpoint_first"
                r = m1_df[m1_df["model"].str.endswith(short) & (m1_df["prompt_variant"] == pv) & (m1_df["level"] == "all")].iloc[0]
                v, lo, hi = float(r["accuracy"]), float(r["ci_low"]), float(r["ci_high"])
            else:
                r = acc_df[(acc_df["model"] == short) & (acc_df["condition"] == key) & (acc_df["domain"] == "forest") & (acc_df["slice"] == "all")].iloc[0]
                v, lo, hi = float(r["accuracy"]), float(r["ci_low"]), float(r["ci_high"])
            vals.append(v * 100)
            errs_lo.append((v - lo) * 100)
            errs_hi.append((hi - v) * 100)
        offset = (idx - 2) * width
        ax1.bar(
            x + offset,
            vals,
            width=width,
            color=color,
            hatch=hatch,
            edgecolor="#ffffff",
            yerr=[errs_lo, errs_hi],
            capsize=2,
            error_kw={"lw": 0.8, "ecolor": TEXT},
            label=title,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in MODELS])
    ax1.set_ylabel("FoREST test accuracy (%)")
    ax1.set_title("FoREST test (n=5,182): Steering vs. prompting")
    ax1.set_ylim(30, 82)
    ax1.grid(axis="y", color=GRID, lw=0.6)
    ax1.legend(frameon=False, ncol=2, loc="upper right")

    se_bars = [
        ("baseline", "general_qa", "ARC-Easy (base)", "#b2bec3", ""),
        ("m4_steered", "general_qa", "ARC-Easy (steered)", "#00b894", ""),
        ("baseline", "spatial_nofront", "No-front (base)", "#dfe6e9", "////"),
        ("m4_steered", "spatial_nofront", "No-front (steered)", "#257de0", "////"),
    ]
    w2 = 0.18
    for idx, (cond, slc, title, color, hatch) in enumerate(se_bars):
        vals, errs_lo, errs_hi = [], [], []
        for short, _, _, _ in MODELS:
            r = acc_df[(acc_df["model"] == short) & (acc_df["condition"] == cond) & (acc_df["domain"] == "side_effects") & (acc_df["slice"] == slc)].iloc[0]
            v, lo, hi = float(r["accuracy"]), float(r["ci_low"]), float(r["ci_high"])
            vals.append(v * 100)
            errs_lo.append((v - lo) * 100)
            errs_hi.append((hi - v) * 100)
        offset = (idx - 1.5) * w2
        ax2.bar(
            x + offset,
            vals,
            width=w2,
            color=color,
            hatch=hatch,
            edgecolor="#ffffff",
            yerr=[errs_lo, errs_hi],
            capsize=2,
            error_kw={"lw": 0.8, "ecolor": TEXT},
            label=title,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in MODELS])
    ax2.set_ylabel("Side-effect test accuracy (%)")
    ax2.set_title("Held-out side effects (n=200 each)")
    ax2.set_ylim(60, 105)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.legend(frameon=False, ncol=2, loc="lower right")

    fig.tight_layout()
    _save(fig, "m4_fig_test_comparison")


def fig_mechanism() -> None:
    """Plot conversion vs no-conversion shifts and uniform vs targeted dev gains."""
    acc_df = pd.read_csv(RESULTS / "m4_analysis_accuracy.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.3))

    x = np.arange(len(MODELS))
    w = 0.18
    series = [
        ("baseline", "no_transform", "No-transform (base)", "#b2bec3", ""),
        ("m4_steered", "no_transform", "No-transform (steered)", "#257de0", ""),
        ("baseline", "transform", "Transform (base)", "#fab1a0", "////"),
        ("m4_steered", "transform", "Transform (steered)", "#d63031", "////"),
    ]
    for idx, (cond, slc, title, color, hatch) in enumerate(series):
        vals = []
        for short, _, _, _ in MODELS:
            r = acc_df[(acc_df["model"] == short) & (acc_df["condition"] == cond) & (acc_df["domain"] == "forest") & (acc_df["slice"] == slc)].iloc[0]
            vals.append(float(r["accuracy"]) * 100)
        ax1.bar(x + (idx - 1.5) * w, vals, width=w, color=color, hatch=hatch, edgecolor="#ffffff", label=title)
    ax1.axhline(25.0, color=REF, lw=0.8, ls=":")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in MODELS])
    ax1.set_ylabel("Clear-item accuracy (%)")
    ax1.set_title("Why accuracy rises: no-transform vs. transform")
    ax1.set_ylim(0, 102)
    ax1.grid(axis="y", color=GRID, lw=0.6)
    ax1.legend(frameon=False, ncol=2, loc="upper right")

    uni_gains, tgt_gains = [], []
    for short, _, layer, chosen in MODELS:
        u = _load_dev_layer_curve(short, layer)
        base_acc = float(u[u["alpha"] == 0.0]["accuracy"].iloc[0])
        uni_chosen = float(u[u["alpha"] == chosen]["accuracy"].iloc[0])
        t = pd.read_csv(RESULTS / f"m4_dev_sweep_targeted_n512_{short}.csv")
        tgt_best = float(t["accuracy"].max())
        uni_gains.append((uni_chosen - base_acc) * 100)
        tgt_gains.append((tgt_best - base_acc) * 100)

    w2 = 0.30
    ax2.bar(x - w2 / 2, uni_gains, width=w2, color="#257de0", label="Uniform steering (chosen dev)")
    ax2.bar(x + w2 / 2, tgt_gains, width=w2, color="#f47230", hatch="////", edgecolor="#ffffff", label="Targeted steering (best dev)")
    for i, (u, tg) in enumerate(zip(uni_gains, tgt_gains)):
        ax2.text(i - w2 / 2, u + 0.5, f"+{u:.1f}", ha="center", fontsize=7)
        ax2.text(i + w2 / 2, tg + 0.5, f"+{tg:.1f}", ha="center", fontsize=7)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in MODELS])
    ax2.set_ylabel("Dev accuracy gain over baseline (pp)")
    ax2.set_title("Uniform vs. frame-targeted steering on dev")
    ax2.set_ylim(0, 28)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    _save(fig, "m4_fig_mechanism")


def fig_m3_cosine() -> None:
    """Plot layer-wise cosine similarity between M4 diff_means and M3 probe weights."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
    styles = [
        ("forest", "intended", "FoREST intended probe (W)", "#257de0", "-"),
        ("synthetic", "intended", "Synthetic intended probe (W)", "#00b894", "--"),
        ("forest", "implied_all", "FoREST implied probe (W)", "#f47230", ":"),
    ]
    for ax, (short, label, layer, _) in zip(axes, MODELS):
        df = pd.read_csv(RESULTS / f"m4_m3_cosine_{short}.csv")
        for ds, tgt, title, color, ls in styles:
            sub = df[(df["m3_dataset"] == ds) & (df["m3_target"] == tgt)].sort_values("layer")
            ax.plot(sub["layer"], sub["cos_m3_W_vs_m4_dm"], color=color, ls=ls, lw=1.7, label=title)
        ax.axvline(layer, color="#d63031", lw=1.0, ls="-.")
        ax.axhline(0.0, color=REF, lw=0.7, ls=":")
        ax.text(layer + 0.5, 0.78, f"L{layer}", color="#d63031", fontsize=7.5)
        ax.set_title(label)
        ax.set_xlabel("Decoder layer")
        ax.set_ylim(-0.2, 0.88)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("Cosine similarity with diff-of-means")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, "m4_fig_m3_cosine")


def main() -> None:
    """Generate all M4 figures."""
    fig_dev_curves()
    fig_test_comparison()
    fig_mechanism()
    fig_m3_cosine()
    print("wrote m4_fig_dev_curves, m4_fig_test_comparison, m4_fig_mechanism, m4_fig_m3_cosine")


if __name__ == "__main__":
    main()
