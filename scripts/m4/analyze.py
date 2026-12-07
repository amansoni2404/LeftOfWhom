"""Statistical analysis and summary tables for M4 steering results."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from leftofwhom.common.config import REPO_ROOT, load_config

RESULTS = REPO_ROOT / "results"

M3_TEST_FILES = {
    "Qwen2.5-7B-Instruct": "m4_m3_steered_test_forest_intended_Qwen2.5-7B-Instruct.csv",
    "Llama-3.1-8B-Instruct": "m4_m3_steered_test_synthetic_intended_Llama-3.1-8B-Instruct.csv",
    "Mistral-7B-Instruct-v0.3": "m4_m3_steered_test_forest_intended_Mistral-7B-Instruct-v0.3.csv",
}

M3_SE_FILES = {
    "Qwen2.5-7B-Instruct": "m4_m3_side_effects_test_forest_intended_Qwen2.5-7B-Instruct.csv",
    "Llama-3.1-8B-Instruct": "m4_m3_side_effects_test_synthetic_intended_Llama-3.1-8B-Instruct.csv",
    "Mistral-7B-Instruct-v0.3": "m4_m3_side_effects_test_forest_intended_Mistral-7B-Instruct-v0.3.csv",
}


def scenario_id(item_id: str) -> str:
    """Extract FoREST scenario identifier from an item_id."""
    parts = item_id.split("-", 2)
    return f"{parts[0]}-{parts[2].split('_')[0]}"


def cluster_boot(values: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int = 595) -> tuple[float, float, float]:
    """Mean and 95% CI resampling whole scenarios."""
    g = pd.DataFrame({"v": values, "c": clusters}).groupby("c").v.agg(["sum", "count"])
    s, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def item_boot(values: np.ndarray, n_boot: int, seed: int = 595) -> tuple[float, float, float]:
    """Mean and 95% bootstrap CI resampling individual items."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cluster_boot_diff(
    a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int = 595
) -> tuple[float, float, float]:
    """Paired mean(a) - mean(b) and 95% scenario-level bootstrap CI."""
    g = pd.DataFrame({"d": a - b, "c": clusters}).groupby("c").d.agg(["sum", "count"])
    s, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    tail = math.exp(m) * sum(math.exp(x - m) for x in logs)
    return min(1.0, 2 * tail)


def holm(pvals: list[float]) -> list[float]:
    """Apply Holm-Bonferroni correction."""
    order = sorted(range(len(pvals)), key=pvals.__getitem__)
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def _load_forest_df(path: Path, model_short: str, condition: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["model_short"] = model_short
    df["condition"] = condition
    df["correct"] = df["correct"].astype(int)
    df["echo"] = (df["prediction"] == df["relation"]).astype(int)
    df["scenario"] = df["item_id"].map(scenario_id)
    return df


def _load_se_df(path: Path, model_short: str, condition: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["model_short"] = model_short
    df["condition"] = condition
    df["correct"] = df["correct"].astype(int)
    return df


def build_accuracy_table(models: list[str], n_boot: int) -> pd.DataFrame:
    """Compute per-slice accuracy and CIs across baseline, M4, and M3 steering."""
    rows: list[dict] = []
    for short in models:
        files = {
            "baseline": RESULTS / f"m4_baseline_test_uniform_{short}.csv",
            "m4_steered": RESULTS / f"m4_steered_test_uniform_{short}.csv",
            "m3_steered": RESULTS / M3_TEST_FILES[short],
        }
        se_files = {
            "baseline": RESULTS / f"m4_side_effects_baseline_test_uniform_{short}.csv",
            "m4_steered": RESULTS / f"m4_side_effects_steered_test_uniform_{short}.csv",
            "m3_steered": RESULTS / M3_SE_FILES[short],
        }
        for cond, p in files.items():
            df = _load_forest_df(p, short, cond)
            masks = [
                ("forest", "all", np.ones(len(df), dtype=bool)),
                ("forest", "clear", df["cue"].to_numpy() == "clear"),
                ("forest", "ambiguous", df["cue"].to_numpy() == "ambiguous"),
                ("forest", "relative", (df["cue"].to_numpy() == "clear") & (df["frame"].to_numpy() == "relative")),
                ("forest", "intrinsic", (df["cue"].to_numpy() == "clear") & (df["frame"].to_numpy() == "intrinsic")),
                ("forest", "no_transform", df["needs_transform"].to_numpy() == "no_transform"),
                ("forest", "transform", df["needs_transform"].to_numpy() == "transform"),
                ("forest", "with_intrinsic_front", df["object_type"].to_numpy() == "with_intrinsic_front"),
                ("forest", "without_intrinsic_front", df["object_type"].to_numpy() == "without_intrinsic_front"),
            ]
            for domain, slc, m in masks:
                sub = df[m]
                acc, lo, hi = cluster_boot(sub["correct"].to_numpy(float), sub["scenario"].to_numpy(), n_boot)
                echo = float(sub["echo"].mean())
                rows.append(
                    {
                        "model": short,
                        "condition": cond,
                        "domain": domain,
                        "slice": slc,
                        "n": len(sub),
                        "accuracy": round(acc, 4),
                        "ci_low": round(lo, 4),
                        "ci_high": round(hi, 4),
                        "echo_rate": round(echo, 4),
                    }
                )

            se = _load_se_df(se_files[cond], short, cond)
            se_masks = [
                ("side_effects", "all", np.ones(len(se), dtype=bool)),
                ("side_effects", "spatial_nofront", se["source"].to_numpy() == "spatial_nofront"),
                ("side_effects", "general_qa", se["source"].to_numpy() == "general_qa"),
            ]
            for domain, slc, m in se_masks:
                sub = se[m]
                acc, lo, hi = item_boot(sub["correct"].to_numpy(float), n_boot)
                rows.append(
                    {
                        "model": short,
                        "condition": cond,
                        "domain": domain,
                        "slice": slc,
                        "n": len(sub),
                        "accuracy": round(acc, 4),
                        "ci_low": round(lo, 4),
                        "ci_high": round(hi, 4),
                        "echo_rate": float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def build_paired_table(models: list[str], n_boot: int) -> pd.DataFrame:
    """Compute paired differences, CIs, and Holm-adjusted McNemar p-values."""
    rows: list[dict] = []
    for short in models:
        base = _load_forest_df(RESULTS / f"m4_baseline_test_uniform_{short}.csv", short, "baseline").set_index("item_id")
        m4 = _load_forest_df(RESULTS / f"m4_steered_test_uniform_{short}.csv", short, "m4_steered").set_index("item_id")
        m3 = _load_forest_df(RESULTS / M3_TEST_FILES[short], short, "m3_steered").set_index("item_id")
        m1_vf = pd.read_csv(RESULTS / f"m1_forest_viewpoint_first_test_{short}.csv", dtype=str, keep_default_na=False).set_index("item_id")
        m1_vf["correct"] = m1_vf["correct"].astype(int)
        m1_cot = pd.read_csv(RESULTS / f"m1_forest_chain_of_thought_test_{short}.csv", dtype=str, keep_default_na=False).set_index("item_id")
        m1_cot["correct"] = m1_cot["correct"].astype(int)

        idx = base.index
        base, m4, m3 = base.loc[idx], m4.loc[idx], m3.loc[idx]
        m1_vf, m1_cot = m1_vf.loc[idx], m1_cot.loc[idx]

        comparisons = [
            ("m4_steered - baseline", m4, base),
            ("m3_steered - baseline", m3, base),
            ("m4_steered - m3_steered", m4, m3),
            ("m4_steered - m1_viewpoint_first", m4, m1_vf),
            ("m4_steered - m1_chain_of_thought", m4, m1_cot),
        ]
        slices = [
            ("all", np.ones(len(base), dtype=bool)),
            ("clear", base["cue"].to_numpy() == "clear"),
            ("no_transform", base["needs_transform"].to_numpy() == "no_transform"),
            ("transform", base["needs_transform"].to_numpy() == "transform"),
        ]
        for slc, mask in slices:
            scen = base["scenario"].to_numpy()[mask]
            for label, df_b, df_a in comparisons:
                ca = df_a["correct"].to_numpy(int)[mask]
                cb = df_b["correct"].to_numpy(int)[mask]
                diff, lo, hi = cluster_boot_diff(cb.astype(float), ca.astype(float), scen, n_boot)
                only_b = int(((cb == 1) & (ca == 0)).sum())
                only_a = int(((cb == 0) & (ca == 1)).sum())
                p = mcnemar_exact(only_b, only_a)
                rows.append(
                    {
                        "model": short,
                        "slice": slc,
                        "comparison": label,
                        "n": int(mask.sum()),
                        "acc_a": round(float(ca.mean()), 4),
                        "acc_b": round(float(cb.mean()), 4),
                        "diff": round(diff, 4),
                        "ci_low": round(lo, 4),
                        "ci_high": round(hi, 4),
                        "only_b_correct": only_b,
                        "only_a_correct": only_a,
                        "mcnemar_p": p,
                    }
                )
    out = pd.DataFrame(rows)
    out["mcnemar_p_holm"] = holm(out["mcnemar_p"].tolist())
    return out


def build_confusion_table(models: list[str]) -> pd.DataFrame:
    """Compute intended vs implied frame breakdown on clear test items."""
    rows: list[dict] = []
    for short in models:
        files = {
            "baseline": RESULTS / f"m4_baseline_test_uniform_{short}.csv",
            "m4_steered": RESULTS / f"m4_steered_test_uniform_{short}.csv",
            "m3_steered": RESULTS / M3_TEST_FILES[short],
        }
        for cond, p in files.items():
            df = _load_forest_df(p, short, cond)
            clr = df[df["cue"] == "clear"]
            for intended in ("relative", "intrinsic"):
                sub = clr[clr["frame"] == intended]
                n = len(sub)
                counts = sub["implied_frame"].value_counts().to_dict()
                for implied in ("relative", "intrinsic", "indistinguishable", "neither"):
                    c = int(counts.get(implied, 0))
                    rows.append(
                        {
                            "model": short,
                            "condition": cond,
                            "intended": intended,
                            "implied": implied,
                            "count": c,
                            "n": n,
                            "share": round(c / n, 4),
                        }
                    )
    return pd.DataFrame(rows)


def _fmt_ci(acc: float, lo: float, hi: float) -> str:
    return f"{acc:.4f} [{lo:.4f}, {hi:.4f}]"


def write_markdown(acc_df: pd.DataFrame, paired_df: pd.DataFrame, conf_df: pd.DataFrame, path: Path) -> None:
    """Write formatted analysis tables to markdown."""
    lines = [
        "# M4 analysis (forest_test and side_effects_test)",
        "",
        "Scenario-level 95% bootstrap CIs (2000 samples) for FoREST; item-level 95% bootstrap CIs for side effects.",
        "",
        "## Test accuracy by model, condition, and slice",
        "",
        "| model | condition | domain | slice | n | accuracy [95% CI] | echo_rate |",
        "|---|---|---|---|---:|---|---:|",
    ]
    for _, r in acc_df.iterrows():
        echo = f"{r['echo_rate']:.4f}" if pd.notna(r["echo_rate"]) else "-"
        lines.append(
            f"| {r['model']} | {r['condition']} | {r['domain']} | {r['slice']} | {r['n']} | "
            f"{_fmt_ci(r['accuracy'], r['ci_low'], r['ci_high'])} | {echo} |"
        )

    lines += [
        "",
        "## Paired comparisons on forest_test (all and conversion slices)",
        "",
        "| model | slice | comparison | acc_a | acc_b | diff [95% CI] | only_b | only_a | mcnemar_p_holm |",
        "|---|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for _, r in paired_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['slice']} | {r['comparison']} | {r['acc_a']:.4f} | {r['acc_b']:.4f} | "
            f"{_fmt_ci(r['diff'], r['ci_low'], r['ci_high'])} | {r['only_b_correct']} | {r['only_a_correct']} | "
            f"{r['mcnemar_p_holm']:.3e} |"
        )

    lines += [
        "",
        "## Clear items: intended vs implied frame",
        "",
        "| model | condition | intended | implied | count | n | share |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for _, r in conf_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['condition']} | {r['intended']} | {r['implied']} | "
            f"{r['count']} | {r['n']} | {r['share']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run statistical analyses and save CSV and markdown summaries."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    cfg = load_config(REPO_ROOT / "configs" / "m4_steering.yaml")
    models = [m.split("/")[-1] for m in cfg["models"]]

    acc_df = build_accuracy_table(models, args.n_boot)
    paired_df = build_paired_table(models, args.n_boot)
    conf_df = build_confusion_table(models)

    acc_df.to_csv(RESULTS / "m4_analysis_accuracy.csv", index=False)
    paired_df.to_csv(RESULTS / "m4_analysis_paired.csv", index=False)
    conf_df.to_csv(RESULTS / "m4_analysis_confusion.csv", index=False)
    write_markdown(acc_df, paired_df, conf_df, RESULTS / "m4_analysis.md")
    print("wrote m4_analysis_accuracy.csv, m4_analysis_paired.csv, m4_analysis_confusion.csv, m4_analysis.md")


if __name__ == "__main__":
    main()
