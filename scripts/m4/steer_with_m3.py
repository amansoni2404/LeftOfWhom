"""Sweep and test activation steering using M3 probe weight vectors."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.results import results_path, write_results
from leftofwhom.common.seed import set_seed
from leftofwhom.m1_prompting.forest import FOREST_COMMIT, download, load_forest
from leftofwhom.m1_prompting.models import TextLLM
from leftofwhom.m4_steering.directions import load_directions
from leftofwhom.m4_steering.env import data_root, load_env
from leftofwhom.m4_steering.m3_cross import load_m3_direction, matched_direction, model_defaults
from leftofwhom.m4_steering.side_effects import load_side_effects
from leftofwhom.m4_steering.steer import evaluate_forest, evaluate_side_effects

CONFIG = REPO_ROOT / "configs" / "m4_steering.yaml"


def git_commit() -> str:
    """Return current git HEAD hash or unknown."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _parse_int_list(spec: str) -> list[int]:
    return [int(x.strip()) for x in spec.replace(":", ",").split(",") if x.strip()]


def _parse_float_list(spec: str) -> list[float]:
    return [float(x.strip()) for x in spec.replace(":", ",").split(",") if x.strip()]


def main() -> None:
    """Tune M3 probe steering on forest_dev and evaluate the winner on forest_test."""
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--model", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--layers", default=None)
    ap.add_argument("--alphas", default=None)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--m4-directions", default=None)
    ap.add_argument("--m3-dir", default=None)
    ap.add_argument("--git-ref", default="origin/m3")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)

    model_id = args.model or cfg["model"]
    default_rev, _ = model_defaults(cfg, model_id)
    revision = args.revision if args.revision is not None else default_rev
    short = model_id.split("/")[-1]
    bs = args.batch_size or int(cfg["batch_size"]["score"])
    subset = args.subset if args.subset is not None else int(cfg["sweep"]["subset_size"])
    position_mode = cfg["sweep"]["position_mode"]

    model_entry = cfg.get("models", {}).get(model_id, {})
    layers = _parse_int_list(args.layers) if args.layers else [int(x) for x in model_entry["m3_layers"]]
    alphas = _parse_float_list(args.alphas) if args.alphas else [float(x) for x in cfg["m3_cross"]["alphas"]]
    modes = list(cfg["m3_cross"]["modes"])
    sources = [tuple(x) for x in cfg["m3_cross"]["sources"]]

    m4_path = Path(args.m4_directions) if args.m4_directions else data_root() / "directions" / short / "forest_train.npz"
    m4 = load_directions(m4_path) if m4_path.exists() else None
    m3_cache = {
        (ds, tgt): load_m3_direction(short, ds, tgt, m3_dir=args.m3_dir, git_ref=args.git_ref)
        for ds, tgt in sources
    }

    download()
    dev_items = load_forest("dev", subset_size=subset, seed=seed)
    se_dev_path = REPO_ROOT / "data" / "processed" / "m4" / "side_effects_dev.jsonl"
    se_dev = load_side_effects(se_dev_path) if se_dev_path.exists() else []

    llm = TextLLM(model_id, revision=revision, dtype=cfg.get("dtype", "float16"))
    llm.load()

    t0 = time.time()
    base_dev_rows, base_dev_sum = evaluate_forest(
        llm, dev_items, None, None, 0.0, split="dev", seed=seed, batch_size=bs, position_mode=position_mode
    )
    se_base_dev_sum = {
        "n_side_effect": 0,
        "acc_side_effect": float("nan"),
        "acc_spatial_nofront": float("nan"),
        "acc_general_qa": float("nan"),
    }
    if se_dev:
        _, se_base_dev_sum = evaluate_side_effects(
            llm, se_dev, None, None, 0.0, seed=seed, batch_size=bs, position_mode=position_mode
        )

    dev_rows: list[dict] = [
        {
            "model": model_id,
            "m3_source": "baseline",
            "layer": -1,
            "alpha": 0.0,
            "steering_mode": "none",
            "target_norm": 0.0,
            **base_dev_sum,
            **se_base_dev_sum,
            "delta_accuracy": 0.0,
            "delta_side_effect": 0.0 if se_dev else float("nan"),
        }
    ]

    best_acc = float("-inf")
    best_cfg: tuple[str, str, int, float, str, float] | None = None

    for ds, tgt in sources:
        m3 = m3_cache[(ds, tgt)]
        src_name = f"{ds}_{tgt}"
        for layer in layers:
            ref_norm = (
                float(m4["diff_norms"][layer])
                if m4 is not None
                else float(m3["norm_diff_means"][layer])
            )
            vec = matched_direction(m3["W"][layer], target_norm=ref_norm)
            for mode in modes:
                for alpha in alphas:
                    _, fsum = evaluate_forest(
                        llm,
                        dev_items,
                        layer_idx=layer,
                        direction=vec,
                        alpha=alpha,
                        split="dev",
                        seed=seed,
                        batch_size=bs,
                        position_mode=position_mode,
                        steering_mode=mode,
                    )
                    se_sum = dict(se_base_dev_sum)
                    if se_dev:
                        _, se_sum = evaluate_side_effects(
                            llm,
                            se_dev,
                            layer_idx=layer,
                            direction=vec,
                            alpha=alpha,
                            seed=seed,
                            batch_size=bs,
                            position_mode=position_mode,
                        )
                    d_acc = round(float(fsum["accuracy"]) - float(base_dev_sum["accuracy"]), 4)
                    d_se = (
                        round(float(se_sum["acc_side_effect"]) - float(se_base_dev_sum["acc_side_effect"]), 4)
                        if se_dev
                        else float("nan")
                    )
                    dev_rows.append(
                        {
                            "model": model_id,
                            "m3_source": src_name,
                            "layer": layer,
                            "alpha": alpha,
                            "steering_mode": mode,
                            "target_norm": round(ref_norm, 4),
                            **fsum,
                            **se_sum,
                            "delta_accuracy": d_acc,
                            "delta_side_effect": d_se,
                        }
                    )
                    print(
                        f"{src_name:18s} L{layer:2d} {mode:8s} a={alpha:+4.1f} "
                        f"acc={fsum['accuracy']:.4f} rel={fsum['acc_relative']:.4f} "
                        f"intr={fsum['acc_intrinsic']:.4f} trans={fsum['acc_transform']:.4f} "
                        f"se={se_sum['acc_side_effect']:.4f}",
                        flush=True,
                    )
                    if float(fsum["accuracy"]) > best_acc:
                        best_acc = float(fsum["accuracy"])
                        best_cfg = (ds, tgt, layer, alpha, mode, ref_norm)

    dev_csv = _write_csv(dev_rows, results_path("m4", f"m3_dev_sweep_n{subset}", short))

    test_summary_rows: list[dict] = []
    if not args.skip_test and best_cfg is not None:
        ds, tgt, layer, alpha, mode, ref_norm = best_cfg
        test_items = load_forest("test", seed=seed)
        se_test_path = REPO_ROOT / "data" / "processed" / "m4" / "side_effects_test.jsonl"
        se_test = load_side_effects(se_test_path) if se_test_path.exists() else []

        base_test_rows, base_test_sum = evaluate_forest(
            llm, test_items, None, None, 0.0, split="test", seed=seed, batch_size=bs, position_mode=position_mode
        )
        se_base_test_sum = {
            "n_side_effect": 0,
            "acc_side_effect": float("nan"),
            "acc_spatial_nofront": float("nan"),
            "acc_general_qa": float("nan"),
        }
        if se_test:
            _, se_base_test_sum = evaluate_side_effects(
                llm, se_test, None, None, 0.0, seed=seed, batch_size=bs, position_mode=position_mode
            )

        vec = matched_direction(m3_cache[(ds, tgt)]["W"][layer], target_norm=ref_norm)
        st_rows, st_sum = evaluate_forest(
            llm,
            test_items,
            layer_idx=layer,
            direction=vec,
            alpha=alpha,
            split="test",
            seed=seed,
            batch_size=bs,
            position_mode=position_mode,
            steering_mode=mode,
        )
        write_results(st_rows, results_path("m4", f"m3_steered_test_{ds}_{tgt}", short))

        se_st_sum = dict(se_base_test_sum)
        if se_test:
            se_st_rows, se_st_sum = evaluate_side_effects(
                llm, se_test, layer_idx=layer, direction=vec, alpha=alpha, seed=seed, batch_size=bs, position_mode=position_mode
            )
            write_results(se_st_rows, results_path("m4", f"m3_side_effects_test_{ds}_{tgt}", short))

        test_summary_rows = [
            {
                "model": model_id,
                "condition": "baseline",
                "m3_source": "none",
                "layer": -1,
                "alpha": 0.0,
                "steering_mode": mode,
                **base_test_sum,
                **se_base_test_sum,
                "delta_accuracy": 0.0,
                "delta_side_effect": 0.0 if se_test else float("nan"),
            },
            {
                "model": model_id,
                "condition": "m3_steered",
                "m3_source": f"{ds}_{tgt}",
                "layer": layer,
                "alpha": alpha,
                "steering_mode": mode,
                **st_sum,
                **se_st_sum,
                "delta_accuracy": round(float(st_sum["accuracy"]) - float(base_test_sum["accuracy"]), 4),
                "delta_side_effect": (
                    round(float(se_st_sum["acc_side_effect"]) - float(se_base_test_sum["acc_side_effect"]), 4)
                    if se_test
                    else float("nan")
                ),
            },
        ]
        _write_csv(test_summary_rows, results_path("m4", "m3_test_summary", short))

    meta = {
        **llm.metadata(),
        "seed": seed,
        "subset_dev": subset,
        "layers": layers,
        "alphas": alphas,
        "modes": modes,
        "sources": [f"{d}_{t}" for d, t in sources],
        "best_dev": best_cfg,
        "best_dev_accuracy": best_acc,
        "test_summary": test_summary_rows,
        "forest_commit": FOREST_COMMIT,
        "repo_commit": git_commit(),
        "seconds": round(time.time() - t0, 1),
    }
    dev_csv.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {dev_csv} best={best_cfg} ({meta['seconds']} s)")


if __name__ == "__main__":
    main()
