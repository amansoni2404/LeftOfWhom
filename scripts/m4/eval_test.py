"""Evaluate a frozen steering configuration on forest_test and test side effects."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.results import read_results, results_path, write_results
from leftofwhom.common.seed import set_seed
from leftofwhom.m1_prompting.forest import FOREST_COMMIT, download, load_forest
from leftofwhom.m1_prompting.models import TextLLM
from leftofwhom.m4_steering.directions import direction_vector, load_directions
from leftofwhom.m4_steering.env import data_root, load_env
from leftofwhom.m4_steering.m3_cross import model_defaults
from leftofwhom.m4_steering.side_effects import load_side_effects
from leftofwhom.m4_steering.steer import evaluate_forest, evaluate_side_effects

CONFIG = REPO_ROOT / "configs" / "m4_steering.yaml"


def git_commit() -> str:
    """Return current git HEAD hash or unknown."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _write_summary_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _m1_agreement(rows: list[dict], short: str) -> dict | None:
    m1_path = results_path("m1", "forest_standard_test", short)
    if not m1_path.exists():
        return None
    m1 = {r["item_id"]: r for r in read_results(m1_path)}
    common = [r for r in rows if r["item_id"] in m1]
    if not common:
        return None
    agree = sum(r["prediction"] == m1[r["item_id"]]["prediction"] for r in common) / len(common)
    m4_acc = sum(int(r["correct"]) for r in common) / len(common)
    m1_acc = sum(int(m1[r["item_id"]]["correct"]) for r in common) / len(common)
    return {
        "m1_file": m1_path.name,
        "n_common": len(common),
        "agreement": round(agree, 4),
        "m4_baseline_accuracy": round(m4_acc, 4),
        "m1_accuracy": round(m1_acc, 4),
    }


def main() -> None:
    """Run unsteered baseline and steered evaluation on forest_test and side_effects_test."""
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--model", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--directions", default=None)
    ap.add_argument("--side-effects", default=None)
    ap.add_argument("--skip-side-effects", action="store_true")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--steering-mode", default=None, choices=["uniform", "targeted"])
    ap.add_argument("--position-mode", default=None, choices=["answer", "all"])
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)

    model_id = args.model or cfg["model"]
    default_rev, _ = model_defaults(cfg, model_id)
    revision = args.revision if args.revision is not None else default_rev
    short = model_id.split("/")[-1]
    sw_cfg = cfg["sweep"]
    dir_cfg = cfg["directions"]

    steering_mode = args.steering_mode or sw_cfg["steering_mode"]
    position_mode = args.position_mode or sw_cfg["position_mode"]
    normalize = args.normalize or bool(dir_cfg.get("normalize", False))
    bs = args.batch_size or int(cfg["batch_size"]["score"])

    dir_path = Path(args.directions) if args.directions else data_root() / "directions" / short / "forest_train.npz"
    directions = load_directions(dir_path)
    vec = direction_vector(directions, args.layer, normalize=normalize)

    download()
    items = load_forest("test", seed=seed)

    se_items = []
    if not args.skip_side_effects:
        se_path = (
            Path(args.side_effects)
            if args.side_effects
            else REPO_ROOT / "data" / "processed" / "m4" / "side_effects_test.jsonl"
        )
        if not se_path.exists():
            raise SystemExit(f"missing side-effect set {se_path}; run scripts/m4/build_side_effects.py first")
        se_items = load_side_effects(se_path)

    llm = TextLLM(model_id, revision=revision, dtype=cfg.get("dtype", "float16"))
    llm.load()

    suffix = f"_{steering_mode}" + (f"_{args.tag}" if args.tag else "")
    t0 = time.time()
    summary_rows: list[dict] = []
    base_summary: dict[str, float | int] | None = None
    se_base_summary: dict[str, float | int] = {
        "n_side_effect": 0,
        "acc_side_effect": float("nan"),
        "acc_spatial_nofront": float("nan"),
        "acc_general_qa": float("nan"),
    }
    m1_cmp: dict | None = None

    if not args.skip_baseline:
        base_rows, base_summary = evaluate_forest(
            llm,
            items,
            layer_idx=None,
            direction=None,
            alpha=0.0,
            split="test",
            seed=seed,
            batch_size=bs,
            position_mode=position_mode,
            steering_mode=steering_mode,
        )
        write_results(base_rows, results_path("m4", f"baseline_test{suffix}", short))
        m1_cmp = _m1_agreement(base_rows, short)
        if se_items:
            se_base_rows, se_base_summary = evaluate_side_effects(
                llm,
                se_items,
                layer_idx=None,
                direction=None,
                alpha=0.0,
                seed=seed,
                batch_size=bs,
                position_mode=position_mode,
            )
            write_results(se_base_rows, results_path("m4", f"side_effects_baseline_test{suffix}", short))
        summary_rows.append(
            {
                "model": model_id,
                "condition": "baseline",
                "layer": -1,
                "alpha": 0.0,
                "steering_mode": steering_mode,
                "position_mode": position_mode,
                "normalize": normalize,
                **base_summary,
                **se_base_summary,
                "delta_accuracy": 0.0,
                "delta_side_effect": 0.0 if se_items else float("nan"),
            }
        )

    steered_rows, steered_summary = evaluate_forest(
        llm,
        items,
        layer_idx=args.layer,
        direction=vec,
        alpha=args.alpha,
        split="test",
        seed=seed,
        batch_size=bs,
        position_mode=position_mode,
        steering_mode=steering_mode,
    )
    steered_path = write_results(steered_rows, results_path("m4", f"steered_test{suffix}", short))

    se_steered_summary: dict[str, float | int] = {
        "n_side_effect": 0,
        "acc_side_effect": float("nan"),
        "acc_spatial_nofront": float("nan"),
        "acc_general_qa": float("nan"),
    }
    if se_items:
        se_steered_rows, se_steered_summary = evaluate_side_effects(
            llm,
            se_items,
            layer_idx=args.layer,
            direction=vec,
            alpha=args.alpha,
            seed=seed,
            batch_size=bs,
            position_mode=position_mode,
        )
        write_results(se_steered_rows, results_path("m4", f"side_effects_steered_test{suffix}", short))

    delta_acc = (
        round(float(steered_summary["accuracy"]) - float(base_summary["accuracy"]), 4)
        if base_summary is not None
        else float("nan")
    )
    delta_se = (
        round(float(se_steered_summary["acc_side_effect"]) - float(se_base_summary["acc_side_effect"]), 4)
        if (se_items and base_summary is not None)
        else float("nan")
    )
    summary_rows.append(
        {
            "model": model_id,
            "condition": "steered",
            "layer": args.layer,
            "alpha": args.alpha,
            "steering_mode": steering_mode,
            "position_mode": position_mode,
            "normalize": normalize,
            **steered_summary,
            **se_steered_summary,
            "delta_accuracy": delta_acc,
            "delta_side_effect": delta_se,
        }
    )

    summary_path = _write_summary_csv(summary_rows, results_path("m4", f"test_summary{suffix}", short))
    meta = {
        **llm.metadata(),
        "split": "test",
        "seed": seed,
        "directions": str(dir_path),
        "layer": args.layer,
        "alpha": args.alpha,
        "steering_mode": steering_mode,
        "position_mode": position_mode,
        "normalize": normalize,
        "summary": summary_rows,
        "m1_baseline_comparison": m1_cmp,
        "forest_commit": FOREST_COMMIT,
        "repo_commit": git_commit(),
        "seconds": round(time.time() - t0, 1),
    }
    summary_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {steered_path}")
    print(f"wrote {summary_path} ({meta['seconds']} s)")
    if m1_cmp is not None:
        print(f"M1 baseline agreement: {m1_cmp}")


if __name__ == "__main__":
    main()
