"""Sweep steering layers and strengths on forest_dev."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.results import results_path, write_results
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


def _split_tokens(spec: str) -> list[str]:
    return [x.strip() for x in spec.replace(":", ",").split(",") if x.strip()]


def _parse_layers(spec: str | list[int], n_layers: int) -> list[int]:
    if isinstance(spec, list):
        return [int(x) for x in spec]
    if spec == "all":
        return list(range(n_layers))
    return [int(x) for x in _split_tokens(spec)]


def _parse_alphas(spec: str | list[float]) -> list[float]:
    if isinstance(spec, list):
        return [float(x) for x in spec]
    return [float(x) for x in _split_tokens(spec)]


def _write_summary_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    """Run baseline and layer x alpha sweep on forest_dev plus dev side effects."""
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--model", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--directions", default=None)
    ap.add_argument("--side-effects", default=None)
    ap.add_argument("--skip-side-effects", action="store_true")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--full-dev", action="store_true")
    ap.add_argument("--layers", default=None)
    ap.add_argument("--alphas", default=None)
    ap.add_argument("--steering-mode", default=None, choices=["uniform", "targeted"])
    ap.add_argument("--position-mode", default=None, choices=["answer", "all"])
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)

    model_id = args.model or cfg["model"]
    default_rev, default_layers = model_defaults(cfg, model_id)
    revision = args.revision if args.revision is not None else default_rev
    short = model_id.split("/")[-1]
    sw_cfg = cfg["sweep"]
    dir_cfg = cfg["directions"]

    subset = None if args.full_dev else (args.subset if args.subset is not None else sw_cfg.get("subset_size"))
    steering_mode = args.steering_mode or sw_cfg["steering_mode"]
    position_mode = args.position_mode or sw_cfg["position_mode"]
    normalize = args.normalize or bool(dir_cfg.get("normalize", False))
    bs = args.batch_size or int(cfg["batch_size"]["score"])

    dir_path = Path(args.directions) if args.directions else data_root() / "directions" / short / "forest_train.npz"
    directions = load_directions(dir_path)
    n_layers = int(directions["diff_means"].shape[0])

    layers = _parse_layers(args.layers if args.layers is not None else default_layers, n_layers)
    alphas = _parse_alphas(args.alphas if args.alphas is not None else sw_cfg["alphas"])

    download()
    items = load_forest("dev", subset_size=subset, seed=seed)

    se_items = []
    if not args.skip_side_effects:
        se_path = (
            Path(args.side_effects)
            if args.side_effects
            else REPO_ROOT / "data" / "processed" / "m4" / "side_effects_dev.jsonl"
        )
        if not se_path.exists():
            raise SystemExit(f"missing side-effect set {se_path}; run scripts/m4/build_side_effects.py first")
        se_items = load_side_effects(se_path)

    llm = TextLLM(model_id, revision=revision, dtype=cfg.get("dtype", "float16"))
    llm.load()

    t0 = time.time()
    base_rows, base_summary = evaluate_forest(
        llm,
        items,
        layer_idx=None,
        direction=None,
        alpha=0.0,
        split="dev",
        seed=seed,
        batch_size=bs,
        position_mode=position_mode,
        steering_mode=steering_mode,
    )
    se_base_rows: list[dict] = []
    se_base_summary: dict[str, float | int] = {
        "n_side_effect": 0,
        "acc_side_effect": float("nan"),
        "acc_spatial_nofront": float("nan"),
        "acc_general_qa": float("nan"),
    }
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

    suffix = f"_{steering_mode}" + (f"_n{subset}" if subset else "") + (f"_{args.tag}" if args.tag else "")
    base_path = write_results(base_rows, results_path("m4", f"baseline_dev{suffix}", short))
    if se_base_rows:
        write_results(se_base_rows, results_path("m4", f"side_effects_baseline_dev{suffix}", short))

    sweep_rows: list[dict] = [
        {
            "model": model_id,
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
    ]

    best_score = float("-inf")
    best_cfg: tuple[int, float] | None = None
    best_rows: list[dict] | None = None
    best_se_rows: list[dict] | None = None

    for layer in layers:
        vec = direction_vector(directions, layer, normalize=normalize)
        for alpha in alphas:
            if alpha == 0.0:
                continue
            rows, summary = evaluate_forest(
                llm,
                items,
                layer_idx=layer,
                direction=vec,
                alpha=alpha,
                split="dev",
                seed=seed,
                batch_size=bs,
                position_mode=position_mode,
                steering_mode=steering_mode,
            )
            se_rows: list[dict] = []
            se_summary = dict(se_base_summary)
            if se_items:
                se_rows, se_summary = evaluate_side_effects(
                    llm,
                    se_items,
                    layer_idx=layer,
                    direction=vec,
                    alpha=alpha,
                    seed=seed,
                    batch_size=bs,
                    position_mode=position_mode,
                )

            delta_acc = round(float(summary["accuracy"]) - float(base_summary["accuracy"]), 4)
            delta_se = (
                round(float(se_summary["acc_side_effect"]) - float(se_base_summary["acc_side_effect"]), 4)
                if se_items
                else float("nan")
            )
            sweep_rows.append(
                {
                    "model": model_id,
                    "layer": layer,
                    "alpha": alpha,
                    "steering_mode": steering_mode,
                    "position_mode": position_mode,
                    "normalize": normalize,
                    **summary,
                    **se_summary,
                    "delta_accuracy": delta_acc,
                    "delta_side_effect": delta_se,
                }
            )
            print(
                f"layer={layer:2d} alpha={alpha:+5.2f} acc={summary['accuracy']:.4f} "
                f"(rel={summary['acc_relative']:.4f} intr={summary['acc_intrinsic']:.4f} "
                f"trans={summary['acc_transform']:.4f}) se={se_summary['acc_side_effect']:.4f}",
                flush=True,
            )
            if float(summary["accuracy"]) > best_score:
                best_score = float(summary["accuracy"])
                best_cfg = (layer, alpha)
                best_rows = rows
                best_se_rows = se_rows

    sweep_path = _write_summary_csv(sweep_rows, results_path("m4", f"dev_sweep{suffix}", short))
    if best_rows is not None:
        write_results(best_rows, results_path("m4", f"best_dev{suffix}", short))
    if best_se_rows:
        write_results(best_se_rows, results_path("m4", f"side_effects_best_dev{suffix}", short))

    meta = {
        **llm.metadata(),
        "split": "dev",
        "subset": subset,
        "seed": seed,
        "directions": str(dir_path),
        "layers": layers,
        "alphas": alphas,
        "steering_mode": steering_mode,
        "position_mode": position_mode,
        "normalize": normalize,
        "baseline_accuracy": base_summary["accuracy"],
        "baseline_side_effect": se_base_summary["acc_side_effect"],
        "best_layer": best_cfg[0] if best_cfg else None,
        "best_alpha": best_cfg[1] if best_cfg else None,
        "best_accuracy": best_score if best_cfg else None,
        "forest_commit": FOREST_COMMIT,
        "repo_commit": git_commit(),
        "seconds": round(time.time() - t0, 1),
    }
    sweep_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"baseline {base_path} acc={base_summary['accuracy']:.4f}")
    print(f"sweep {sweep_path} best={best_cfg} acc={best_score:.4f} ({meta['seconds']} s)")


if __name__ == "__main__":
    main()
