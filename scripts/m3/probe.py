"""M3: layer-wise linear probes with control tasks (RQ3). CPU only.

    python scripts/m3/probe.py --model Qwen/Qwen2.5-7B-Instruct --dataset synthetic
    python scripts/m3/probe.py --model Qwen/Qwen2.5-7B-Instruct --dataset forest
    python scripts/m3/probe.py --model Qwen/Qwen2.5-7B-Instruct --dataset synthetic --layers 0,14,28   # quick check

Reads $M3_DATA/hidden/<model>/<source>/ written by extract.py (synthetic; forest_train + forest_test,
plus synthetic for the synthetic -> FoREST transfer). Writes:
  results/m3_summary_probe_<dataset>_<model>.csv  one row per (target, scheme, position, layer): mean
      real accuracy over folds, control accuracies, selectivity, symbolic baseline (+ .meta.json)
  results/m3_probe_items_<dataset>_<model>.csv    held-out probe predictions per item at the best layer
      of each (target, scheme, position), shared results format
  $M3_DATA/probes/<model>/<dataset>_folds.csv     every fold and control seed; `held_out` names the
      value a heldout_* fold tested on (summary rows average over those folds)
  $M3_DATA/probes/<model>/<dataset>_directions_<target>_<position>.npz
      W [layers, hidden], b [layers]: probe fitted on all training items, in raw hidden-state space;
      diff_means [layers, hidden]: mean(intrinsic) - mean(relative). For the comparison with M4.
See src/leftofwhom/m3_probing/probe.py for targets, controls and the probe.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.common.results import read_results, results_path, write_results
from leftofwhom.m3_probing import probe as PR
from leftofwhom.m3_probing.extract import POSITIONS

CONFIG = REPO_ROOT / "configs" / "m3_probing.yaml"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def layer_matrix(path: Path, layer: int) -> np.ndarray:
    return np.asarray(np.load(path, mmap_mode="r")[:, layer, :], dtype=np.float32)


def load_source(hidden_root: Path, src: str):
    d = hidden_root / src
    if not (d / "meta.json").exists():
        return None
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return read_results(d / "rows.csv"), {p: d / f"{p}.npy" for p in POSITIONS}, meta


def choose_C(ti: int, task: PR.Task, position: str, paths, ref_layer: int, seed: int, grid) -> tuple:
    X = layer_matrix(paths[task.src_train][position], ref_layer)[task.train]
    return ti, position, PR.select_C(X, task.y_train, task.groups_train, seed, grid)


def run_unit(position: str, layer: int, tasks: list[PR.Task], Cs: dict, paths, control_seeds: int):
    """Every task at one (position, layer). Loads each needed source's layer slice once."""
    srcs = {t.src_train for t in tasks} | {t.src_test for t in tasks if t.src_test}
    X = {s: layer_matrix(paths[s][position], layer) for s in srcs}
    results, probs, directions = [], {}, {}
    for ti, t in enumerate(tasks):
        C = Cs[(ti, position)]
        Xtr = X[t.src_train][t.train]
        if t.scheme == "full":
            model = PR.fit(Xtr, t.y_train, C)
            w, b = PR.raw_direction(model)
            dm = Xtr[t.y_train == 1].mean(0) - Xtr[t.y_train == 0].mean(0)
            directions[t.target] = (w.astype(np.float32), b, dm.astype(np.float32), C, len(t.y_train))
            continue
        scores, p = PR.evaluate(t, Xtr, X[t.src_test][t.test], C, control_seeds)
        probs[ti] = p.astype(np.float32)
        for control, seed, acc in scores:
            results.append(dict(target=t.target, scheme=t.scheme, fold=t.fold, held_out=t.held_out,
                                src_train=t.src_train,
                                src_test=t.src_test, position=position, layer=layer, control=control,
                                seed=seed, C=C, n_train=len(t.y_train), n_test=len(t.y_test),
                                test_share_intrinsic=round(float(np.mean(t.y_test)), 4),
                                balanced_accuracy=acc))
    return position, layer, results, probs, directions


def summarize(folds: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    keys = ["target", "scheme", "src_train", "src_test", "position", "layer"]
    real = folds[folds.control == "none"].groupby(keys).agg(
        acc=("balanced_accuracy", "mean"), acc_sd=("balanced_accuracy", "std"), n_folds=("fold", "nunique"),
        n_train=("n_train", "mean"), n_test=("n_test", "mean"), C=("C", "median"))
    ctrl = (folds[folds.control != "none"].groupby(keys + ["control"]).balanced_accuracy.mean()
            .unstack("control").add_prefix("acc_"))
    s = real.join(ctrl).reset_index()
    for c in PR.CONTROLS:
        s[f"selectivity_{c}"] = s["acc"] - s[f"acc_{c}"]
    s = s.merge(baselines, on=["target", "scheme", "src_train", "src_test"], how="left")
    return s.sort_values(keys).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", choices=("synthetic", "forest"), required=True)
    ap.add_argument("--layers", default=None, help="comma-separated layer indices (default: all)")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = ap.parse_args()

    cfg = load_config(CONFIG)
    pcfg, seed = cfg["probing"], cfg["seed"]
    if not os.environ.get("M3_DATA"):
        raise SystemExit("M3_DATA is not set (source scripts/m3/slurm/env.sh)")
    short = args.model.split("/")[-1]
    hidden_root = Path(os.environ["M3_DATA"]) / "hidden" / short

    wanted = ["synthetic"] if args.dataset == "synthetic" else ["forest_train", "forest_test", "synthetic"]
    loaded = {s: load_source(hidden_root, s) for s in wanted}
    missing = [s for s in wanted[:2] if loaded[s] is None] if args.dataset == "forest" else \
        [s for s in wanted if loaded[s] is None]
    if missing:
        raise SystemExit(f"no complete extraction for {missing} under {hidden_root}; run extract.py first")
    loaded = {s: v for s, v in loaded.items() if v is not None}
    rows = {s: v[0] for s, v in loaded.items()}
    paths = {s: v[1] for s, v in loaded.items()}
    n_layers = {v[2]["n_layers_plus_embeddings"] for v in loaded.values()}
    if len(n_layers) != 1:
        raise SystemExit(f"sources disagree on layer count: {n_layers}")
    n_layers = n_layers.pop()
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(n_layers))
    ref_layer = n_layers // 2

    tasks = PR.build_tasks(rows, args.dataset, seed, k=pcfg["folds"])
    eval_tasks = [t for t in tasks if t.scheme != "full"]
    print(f"{args.model} / {args.dataset}: sources {sorted(rows)}; {len(eval_tasks)} evaluation tasks + "
          f"{len(tasks) - len(eval_tasks)} full fits; {len(layers)} layers x {len(POSITIONS)} positions; "
          f"{args.jobs} jobs; reference layer for C: {ref_layer}", flush=True)
    for t in eval_tasks:
        if t.fold == 0:
            print(f"  {t.target:14s} {t.scheme:16s} {t.src_train} -> {t.src_test}: "
                  f"n_train {len(t.y_train)}, n_test {len(t.y_test)}, share intrinsic {np.mean(t.y_train):.2f}")

    t0 = time.time()
    grid = tuple(pcfg["C_grid"])
    Cs = dict(((ti, pos), C) for ti, pos, C in Parallel(n_jobs=args.jobs)(
        delayed(choose_C)(ti, t, pos, paths, ref_layer, seed, grid)
        for ti, t in enumerate(tasks) for pos in POSITIONS))
    print(f"C selected in {time.time() - t0:.0f} s: {sorted(set(Cs.values()))}", flush=True)

    units = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_unit)(pos, layer, tasks, Cs, paths, pcfg["control_seeds"])
        for pos in POSITIONS for layer in layers)
    print(f"probes done in {time.time() - t0:.0f} s", flush=True)

    fold_rows, probs, directions = [], {}, defaultdict(dict)
    for pos, layer, res, pr, dirs in units:
        fold_rows += res
        for ti, p in pr.items():
            probs[(ti, pos, layer)] = p
        for target, d in dirs.items():
            directions[(target, pos)][layer] = d
    folds = pd.DataFrame(fold_rows)
    folds.insert(0, "model", args.model)

    base_rows = defaultdict(list)
    for t in eval_tasks:
        base_rows[(t.target, t.scheme, t.src_train, t.src_test)].append(
            PR.symbolic_baseline(t, rows[t.src_train], rows[t.src_test]))
    baselines = pd.DataFrame([dict(target=k[0], scheme=k[1], src_train=k[2], src_test=k[3],
                                   acc_symbolic_baseline=float(np.mean(v))) for k, v in base_rows.items()])
    summary = summarize(folds, baselines)
    summary.insert(0, "model", args.model)

    out_dir = Path(os.environ["M3_DATA"]) / "probes" / short
    out_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out_dir / f"{args.dataset}_folds.csv", index=False, float_format="%.4f")
    summary_path = results_path("m3", f"summary_probe_{args.dataset}", short)
    summary.to_csv(summary_path, index=False, float_format="%.4f")

    # Held-out predictions per item at each (target, scheme, position)'s best layer.
    item_rows = []
    best = summary.loc[summary.groupby(["target", "scheme", "position"]).acc.idxmax()]
    for _, b in best.iterrows():
        for ti, t in enumerate(tasks):
            if (t.target, t.scheme) != (b.target, b.scheme) or (ti, b.position, b.layer) not in probs:
                continue
            p = probs[(ti, b.position, b.layer)]
            for i, y, pi in zip(t.test, t.y_test, p):
                r = rows[t.src_test][i]
                item_rows.append(dict(
                    model=args.model, item_id=r["item_id"], frame=r["frame"], object_type=r["object_type"],
                    prediction=PR.FRAMES[int(pi >= 0.5)], gold=PR.FRAMES[int(y)],
                    target=t.target, scheme=t.scheme, fold=t.fold, held_out=t.held_out,
                    position=b.position, layer=int(b.layer),
                    p_intrinsic=round(float(pi), 4), source=t.src_test,
                    model_answer=r["prediction"], implied_frame=r["implied_frame"]))
    items_path = write_results(item_rows, results_path("m3", f"probe_items_{args.dataset}", short))

    for (target, pos), by_layer in directions.items():
        ls = sorted(by_layer)
        np.savez(out_dir / f"{args.dataset}_directions_{target}_{pos}.npz",
                 layers=np.array(ls), W=np.stack([by_layer[l][0] for l in ls]),
                 b=np.array([by_layer[l][1] for l in ls]), diff_means=np.stack([by_layer[l][2] for l in ls]),
                 C=np.array([by_layer[l][3] for l in ls]), n=np.array([by_layer[l][4] for l in ls]),
                 label_1="intrinsic", label_0="relative")

    import sklearn
    meta = dict(model=args.model, dataset=args.dataset, sources={s: v[2] for s, v in loaded.items()},
                layers=layers, reference_layer_for_C=ref_layer, C_grid=list(grid), folds=pcfg["folds"],
                control_seeds=pcfg["control_seeds"], seed=seed, sklearn=sklearn.__version__,
                repo_commit=git_commit(), seconds=round(time.time() - t0, 1), probes_dir=str(out_dir))
    summary_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nwrote {summary_path}\n      {items_path}\n      {out_dir}/")
    cols = ["target", "scheme", "position", "layer", "acc", "acc_hewitt_liang", "acc_shuffled",
            "selectivity_hewitt_liang", "acc_symbolic_baseline", "n_test"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nbest layer per target / scheme / position (acc = balanced accuracy, chance 0.5):")
        print(best[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
