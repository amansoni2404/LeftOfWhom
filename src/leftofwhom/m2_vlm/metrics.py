"""M2 metrics on results rows (pandas). Definitions were fixed before any test output was seen.

accuracy      prediction in gold; on clear items gold is COMFORT's: the relation holds when cos(angle + shift) > 0.
auc           P(p_yes ranks a true item above a false one): free of any yes- or no-bias.
epsilon       COMFORT's soft error: RMSE between min-max normalised P(yes) over the 36 positions ("curve") and
              (cos + 1) / 2 of a candidate frame. 0 is perfect. (COMFORT divides by 37 points; we use 36.)
implied frame argmin of epsilon over camera / addressee / reference for one curve; "none" if the best epsilon is
              not below FLAT_EPS, i.e. no frame fits better than a constant 0.5. Only computed on curves where the
              three frames predict different answer patterns (left/right with the object facing left, front/back with the
              object facing right); elsewhere addressee and reference coincide by construction.
CIs           percentile bootstrap over scenes (reference object x facing), 2000 resamples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .comfort import CONVENTION_SHIFT, shift

FLAT_EPS = float(np.sqrt(1 / 8))   # RMSE of (cos+1)/2 against a constant 0.5
VIEWS = ("camera", "addressee", "reference")
N_BOOT, BOOT_SEED = 2000, 0


# ------------------------------------------------------------------ bootstrap
def scene_bootstrap(df: pd.DataFrame, value: str, scene: str = "scene") -> tuple[float, float, float]:
    """Mean of `value` and its scene-level percentile CI."""
    g = df.groupby(scene)[value].agg(["sum", "count"]).to_numpy(float)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(g), (N_BOOT, len(g)))
    s = g[idx].sum(1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return g[:, 0].sum() / g[:, 1].sum(), lo, hi


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """Rank AUC with ties counted as 1/2."""
    r = pd.Series(p).rank().to_numpy()
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float("nan") if not n1 or not n0 else (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ------------------------------------------------------------------ curves
def normalise(p: np.ndarray) -> np.ndarray:
    return (p - p.min()) / max(p.max() - p.min(), 1e-6)


def epsilon(angles: np.ndarray, p_yes: np.ndarray, sh: float) -> float:
    target = (np.cos(np.radians(angles + sh)) + 1) / 2
    return float(np.sqrt(np.mean((normalise(p_yes) - target) ** 2)))


def distinguishable(relation: str, facing: str) -> bool:
    return len({shift(v, relation, facing) for v in VIEWS}) == 3


def curve_table(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row per complete curve: epsilon to every frame/convention and the implied frame."""
    out = []
    cols = keys + ["scene", "dataset", "relation", "facing", "viewpoint"]
    for k, c in df.groupby(cols, sort=True, dropna=False):
        if len(c) != 36:
            continue   # subsets contain incomplete curves
        r = dict(zip(cols, k))
        a, p = c.angle.to_numpy(float), c.p_yes.to_numpy(float)
        facing = r["facing"]
        if facing in ("left", "right"):
            eps = {v: epsilon(a, p, shift(v, r["relation"], facing)) for v in VIEWS}
            r |= {f"eps_{v}": e for v, e in eps.items()}
            best = min(eps, key=eps.get)
            r["distinguishable"] = distinguishable(r["relation"], facing)
            r["implied"] = best if eps[best] < FLAT_EPS else "none"
        else:
            r |= {f"eps_{n}": epsilon(a, p, s[r["relation"]]) for n, s in CONVENTION_SHIFT.items()}
            r["distinguishable"] = False
        r["p_range"] = p.max() - p.min()
        out.append(r)
    return pd.DataFrame(out)
