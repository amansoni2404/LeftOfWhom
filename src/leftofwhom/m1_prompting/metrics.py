"""Accuracy breakdowns, bootstrap CIs and frame confusion counts (M1).

Works on rows from common.results.read_results (all values are strings). A row is correct when
its `correct` column is "1"; FoREST A-split items have several correct answers, so plain
prediction == gold equality is not enough.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence


def is_correct(r: Mapping[str, str]) -> bool:
    if "correct" in r and r["correct"] != "":
        return str(r["correct"]) in ("1", "True", "true")
    return r["prediction"] in str(r["gold"]).split("|")


def accuracy(rows: Iterable[Mapping[str, str]]) -> float:
    rows = list(rows)
    if not rows:
        return float("nan")
    return sum(is_correct(r) for r in rows) / len(rows)


def bootstrap_ci(values: Sequence[bool], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for a mean of 0/1 values."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    return means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot) - 1]


def group(rows: Iterable[Mapping[str, str]], keys: Sequence[str]) -> dict[tuple[str, ...], list]:
    groups: dict[tuple[str, ...], list] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return dict(sorted(groups.items()))


def accuracy_by(rows: Iterable[Mapping[str, str]], *keys: str) -> dict[tuple[str, ...], tuple[float, int]]:
    """Accuracy and count per group, e.g. accuracy_by(rows, "frame", "object_type")."""
    return {g: (accuracy(rs), len(rs)) for g, rs in group(rows, keys).items()}


def confusion_matrix(
    rows: Iterable[Mapping[str, str]], true_key: str = "frame", pred_key: str = "implied_frame"
) -> Counter:
    """Counts of (intended frame, frame the answer implies)."""
    return Counter((r[true_key], r[pred_key]) for r in rows)
