"""Accuracy breakdowns and frame confusion matrix (M1). Works on rows from read_results."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping


def accuracy(rows: Iterable[Mapping[str, str]]) -> float:
    rows = list(rows)
    if not rows:
        return float("nan")
    return sum(r["prediction"] == r["gold"] for r in rows) / len(rows)


def accuracy_by(rows: Iterable[Mapping[str, str]], *keys: str) -> dict[tuple[str, ...], tuple[float, int]]:
    """Accuracy and count per group, e.g. accuracy_by(rows, "frame", "object_type")."""
    groups: dict[tuple[str, ...], list] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return {g: (accuracy(rs), len(rs)) for g, rs in sorted(groups.items())}


def confusion_matrix(
    rows: Iterable[Mapping[str, str]], true_key: str = "frame", pred_key: str = "implied_frame"
) -> Counter:
    """Counts of (intended frame, frame the answer implies).

    `implied_frame` is an extra column M1 adds after mapping each prediction to the frame it is
    consistent with; how to derive it depends on the FoREST answer format (TODO).
    """
    return Counter((r[true_key], r[pred_key]) for r in rows)
