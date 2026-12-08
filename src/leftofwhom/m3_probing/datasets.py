"""Datasets M3 extracts hidden states for.

- synthetic:     M3's templated set (synthetic.py).
- forest_train:  FoREST items whose scenario is in data/splits/forest_train.txt (M1's loader).
- forest_test:   same for the test split.

FoREST dev is deliberately not offered: M4 tunes steering strength on dev, and probe training/evaluation
must stay disjoint from that (PROJECT_CONTEXT.md section 6). Probes train on forest_train and are
evaluated on forest_test.
"""

from __future__ import annotations

from ..m1_prompting.forest import ForestItem, load_forest
from . import synthetic as S

DATASETS = ("synthetic", "forest_train", "forest_test")


def load_items(dataset: str, seed: int, phrasings_per_scene: int) -> list:
    if dataset == "synthetic":
        return S.generate(seed, phrasings_per_scene)
    if dataset in ("forest_train", "forest_test"):
        return load_forest(dataset.removeprefix("forest_"))
    raise ValueError(f"unknown dataset {dataset!r}; choose from {DATASETS} "
                     "(FoREST dev is reserved for M4's steering tuning)")


def relatum(it) -> str:
    return it.relatum if isinstance(it, S.SynItem) else it.obj2


def answers_by_frame(it) -> tuple[str | None, str | None]:
    if isinstance(it, S.SynItem):
        return it.answer_if_relative, it.answer_if_intrinsic
    return it.frame_answers.get("relative"), it.frame_answers.get("intrinsic")


def distinguishable(it) -> bool:
    """True if relative and intrinsic readings give different answers (the answer reveals the frame)."""
    rel, intr = answers_by_frame(it)
    return rel is not None and intr is not None and rel != intr


def item_columns(it) -> dict:
    """Dataset-specific columns for the results CSV (after the shared ones)."""
    rel, intr = answers_by_frame(it)
    if isinstance(it, S.SynItem):
        return dict(
            scene_id=it.scene_id, cue_frame=it.cue_frame, cue_phrasing=it.cue_phrasing,
            relatum=it.relatum, locatum=it.locatum, relation=it.relation, obj2_dir=it.obj2_dir,
            perspective=it.perspective, answer_if_relative=rel, answer_if_intrinsic=intr or "",
        )
    assert isinstance(it, ForestItem)
    return dict(
        scene_id=it.scenario_id, cue=it.cue, forest_labels="|".join(it.forest_labels),
        relatum=it.obj2, locatum=it.obj1, relation=it.relation, obj2_dir=it.obj2_dir,
        perspective=it.perspective, answer_if_relative=rel or "", answer_if_intrinsic=intr or "",
    )
