"""FoREST loader (M1).

Source: https://github.com/HLR/FoREST (MIT), Dataset/*_QA_{camera,relatum}_total.json, commit
05d9e78. Each file is {"dataset": str, "data": [record]} with record fields
id, context, label (list of FoR strings), obj1, obj2, obj2_dir (front/left/back/right/"nan"),
relation (left/right/front/back), original_context, question, candidate_answer (list).

Facts checked against the files (see tests/test_forest_geometry.py):
- FoREST has four FoR classes: {external, internal} x {intrinsic, relative}. There is no absolute frame.
- A-split = ambiguous context (usually 2+ FoR labels); C-split = clear context (exactly 1 label).
- `candidate_answer` is the set of correct answers, but its order is NOT aligned with `label`,
  so we derive the answer under each frame from geometry (`answer_under`) instead.
- Objects without an intrinsic front have obj2_dir == "nan" (only relative frames apply).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..common.config import REPO_ROOT

RAW_DIR = REPO_ROOT / "data" / "raw" / "forest"
FOREST_COMMIT = "05d9e78cbaad4540426dfa5281188b6822e15bad"
FOREST_URL = "https://raw.githubusercontent.com/HLR/FoREST/{commit}/Dataset/{name}"

ANSWERS = ("left", "right", "front", "back")
FOREST_LABELS = ("external relative", "external intrinsic", "internal relative", "internal intrinsic")
CUES = {"A": "ambiguous", "C": "clear"}
PERSPECTIVES = ("camera", "relatum")

# Camera-centred plane: x = camera's right, y = depth away from the camera.
_VEC = {"right": (1, 0), "left": (-1, 0), "back": (0, 1), "front": (0, -1)}
_NAME = {v: k for k, v in _VEC.items()}
# Direction the relatum faces, in camera coordinates. "front" = facing the camera.
# Mapping for "left"/"right" was chosen to agree with every record (verified in tests).
_FACING = {"front": (0, -1), "back": (0, 1), "left": (-1, 0), "right": (1, 0)}


def _to_camera(rel: str, facing: tuple[int, int]) -> tuple[int, int]:
    """Direction `rel` in the relatum's own frame -> camera coordinates."""
    fx, fy = facing
    front, left = (fx, fy), (-fy, fx)
    x, y = {"front": (0, 1), "back": (0, -1), "left": (-1, 0), "right": (1, 0)}[rel]  # (right, front)
    return (x * -left[0] + y * front[0], x * -left[1] + y * front[1])


def _from_camera(vec: tuple[int, int], facing: tuple[int, int]) -> str:
    for rel in ANSWERS:
        if _to_camera(rel, facing) == vec:
            return rel
    raise ValueError(vec)


def coarse_frame(forest_label: str) -> str:
    """'external intrinsic' -> 'intrinsic' (shared-contract frame label)."""
    return forest_label.split()[-1]


def answer_under(frame: str, relation: str, obj2_dir: str, perspective: str) -> str | None:
    """Correct answer if the context's relation is read in `frame` (relative|intrinsic).

    Returns None when the frame does not apply (intrinsic reading of an object with no front).
    """
    has_front = obj2_dir in _FACING
    if frame == "intrinsic" and not has_front:
        return None
    facing = _FACING.get(obj2_dir)
    cam = _VEC[relation] if frame == "relative" else _to_camera(relation, facing)
    if perspective == "camera":
        return _NAME[cam]
    if not has_front:
        return None
    return _from_camera(cam, facing)


@dataclass
class ForestItem:
    item_id: str           # "<cue>-<perspective>-<FoREST id>", unique across files
    scenario_id: str       # FoREST id without the orientation suffix; used to group splits
    context: str
    question: str
    obj1: str
    obj2: str
    obj2_dir: str
    relation: str
    cue: str               # ambiguous | clear
    perspective: str       # camera | relatum
    forest_labels: list[str]
    gold_answers: list[str]                # every correct answer (FoREST candidate_answer)
    frame_answers: dict[str, str | None] = field(default_factory=dict)  # coarse frame -> answer

    @property
    def object_type(self) -> str:
        return "with_intrinsic_front" if self.obj2_dir in _FACING else "without_intrinsic_front"

    @property
    def frame(self) -> str:
        """Intended frame: the single coarse frame for C-split, 'ambiguous' for A-split."""
        frames = sorted({coarse_frame(l) for l in self.forest_labels})
        return frames[0] if len(frames) == 1 else "ambiguous"

    def labeled_answers(self) -> set[str]:
        """Answers under the FoR(s) FoREST labels this item with (should equal gold_answers)."""
        return {self.frame_answers[coarse_frame(l)] for l in self.forest_labels}

    def implied_frame(self, prediction: str) -> str:
        """Which reading of the context the prediction is consistent with."""
        hits = [f for f, a in self.frame_answers.items() if a == prediction]
        if len(hits) == 2:
            return "indistinguishable"
        return hits[0] if hits else "neither"


def file_name(cue_letter: str, perspective: str) -> str:
    return f"{cue_letter}-split_QA_{perspective}_total.json"


def download(raw_dir: Path = RAW_DIR, commit: str = FOREST_COMMIT) -> None:
    import urllib.request

    raw_dir.mkdir(parents=True, exist_ok=True)
    for c in CUES:
        for p in PERSPECTIVES:
            name = file_name(c, p)
            dest = raw_dir / name
            if not dest.exists():
                urllib.request.urlretrieve(FOREST_URL.format(commit=commit, name=name), dest)


def load_all(raw_dir: Path = RAW_DIR) -> list[ForestItem]:
    items = []
    for c, cue in CUES.items():
        for p in PERSPECTIVES:
            path = raw_dir / file_name(c, p)
            with open(path, encoding="utf-8") as f:
                records = json.load(f)["data"]
            for r in records:
                items.append(ForestItem(
                    item_id=f"{c}-{p}-{r['id']}",
                    scenario_id=f"{c}-{r['id'].split('_')[0]}",
                    context=r["context"], question=r["question"],
                    obj1=r["obj1"], obj2=r["obj2"], obj2_dir=r["obj2_dir"], relation=r["relation"],
                    cue=cue, perspective=p,
                    forest_labels=list(r["label"]), gold_answers=list(r["candidate_answer"]),
                    # Both readings for every item (not only the labeled ones), so a clear-cue item's
                    # answer can still reveal that the model used the other frame.
                    frame_answers={f: answer_under(f, r["relation"], r["obj2_dir"], p)
                                   for f in ("intrinsic", "relative")},
                ))
    return items


def load_split_ids(split: str) -> set[str]:
    path = REPO_ROOT / "data" / "splits" / f"forest_{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/m1/make_forest_splits.py first")
    return set(path.read_text(encoding="utf-8").split())


def load_forest(split: str, subset_size: int | None = None, seed: int = 0) -> list[ForestItem]:
    """Items whose scenario is in data/splits/forest_<split>.txt, optionally subsampled."""
    import random

    ids = load_split_ids(split)
    items = [it for it in load_all() if it.scenario_id in ids]
    if subset_size is not None and subset_size < len(items):
        items = random.Random(seed).sample(items, subset_size)
    return items
