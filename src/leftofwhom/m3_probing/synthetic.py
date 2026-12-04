"""Synthetic frame-of-reference set (M3, RQ3).

Every *scene* (relatum, locatum, relation, relatum orientation, question perspective) appears in each
cue condition: a relative cue, an intrinsic cue and no cue. So items of a scene differ only in the cue,
and a probe cannot separate frames by objects, relations or orientations. Wording follows FoREST's style
("A tree is on the right of a chair from the chair's perspective. The chair is facing ...") so probes
can later be tested on FoREST.

Labels come from geometry, not hand annotation: `answer_under` from M1's FoREST loader (imported, not
copied; it is checked against all 25,464 FoREST answers in tests/test_forest_geometry.py). Orientation
values use FoREST's `obj2_dir` convention: front = facing toward the camera, back = facing away,
left/right = facing to the camera's left/right.

Cue phrasings come in parallel pairs (index k): relative phrasing k and intrinsic phrasing k differ
only in whose viewpoint is named. A scene uses the same k for both frames, so they form minimal pairs,
and holding out a phrasing index tests whether a probe generalises beyond the cue's exact words.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from ..m1_prompting.forest import answer_under

GENERATOR_VERSION = "v1"

RELATA_WITH_FRONT = ("car", "chair", "dog", "horse", "bench", "bus", "bicycle", "cow")
RELATA_NO_FRONT = ("ball", "box", "tree", "barrel", "rock", "vase")
LOCATA = ("cup", "book", "bag", "lamp", "bottle", "umbrella")

RELATIONS = {
    "left": "to the left of",
    "right": "to the right of",
    "front": "in front of",
    "back": "behind",
}
# FoREST obj2_dir value -> sentence. "Camera's left" = the left side of the camera's view.
ORIENTATIONS = {
    "front": "facing toward the camera",
    "back": "facing away from the camera",
    "left": "facing to the camera's left",
    "right": "facing to the camera's right",
}
RELATIVE_CUES = (
    "from the camera's perspective",
    "as seen from the camera",
    "from the viewer's point of view",
    "relative to the camera",
)
INTRINSIC_CUES = (
    "from the {r}'s perspective",
    "as seen from the {r}",
    "from the {r}'s point of view",
    "relative to the {r}",
)
QUESTIONS = {  # perspective values follow answer_under: camera | relatum
    "camera": "From the camera's perspective, where is the {l} relative to the {r}?",
    "relatum": "From the {r}'s perspective, where is the {l} relative to the {r}?",
}
N_PHRASINGS = len(RELATIVE_CUES)
CUE_FRAMES = ("relative", "intrinsic", "none")


@dataclass(frozen=True)
class SynItem:
    item_id: str
    scene_id: str
    context: str
    question: str
    relatum: str             # obj2 in FoREST terms
    locatum: str             # obj1
    relation: str            # left | right | front | back (word used in the context)
    obj2_dir: str            # relatum orientation, FoREST convention; "nan" = no intrinsic front
    perspective: str         # camera | relatum (the question's perspective)
    cue_frame: str           # relative | intrinsic | none (which frame the context's cue names)
    cue_phrasing: int        # index into RELATIVE_CUES / INTRINSIC_CUES; -1 for no cue
    frame: str               # intended frame: relative | intrinsic | ambiguous (no cue, relatum has a front)
    object_type: str         # with_intrinsic_front | without_intrinsic_front
    answer_if_relative: str
    answer_if_intrinsic: str | None   # None when the relatum has no front
    gold_answers: tuple[str, ...]     # every correct answer (both readings for no-cue items)

    @property
    def distinguishable(self) -> bool:
        """True if the two readings give different answers, so the answer reveals the frame used."""
        return self.answer_if_intrinsic is not None and self.answer_if_intrinsic != self.answer_if_relative

    def implied_frame(self, prediction: str) -> str:
        """relative | intrinsic | indistinguishable | neither (same definition as M1's ForestItem)."""
        hits = [f for f, a in (("relative", self.answer_if_relative),
                               ("intrinsic", self.answer_if_intrinsic)) if a == prediction]
        if len(hits) == 2:
            return "indistinguishable"
        return hits[0] if hits else "neither"


def _a(noun: str) -> str:
    return "an" if noun[0] in "aeiou" else "a"


def _context(locatum: str, relation: str, relatum: str, cue: str, obj2_dir: str) -> str:
    text = f"{_a(locatum).capitalize()} {locatum} is {RELATIONS[relation]} {_a(relatum)} {relatum}"
    text += f" {cue}." if cue else "."
    if obj2_dir != "nan":
        text += f" The {relatum} is {ORIENTATIONS[obj2_dir]}."
    return text


def _make_item(scene_id: str, relatum: str, locatum: str, relation: str, obj2_dir: str,
               perspective: str, cue_frame: str, k: int) -> SynItem:
    if cue_frame == "relative":
        cue = RELATIVE_CUES[k]
    elif cue_frame == "intrinsic":
        cue = INTRINSIC_CUES[k].format(r=relatum)
    else:
        cue, k = "", -1
    ans_rel = answer_under("relative", relation, obj2_dir, perspective)
    ans_int = answer_under("intrinsic", relation, obj2_dir, perspective)
    if ans_rel is None:
        raise ValueError(f"relative reading undefined for {scene_id}")
    if cue_frame == "relative":
        gold = (ans_rel,)
    elif cue_frame == "intrinsic":
        if ans_int is None:
            raise ValueError(f"intrinsic cue on a relatum without a front: {scene_id}")
        gold = (ans_int,)
    else:
        gold = tuple(sorted({a for a in (ans_rel, ans_int) if a is not None}))
    suffix = "none" if cue_frame == "none" else f"{cue_frame[:3]}{k}"
    return SynItem(
        item_id=f"{scene_id}-{suffix}",
        scene_id=scene_id,
        context=_context(locatum, relation, relatum, cue, obj2_dir),
        question=QUESTIONS[perspective].format(l=locatum, r=relatum),
        relatum=relatum, locatum=locatum, relation=relation, obj2_dir=obj2_dir,
        perspective=perspective, cue_frame=cue_frame, cue_phrasing=k,
        # No cue: ambiguous if the relatum has a front; otherwise only the relative reading exists
        # (FoREST labels such contexts with the single frame "external relative", as M1 does).
        frame=cue_frame if cue_frame != "none" else ("ambiguous" if obj2_dir != "nan" else "relative"),
        object_type="with_intrinsic_front" if obj2_dir != "nan" else "without_intrinsic_front",
        answer_if_relative=ans_rel, answer_if_intrinsic=ans_int, gold_answers=gold,
    )


def _phrasing_sets(n_scenes: int, per_scene: int, rng: random.Random) -> list[tuple[int, ...]]:
    """A phrasing subset per scene; every subset used equally often (exactly, when it divides)."""
    combos = list(itertools.combinations(range(N_PHRASINGS), per_scene))
    sets = [combos[i % len(combos)] for i in range(n_scenes)]
    rng.shuffle(sets)
    return sets


def generate(seed: int, phrasings_per_scene: int = 2) -> list[SynItem]:
    """The full synthetic set, deterministic given (seed, phrasings_per_scene, GENERATOR_VERSION).

    With-front scenes: relatum x locatum x relation x orientation x perspective; each gets one no-cue
    item plus `phrasings_per_scene` relative and the same number of intrinsic items (same phrasings).
    No-front scenes (camera perspective only, no orientation): one no-cue item plus relative items.
    """
    if not 1 <= phrasings_per_scene <= N_PHRASINGS:
        raise ValueError(f"phrasings_per_scene must be in 1..{N_PHRASINGS}")
    rng = random.Random(seed)

    front_scenes = list(itertools.product(RELATA_WITH_FRONT, LOCATA, RELATIONS, ORIENTATIONS, QUESTIONS))
    nofront_scenes = [(r, l, rel, "nan", "camera")
                      for r, l, rel in itertools.product(RELATA_NO_FRONT, LOCATA, RELATIONS)]
    items: list[SynItem] = []
    n = 0
    for scenes, cue_frames in ((front_scenes, ("relative", "intrinsic")), (nofront_scenes, ("relative",))):
        for scene, ks in zip(scenes, _phrasing_sets(len(scenes), phrasings_per_scene, rng)):
            scene_id = f"syn{n:04d}"
            n += 1
            items.append(_make_item(scene_id, *scene, "none", -1))
            for cue_frame in cue_frames:
                for k in ks:
                    items.append(_make_item(scene_id, *scene, cue_frame, k))
    return items


def save(items: list[SynItem], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({**asdict(it), "distinguishable": it.distinguishable}) + "\n")
    return path


def load(path: str | Path) -> list[SynItem]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            d.pop("distinguishable", None)
            d["gold_answers"] = tuple(d["gold_answers"])
            items.append(SynItem(**d))
    return items
