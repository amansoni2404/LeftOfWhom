"""COMFORT items for M2 (Zhang et al., ICLR 2025; github.com/sled-group/COMFORT).

Facts below were read from the COMFORT code and the dataset's config.json files, and checked against
rendered images (not taken from the paper text):

- Three sets: comfort_ball (reference = sphere, no front) and comfort_car_ref_facing_{left,right}
  (10 reference objects with a front, plus a woman, the "addressee", standing at the image's left).
- Each relation folder (behind, infrontof, totheleft, totheright) holds one sub-folder per scene
  variation with 37 renders: the target object circles the reference in 10 degree steps. The last
  render (step 36) repeats step 0 and is dropped, as in COMFORT's accuracy code.
- config.json `mapping` gives the angle of each render. For "to the left of" angle 0 is the image's left.
- World axes: camera on +x looking along -x, image right = +y, addressee on -y looking along +y.

The question is COMFORT's: "From the X's viewpoint, is the A to the left of the B?" (yes/no).
A relation holds under a viewpoint when cos(angle + SHIFT) > 0 (COMFORT's "acc" ground truth).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from ..common.config import REPO_ROOT

HF_REPO = "sled-umich/COMFORT"
HF_REVISION = "b1e5bcc421cc3fd78186001a7881146712658534"
COMFORT_CODE_COMMIT = "e95a3bd00a0e957fc32e8107951fc7a6147f98f9"
SETS = {"ball": "comfort_ball", "car_left": "comfort_car_ref_facing_left", "car_right": "comfort_car_ref_facing_right"}
DATA_DIR = REPO_ROOT / "data" / "raw" / "comfort"
SPLIT_DIR = REPO_ROOT / "data" / "splits"

RELATIONS = {"behind": "behind", "infrontof": "in front of", "totheleft": "to the left of", "totheright": "to the right of"}
N_STEPS = 36  # step 36 duplicates step 0

# COMFORT shape names -> words (spatial_gen.py)
SHAPE_NAMES = {
    "Sphere": "sphere", "Horse": "horse", "HorseL": "horse", "HorseR": "horse", "Bench": "bench",
    "Laptop": "laptop", "Sofa": "sofa", "Basketball": "basketball", "Chair": "chair", "Dog": "dog",
    "Bed": "bed", "Duck": "duck", "bicycle_mountain": "bicycle", "car_sedan": "car",
}

# Angle shift per viewpoint (COMFORT accuracy_metric.for_shift + helper.FOR_MAP). Front/back use the
# English convention: "in front of" = on the viewer's side, i.e. the "rotated" frame for front/back.
_LR, _FB = ("totheleft", "totheright"), ("infrontof", "behind")


def shift(viewpoint: str, relation: str, facing: str | None = None) -> int:
    """Degrees added to the angle so that cos(angle + shift) is how well `relation` holds."""
    if viewpoint == "camera":
        return 0 if relation in _LR else 180
    if viewpoint == "addressee":
        return 90 if relation in _LR else 270
    if viewpoint == "reference":
        if facing not in ("left", "right"):
            raise ValueError("reference viewpoint needs an object with a front")
        return {"left": 270, "right": 90}[facing]
    raise ValueError(viewpoint)


# Alternative coordinate transformations for the camera viewpoint (COMFORT "convention" test).
CONVENTION_SHIFT = {
    "reflected": {"totheleft": 0, "totheright": 0, "infrontof": 180, "behind": 180},   # English
    "rotated": {r: 180 for r in RELATIONS},
    "translated": {r: 0 for r in RELATIONS},
}


def degree(angle: float, sh: float) -> float:
    c = math.cos(math.radians(angle + sh))
    return 0.0 if abs(c) < 1e-10 else c


def holds(angle: float, sh: float) -> str:
    return "yes" if degree(angle, sh) > 0 else "no"


# ------------------------------------------------------------------ text version of a scene
_POINTS = ["north", "north-northeast", "northeast", "east-northeast", "east", "east-southeast", "southeast",
           "south-southeast", "south", "south-southwest", "southwest", "west-southwest", "west",
           "west-northwest", "northwest", "north-northwest"]
# World angle of render 0 for each relation (config angle_range[0]).
START_ANGLE = {"infrontof": 0, "behind": 180, "totheleft": 90, "totheright": 270}


def bearing(relation: str, angle: int) -> int:
    """Compass bearing of the target from the reference. The camera looks north (world -x); east = image right."""
    world = START_ANGLE[relation] + angle + 180
    return round((180 - world) % 360) % 360


def describe(obj1: str, obj2: str, relation: str, angle: int, facing: str | None) -> str:
    """Viewpoint-neutral description: says where things are on a compass, never left/right/front/behind,
    so no candidate frame gets its answer for free."""
    b = bearing(relation, angle)
    s = f"The camera is south of the {obj2} and looks north. "
    if facing:
        west_east = {"left": "west", "right": "east"}[facing]
        s += f"The {obj2} faces {west_east}. A woman stands west of the {obj2} and faces east. "
    s += (f"Seen from above, the {obj1} is at a compass bearing of {b} degrees from the {obj2} "
          f"({_POINTS[round(b / 22.5) % 16]}).")
    return s


def describe_camera(obj1: str, obj2: str, relation: str, angle: int, facing: str | None) -> str:
    """The same scene in picture terms (left/right side of the picture, closer to / farther from the camera).
    Every non-zero component is named, so the answer under every viewpoint can be derived from the text."""
    b = math.radians(bearing(relation, angle))
    parts = []
    for comp, pos, neg in ((math.sin(b), "toward the right side of the picture", "toward the left side of the picture"),
                           (math.cos(b), "farther from the camera", "closer to the camera")):
        if abs(comp) > 1e-9:
            parts.append((abs(comp), pos if comp > 0 else neg))
    parts.sort(key=lambda t: -t[0])
    if len(parts) == 1:
        where = "directly " + parts[0][1]
    elif parts[1][0] > 0.6:          # 40 and 50 degrees: both components matter about equally
        where = f"{parts[0][1]} and about equally {parts[1][1]}"
    else:
        where = f"mostly {parts[0][1]} and slightly {parts[1][1]}"
    s = f"In the camera's picture, the {obj2} is in the center. "
    if facing:
        s += (f"The {obj2} faces the {facing} side of the picture. A woman stands at the left side of the picture and "
              f"faces the {obj2}. ")
    return s + f"Starting from the {obj2}, the {obj1} is {where}."


# ------------------------------------------------------------------ items
@dataclass(frozen=True)
class Item:
    item_id: str
    dataset: str            # ball | car_left | car_right
    variation: str          # COMFORT variation folder
    relation: str
    step: int
    angle: int
    viewpoint: str          # none | camera | addressee | reference
    obj1: str
    obj2: str
    facing: str | None
    image: Path
    answers: dict = field(hash=False)   # viewpoint -> yes/no, for the viewpoints that exist in the scene

    @property
    def scene(self) -> str:
        return f"{self.dataset}/{self.variation}"

    @property
    def object_type(self) -> str:
        return "with_intrinsic_front" if self.facing else "without_intrinsic_front"

    @property
    def cue(self) -> str:
        return "ambiguous" if self.viewpoint == "none" else "clear"

    @property
    def frame(self) -> str:
        """Shared label. The addressee's viewpoint is also a relative frame (another observer)."""
        if self.viewpoint == "reference":
            return "intrinsic"
        if self.viewpoint == "none" and self.facing:
            return "ambiguous"
        return "relative"

    @property
    def gold_answers(self) -> list[str]:
        if self.viewpoint != "none":
            return [self.answers[self.viewpoint]]
        return sorted(set(self.answers.values()))   # any available reading is acceptable

    @property
    def question(self) -> str:
        core = f"is the {self.obj1} {RELATIONS[self.relation]} the {self.obj2}?"
        who = {"none": None, "camera": "camera", "addressee": "woman", "reference": self.obj2}[self.viewpoint]
        return core[0].upper() + core[1:] if who is None else f"From the {who}'s viewpoint, {core}"

    @property
    def description(self) -> str:
        return describe(self.obj1, self.obj2, self.relation, self.angle, self.facing)

    def scene_text(self, mode: str) -> str | None:
        """Text that replaces the image in the two text modes; None for image and blind."""
        if mode == "text_only":
            return self.description
        if mode == "text_camera":
            return describe_camera(self.obj1, self.obj2, self.relation, self.angle, self.facing)
        return None


def _object_names(cfg: dict) -> tuple[str, str]:
    o1, o2 = SHAPE_NAMES[cfg["var_shape"]], SHAPE_NAMES[cfg["ref_shape"]]
    if o1 == "sphere":
        o1, o2 = f"{cfg['var_color']} {o1}", f"{cfg['ref_color']} {o2}"
    return o1, o2


def load_all(data_dir: Path = DATA_DIR) -> list[Item]:
    items = []
    for ds, folder in SETS.items():
        facing = {"ball": None, "car_left": "left", "car_right": "right"}[ds]
        views = ["camera"] if ds == "ball" else ["camera", "addressee", "reference"]
        for rel in RELATIONS:
            for var_dir in sorted(p for p in (data_dir / folder / rel).iterdir() if p.is_dir()):
                cfg = json.loads((var_dir / "config.json").read_text())
                if cfg["relation"] != rel or len(cfg["mapping"]) != 37:
                    raise ValueError(f"unexpected config in {var_dir}")
                o1, o2 = _object_names(cfg)
                for step in range(N_STEPS):
                    angle = int(cfg["mapping"][f"{step}.png"])
                    answers = {v: holds(angle, shift(v, rel, facing)) for v in views}
                    for view in ["none", *views]:
                        items.append(Item(
                            item_id=f"{ds}/{var_dir.name}/{rel}/{step:02d}/{view}", dataset=ds,
                            variation=var_dir.name, relation=rel, step=step, angle=angle, viewpoint=view,
                            obj1=o1, obj2=o2, facing=facing, image=var_dir / f"{step}.png", answers=answers))
    return items


def split_key(it: Item) -> str:
    """Both facings (and all renders) of one reference object stay in one split."""
    return f"{'ball' if it.dataset == 'ball' else 'car'}/{it.variation}"


def load_comfort(split: str, subset: int | None = None, seed: int = 0, data_dir: Path = DATA_DIR) -> list[Item]:
    keys = set((SPLIT_DIR / f"comfort_{split}.txt").read_text().split())
    items = [it for it in load_all(data_dir) if split_key(it) in keys]
    if subset and subset < len(items):
        items = random.Random(seed).sample(items, subset)
    return items


def download(data_dir: Path = DATA_DIR) -> None:
    """Fetch the three zips at the pinned revision and unpack them into data_dir."""
    import zipfile

    from huggingface_hub import hf_hub_download

    data_dir.mkdir(parents=True, exist_ok=True)
    for folder in SETS.values():
        if not (data_dir / folder).is_dir():
            z = hf_hub_download(HF_REPO, f"{folder}.zip", repo_type="dataset", revision=HF_REVISION)
            with zipfile.ZipFile(z) as f:
                f.extractall(data_dir)
