"""M2: COMFORT geometry, item labels, prompts. Pure logic; the data-dependent test skips without the download."""

import math

import pytest

from leftofwhom.m2_vlm import prompts as P
from leftofwhom.m2_vlm.comfort import DATA_DIR, RELATIONS, START_ANGLE, bearing, describe, describe_camera, holds, load_all, shift, split_key

HEADING = {"north": 0, "east": 90, "south": 180, "west": 270}
ANGLES = range(-180, 180, 10)


def independent_answer(relation, b, viewpoint, facing):
    """Answer derived only from compass facts: where each viewer stands and which way they face."""
    if viewpoint == "reference":      # object's own axes
        h = HEADING[{"left": "west", "right": "east"}[facing]]
        target = {"infrontof": h, "behind": h + 180, "totheright": h + 90, "totheleft": h - 90}[relation]
    else:                             # viewer looking at the reference; "in front" = nearer to the viewer
        h = HEADING[{"camera": "north", "addressee": "east"}[viewpoint]]
        target = {"infrontof": h + 180, "behind": h, "totheright": h + 90, "totheleft": h - 90}[relation]
    c = math.cos(math.radians(b - target))
    return "yes" if c > 1e-9 else "no"


@pytest.mark.parametrize("relation", RELATIONS)
@pytest.mark.parametrize("facing", ["left", "right"])
@pytest.mark.parametrize("viewpoint", ["camera", "addressee", "reference"])
def test_shifts_agree_with_compass(relation, facing, viewpoint):
    for a in ANGLES:
        assert holds(a, shift(viewpoint, relation, facing)) == independent_answer(relation, bearing(relation, a), viewpoint, facing)


def test_bearing_known_points():
    assert bearing("totheleft", 0) == 270        # image left = west
    assert bearing("infrontof", -180) == 180     # nearest the camera = south
    assert START_ANGLE["behind"] == 180 and bearing("behind", -180) == 0


def test_description_is_viewpoint_neutral():
    text = describe("basketball", "car", "totheleft", 30, "left").lower()
    assert not any(w in text.split() for w in ("left", "right", "front", "behind", "back"))


@pytest.mark.parametrize("relation", RELATIONS)
def test_camera_description_determines_every_answer(relation):
    """Read lateral/depth signs back from the text alone and re-derive the camera's and woman's answers."""
    for a in ANGLES:
        t = describe_camera("basketball", "car", relation, a, "left").split("Starting from")[1]
        right = ("right side" in t) - ("left side" in t)
        far = ("farther" in t) - ("closer" in t)
        cam = {"totheright": right, "totheleft": -right, "behind": far, "infrontof": -far}[relation]
        # the woman looks from the picture's left to its right: her left = far, her "behind" = picture right
        wom = {"totheright": -far, "totheleft": far, "behind": right, "infrontof": -right}[relation]
        assert holds(a, shift("camera", relation)) == ("yes" if cam > 0 else "no")
        assert holds(a, shift("addressee", relation)) == ("yes" if wom > 0 else "no")


def test_prompts_and_parsing():
    u = P.user_message("viewpoint_first", "Q?", "car", True)
    assert '"Viewpoint: woman"' in u and '"Viewpoint: car"' in u
    assert "woman" not in P.user_message("viewpoint_first", "Q?", "blue sphere", False)
    assert P.user_message("standard", "Q?", "car", True, "D.").startswith("Scene: D.\nQuestion: Q?")
    assert P.stated_viewpoint("Viewpoint: The woman\nShe", "car") == "addressee"
    assert P.stated_viewpoint("**Viewpoint: car**", "car") == "reference"
    assert P.stated_viewpoint("the camera sees", "car") == "none"
    assert P.final_yes_no("so it is left.\nFinal answer: No") == "no"
    assert P.final_yes_no("Therefore, the answer is yes.") == "yes"
    assert P.final_yes_no("I think so") == "unparsed"


@pytest.mark.skipif(not (DATA_DIR / "comfort_ball").is_dir(), reason="COMFORT not downloaded")
def test_items():
    items = load_all()
    assert len(items) == 12960 and len({i.item_id for i in items}) == 12960
    assert len({split_key(i) for i in items}) == 15
    for i in items:
        assert i.gold_answers and set(i.gold_answers) <= {"yes", "no"}
        if i.cue == "clear":
            assert i.gold_answers == [i.answers[i.viewpoint]]
