"""M3: dataset adapters (synthetic + FoREST) used by scripts/m3/extract.py."""

import pytest

from leftofwhom.m1_prompting.forest import RAW_DIR, ForestItem, answer_under, file_name
from leftofwhom.m3_probing import datasets as D
from leftofwhom.m3_probing import synthetic as S


def _forest_item(obj2_dir="front", labels=("external intrinsic", "external relative")):
    return ForestItem(
        item_id="A-camera-FRTEXT000000_front", scenario_id="A-FRTEXT000000",
        context="A bicycle is to the left of a sheep. The sheep is facing toward the camera.",
        question="Looking through the camera perspective, how does bicycle appear?",
        obj1="bicycle", obj2="sheep", obj2_dir=obj2_dir, relation="left", cue="ambiguous",
        perspective="camera", forest_labels=list(labels), gold_answers=["right", "left"],
        frame_answers={f: answer_under(f, "left", obj2_dir, "camera") for f in ("intrinsic", "relative")},
    )


def test_forest_adapter():
    it = _forest_item()
    assert D.relatum(it) == "sheep"
    assert D.answers_by_frame(it) == ("left", "right")
    assert D.distinguishable(it)
    cols = D.item_columns(it)
    assert cols["scene_id"] == "A-FRTEXT000000" and cols["cue"] == "ambiguous"
    assert cols["forest_labels"] == "external intrinsic|external relative"
    assert (cols["answer_if_relative"], cols["answer_if_intrinsic"]) == ("left", "right")

    nofront = _forest_item("nan", ("external relative",))
    assert not D.distinguishable(nofront) and D.item_columns(nofront)["answer_if_intrinsic"] == ""


def test_synthetic_adapter_matches_item():
    for it in S.generate(595, 2)[:200]:
        assert D.distinguishable(it) == it.distinguishable
        assert D.relatum(it) == it.relatum
        assert D.item_columns(it)["scene_id"] == it.scene_id


def test_dev_is_not_offered():
    assert "forest_dev" not in D.DATASETS
    with pytest.raises(ValueError):
        D.load_items("forest_dev", 595, 2)


@pytest.mark.skipif(not (RAW_DIR / file_name("A", "camera")).exists(), reason="FoREST not downloaded")
def test_forest_splits_load_and_are_disjoint():
    train, test = D.load_items("forest_train", 595, 2), D.load_items("forest_test", 595, 2)
    assert len(test) == 5182   # M1's test runs used 5,182 items
    assert not {it.scenario_id for it in train} & {it.scenario_id for it in test}
