"""Check the frame geometry in forest.py against FoREST's own answers.

The full-data test runs only when data/raw/forest/ has been downloaded.
"""

import pytest

from leftofwhom.m1_prompting.forest import RAW_DIR, answer_under, file_name, load_all


def test_hand_examples():
    # "A bicycle is to the left of a sheep. The sheep is facing toward the camera."
    assert answer_under("relative", "left", "front", "camera") == "left"
    assert answer_under("intrinsic", "left", "front", "camera") == "right"
    assert answer_under("relative", "left", "front", "relatum") == "right"
    assert answer_under("intrinsic", "left", "front", "relatum") == "left"
    # Object without a front: intrinsic reading does not apply.
    assert answer_under("intrinsic", "left", "nan", "camera") is None
    assert answer_under("relative", "left", "nan", "camera") == "left"


@pytest.mark.skipif(not (RAW_DIR / file_name("A", "camera")).exists(), reason="FoREST not downloaded")
def test_matches_all_forest_answers():
    items = load_all()
    assert len(items) == 25464
    bad = [it.item_id for it in items if it.labeled_answers() != set(it.gold_answers)]
    assert not bad, bad[:5]
    # Clear items: the answer under the labeled frame equals the single gold answer.
    for it in items:
        if it.cue == "clear":
            assert it.frame in ("relative", "intrinsic")
            assert it.implied_frame(it.gold_answers[0]) in (it.frame, "indistinguishable")
