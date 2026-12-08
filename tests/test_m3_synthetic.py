"""M3: synthetic set labels and extraction position logic (no model or GPU needed)."""

from collections import Counter

import pytest

from leftofwhom.m3_probing import synthetic as S
from leftofwhom.m3_probing.extract import context_end_char, last_token_before, question_end_char

SEED = 595


@pytest.fixture(scope="module")
def items():
    return S.generate(SEED, phrasings_per_scene=2)


def _find(items, **kw):
    hits = [it for it in items if all(getattr(it, k) == v for k, v in kw.items())]
    assert hits, kw
    return hits[0]


def test_counts_and_ids(items):
    # 8 relata x 6 locata x 4 relations x 4 orientations x 2 perspectives = 1536 scenes x (1 + 2 + 2)
    # + 6 front-less relata x 6 locata x 4 relations = 144 scenes x (1 + 2)
    assert len(items) == 1536 * 5 + 144 * 3 == 8112
    assert len({it.item_id for it in items}) == len(items)


def test_deterministic():
    assert S.generate(SEED, 2) == S.generate(SEED, 2)
    assert S.generate(SEED, 2) != S.generate(SEED + 1, 2)


def test_scenes_are_minimal_pairs(items):
    by_scene = {}
    for it in items:
        by_scene.setdefault(it.scene_id, []).append(it)
    for scene in by_scene.values():
        front = scene[0].object_type == "with_intrinsic_front"
        assert Counter(it.cue_frame for it in scene) == (
            {"none": 1, "relative": 2, "intrinsic": 2} if front else {"none": 1, "relative": 2})
        # Same phrasing indices for both frames, and nothing but the cue differs.
        ks = {f: sorted(it.cue_phrasing for it in scene if it.cue_frame == f) for f in ("relative", "intrinsic")}
        if front:
            assert ks["relative"] == ks["intrinsic"]
        assert len({(it.relatum, it.locatum, it.relation, it.obj2_dir, it.perspective, it.question)
                    for it in scene}) == 1


def test_phrasings_balanced(items):
    c = Counter((it.cue_frame, it.cue_phrasing) for it in items
                if it.cue_frame != "none" and it.object_type == "with_intrinsic_front")
    assert set(c.values()) == {768}   # 1536 scenes x 2 of 4 phrasings, each used equally


def test_hand_examples(items):
    # Car facing the camera: intrinsic left/right is mirrored for the camera (as in M1's geometry test).
    it = _find(items, relatum="car", locatum="cup", relation="left", obj2_dir="front",
               perspective="camera", cue_frame="none")
    assert it.context == "A cup is to the left of a car. The car is facing toward the camera."
    assert it.question == "From the camera's perspective, where is the cup relative to the car?"
    assert (it.answer_if_relative, it.answer_if_intrinsic) == ("left", "right")
    assert it.gold_answers == ("left", "right") and it.frame == "ambiguous" and it.distinguishable
    assert it.implied_frame("right") == "intrinsic" and it.implied_frame("front") == "neither"

    it = _find(items, relatum="car", locatum="cup", relation="left", obj2_dir="front",
               perspective="relatum", cue_frame="intrinsic")
    assert it.gold_answers == ("left",) and it.frame == "intrinsic"

    # Car facing to the camera's left: its own front points to the camera's left.
    it = _find(items, relatum="car", relation="front", obj2_dir="left", perspective="camera",
               cue_frame="relative")
    assert (it.answer_if_relative, it.answer_if_intrinsic) == ("front", "left")
    assert it.gold_answers == ("front",)

    # Car facing away: left/right agree in both frames, so the answer cannot reveal the frame.
    it = _find(items, relatum="car", relation="left", obj2_dir="back", perspective="camera", cue_frame="none")
    assert not it.distinguishable and it.implied_frame("left") == "indistinguishable"


def test_cue_wording(items):
    it = _find(items, relatum="dog", locatum="umbrella", relation="back", obj2_dir="right",
               perspective="camera", cue_frame="intrinsic")
    assert it.context.startswith("An umbrella is behind a dog ")
    assert it.context.endswith(". The dog is facing to the camera's right.")
    assert S.INTRINSIC_CUES[it.cue_phrasing].format(r="dog") in it.context
    for x in items:
        cues = [c.format(r=x.relatum) for c in S.RELATIVE_CUES + S.INTRINSIC_CUES]
        present = [c for c in cues if c in x.context]
        assert len(present) == (0 if x.cue_frame == "none" else 1), x.item_id


def test_without_front(items):
    nf = [it for it in items if it.object_type == "without_intrinsic_front"]
    assert nf and all(it.answer_if_intrinsic is None and not it.distinguishable for it in nf)
    assert all(it.cue_frame in ("relative", "none") and it.perspective == "camera" for it in nf)
    assert all("facing" not in it.context for it in nf)
    assert all(it.frame == "relative" for it in nf)   # no cue, but only one reading exists


def test_labels_valid(items):
    for it in items:
        assert set(it.gold_answers) <= {"left", "right", "front", "back"}
        if it.cue_frame == "relative":
            assert it.gold_answers == (it.answer_if_relative,)
        if it.cue_frame == "intrinsic":
            assert it.gold_answers == (it.answer_if_intrinsic,)


def test_save_load_roundtrip(tmp_path, items):
    path = S.save(items[:50], tmp_path / "s.jsonl")
    assert S.load(path) == items[:50]


def test_context_end_position():
    ctx = "A cup is to the left of a car."
    prompt = "<|im_start|>user\nContext: " + ctx + "\nQuestion: where?\n<|im_end|>\nAnswer:"
    end = context_end_char(prompt, ctx)
    assert prompt[end - 1] == "." and prompt[end] == "\n"
    # Tokens: special (empty span), "...car", ".\n" merged across the boundary, "Question"
    offsets = [(0, 0), (10, end - 1), (end - 1, end + 1), (end + 1, end + 9)]
    assert last_token_before(offsets, end) == 2
    # Separate "." and "\n" tokens: the "." is the context's last token.
    offsets = [(0, 0), (10, end - 1), (end - 1, end), (end, end + 1)]
    assert last_token_before(offsets, end) == 2
    with pytest.raises(ValueError):
        context_end_char(prompt + "Context: " + ctx, ctx)


def test_question_end_position():
    from leftofwhom.m1_prompting import prompts as P
    from leftofwhom.m3_probing import extract as X

    it = S.generate(595, 2)[0]
    msg = X.user_message(it.context, it.question, it.relatum)
    prompt = "<|im_start|>user\n" + msg + "<|im_end|>\n<|im_start|>assistant\n" + P.ANSWER_PREFIX
    end = question_end_char(prompt, it.question)
    assert prompt[:end].endswith(it.question)
    assert prompt[end:].lstrip().startswith("The answer must be one of")   # the instruction comes after
    assert prompt.index(it.context) + len(it.context) < end                    # the question follows the context
    with pytest.raises(ValueError):
        question_end_char(prompt + "Question: " + it.question, it.question)
