"""M3: probe targets, folds, controls, and an end-to-end check with a planted signal."""

import random

import numpy as np
import pytest

from leftofwhom.m3_probing import probe as PR
from leftofwhom.m3_probing import synthetic as S

pytest.importorskip("sklearn")


def fake_rows(seed=0):
    """Synthetic items as extract.py would write them, with a fake model answering at random."""
    rng = random.Random(seed)
    rows = []
    for it in S.generate(595, 2):
        options = [a for a in (it.answer_if_relative, it.answer_if_intrinsic) if a] + ["front"]
        pred = rng.choice(options)
        rows.append(dict(item_id=it.item_id, frame=it.frame, object_type=it.object_type,
                         prediction=pred, implied_frame=it.implied_frame(pred),
                         distinguishable=str(int(it.distinguishable)), scene_id=it.scene_id,
                         relatum=it.relatum, locatum=it.locatum, relation=it.relation,
                         obj2_dir=it.obj2_dir, perspective=it.perspective, cue_phrasing=str(it.cue_phrasing)))
    return rows


@pytest.fixture(scope="module")
def rows():
    return fake_rows()


def test_targets(rows):
    m = PR.eligible(rows, "intended")
    assert m.sum() == 6144   # cued items with a front-facing relatum
    assert all(rows[i]["object_type"] == "with_intrinsic_front" for i in np.where(m)[0])
    y = PR.labels(rows, "intended")[m]
    assert set(y) == {0, 1} and y.mean() == 0.5
    nocue = PR.eligible(rows, "implied_nocue")
    assert all(rows[i]["frame"] == "ambiguous" and rows[i]["distinguishable"] == "1" for i in np.where(nocue)[0])
    assert (nocue <= PR.eligible(rows, "implied_all")).all()
    assert set(PR.labels(rows, "implied_all")[PR.eligible(rows, "implied_all")]) == {0, 1}


def test_group_kfold_keeps_groups_together():
    groups = np.repeat(np.arange(40), 3)
    folds = PR.group_kfold(groups, 5, seed=1)
    tests = np.concatenate([te for _, te in folds])
    assert sorted(tests) == list(range(len(groups)))
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])


def test_controls():
    types = np.array(["a", "a", "b", "b", "c", "c", "d", "d"] * 10)
    y = np.array([0, 1] * 40)
    hl = PR.hewitt_liang_labels(types, y, seed=3)
    for t in set(types):
        assert len(set(hl[types == t])) == 1          # one label per type
    assert set(hl) == {0, 1}
    sh = PR.shuffled_labels(y, seed=3)
    assert sorted(sh) == sorted(y) and (sh != y).any()


def test_tasks(rows):
    tasks = PR.build_tasks({"synthetic": rows}, "synthetic", seed=595)
    schemes = {(t.target, t.scheme) for t in tasks}
    assert ("intended", "heldout_phrasing") in schemes and ("implied_nocue", "scene_cv") in schemes
    for t in tasks:
        if t.scheme == "scene_cv":
            assert not set(np.array([rows[i]["scene_id"] for i in t.train])) & \
                set(np.array([rows[i]["scene_id"] for i in t.test]))
        if t.scheme == "heldout_phrasing":
            assert {rows[i]["cue_phrasing"] for i in t.test} == {str(t.fold)} == {t.held_out}
            assert str(t.fold) not in {rows[i]["cue_phrasing"] for i in t.train}
        for scheme, col in (("heldout_perspective", "perspective"), ("heldout_orientation", "obj2_dir")):
            if t.scheme == scheme:
                assert {rows[i][col] for i in t.test} == {t.held_out}
                assert t.held_out not in {rows[i][col] for i in t.train}
    count = lambda target, scheme: sum(t.target == target and t.scheme == scheme for t in tasks)  # noqa: E731
    for target in PR.TARGETS:
        assert count(target, "heldout_perspective") == 2 and count(target, "heldout_orientation") == 4
    assert count("intended", "heldout_phrasing") == 4 and count("implied_all", "heldout_phrasing") == 0


def test_heldout_perspective_separates_echo_from_frame(rows):
    """A probe that reads 'did the model repeat the context's word' flips below chance on the unseen
    perspective; a probe that reads the implied frame itself transfers."""
    rng = np.random.default_rng(1)
    implied = PR.labels(rows, "implied_all")
    echo = np.array([r["prediction"] == r["relation"] for r in rows])
    X_echo = rng.normal(size=(len(rows), 8)).astype(np.float32)
    X_echo[:, 0] += 3.0 * echo
    X_frame = rng.normal(size=(len(rows), 8)).astype(np.float32)
    X_frame[:, 0] += 3.0 * (implied == 1)
    task = next(t for t in PR.build_tasks({"synthetic": rows}, "synthetic", 595)
                if t.target == "implied_all" and t.scheme == "heldout_perspective" and t.held_out == "relatum")
    acc_echo = PR.score(PR.fit(X_echo[task.train], task.y_train, 1.0), X_echo[task.test], task.y_test)
    acc_frame = PR.score(PR.fit(X_frame[task.train], task.y_train, 1.0), X_frame[task.test], task.y_test)
    assert acc_echo < 0.2 and acc_frame > 0.9


def test_planted_signal(rows):
    """Layer 1 encodes the intended frame on one axis, layer 0 is noise: the probe must find it, and the
    controls must stay near chance (the features carry no type information)."""
    rng = np.random.default_rng(0)
    y_all = PR.labels(rows, "intended")
    X0 = rng.normal(size=(len(rows), 16)).astype(np.float32)
    X1 = X0.copy()
    X1[:, 0] += 3.0 * (y_all == 1)
    task = next(t for t in PR.build_tasks({"synthetic": rows}, "synthetic", 595)
                if t.target == "intended" and t.scheme == "scene_cv")
    C = PR.select_C(X1[task.train], task.y_train, task.groups_train, seed=0)
    res1, p = PR.evaluate(task, X1[task.train], X1[task.test], C, control_seeds=2)
    res0, _ = PR.evaluate(task, X0[task.train], X0[task.test], C, control_seeds=2)
    real1 = res1[0][2]
    assert real1 > 0.9 and abs(res0[0][2] - 0.5) < 0.1
    assert all(abs(acc - 0.5) < 0.1 for kind, _, acc in res1[1:])
    assert p.shape == (len(task.test),)

    model = PR.fit(X1[task.train], task.y_train, C)
    w, b = PR.raw_direction(model)
    assert np.argmax(np.abs(w)) == 0
    raw_logit = X1[task.test] @ w + b
    assert np.allclose(raw_logit, model.decision_function(X1[task.test]), atol=1e-3)


def test_symbolic_baseline_reads_answer(rows):
    """The implied frame is determined by (answer, relation, orientation, perspective); a linear model
    on one-hot features recovers much of it but not all (it is an interaction)."""
    task = next(t for t in PR.build_tasks({"synthetic": rows}, "synthetic", 595)
                if t.target == "implied_all" and t.scheme == "scene_cv")
    acc = PR.symbolic_baseline(task, rows, rows)
    assert 0.5 < acc <= 1.0


def test_lookup_baselines(rows):
    """The implied frame is a function of (answer, relation, orientation, perspective), so a lookup table
    on those recovers it almost perfectly; the setup alone cannot (the fake model answers at random)."""
    task = next(t for t in PR.build_tasks({"synthetic": rows}, "synthetic", 595)
                if t.target == "implied_all" and t.scheme == "scene_cv")
    full = PR.lookup_baseline(task, rows, rows, PR.LOOKUP_FEATURES["answer_setup"])
    setup = PR.lookup_baseline(task, rows, rows, PR.LOOKUP_FEATURES["setup"])
    assert full > 0.99 and setup < 0.6
    # an unseen combination falls back to the majority label, i.e. chance on balanced accuracy
    held = next(t for t in PR.build_tasks({"synthetic": rows}, "synthetic", 595)
                if t.target == "implied_all" and t.scheme == "heldout_perspective")
    assert abs(PR.lookup_baseline(held, rows, rows, PR.LOOKUP_FEATURES["setup"]) - 0.5) < 1e-9
