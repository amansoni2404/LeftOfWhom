"""M2 metrics on simulated answerers whose behaviour is known."""

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from leftofwhom.m2_vlm.comfort import RELATIONS, shift
from leftofwhom.m2_vlm.metrics import FLAT_EPS, auc, curve_table, scene_bootstrap

ANGLES = np.arange(-180, 180, 10)


def simulate(follow, noise=0.0):
    """Question asks about the camera; the answerer judges from `follow` (or answers a constant)."""
    rng, rows = np.random.default_rng(0), []
    for ds, facing in (("car_left", "left"), ("car_right", "right")):
        for rel in RELATIONS:
            for a in ANGLES:
                p = 0.9 if follow == "constant" else (np.cos(np.radians(a + shift(follow, rel, facing))) + 1) / 2
                rows.append(dict(model="sim", scene=f"{ds}/x", dataset=ds, relation=rel, facing=facing, viewpoint="camera",
                                 angle=a, p_yes=p + noise * rng.normal()))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("follow", ["camera", "addressee", "reference"])
def test_implied_frame_recovered(follow):
    c = curve_table(simulate(follow, 0.1), ["model"])
    assert len(c) == 8 and c.distinguishable.sum() == 4
    d = c[c.distinguishable]
    assert (d.implied == follow).all()


def test_constant_answerer_has_no_frame():
    c = curve_table(simulate("constant"), ["model"])
    assert (c.implied == "none").all()


def test_flat_eps_is_error_of_constant_half():
    assert np.isclose(np.sqrt(np.mean(((np.cos(np.radians(ANGLES)) + 1) / 2 - 0.5) ** 2)), FLAT_EPS)


def test_auc_and_bootstrap():
    assert auc(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0])) == 1.0
    assert auc(np.array([0.5, 0.5]), np.array([1, 0])) == 0.5
    df = pd.DataFrame({"scene": ["a", "a", "b", "b"], "v": [1, 1, 0, 0]})
    m, lo, hi = scene_bootstrap(df, "v")
    assert m == 0.5 and lo == 0.0 and hi == 1.0
