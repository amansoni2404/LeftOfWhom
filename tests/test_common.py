import pytest

from leftofwhom.common.results import REQUIRED_COLUMNS, read_results, results_path, write_results
from leftofwhom.m1_prompting.metrics import accuracy_by, confusion_matrix


def _row(i, frame="relative", pred="a", gold="a"):
    return dict(model="m", item_id=str(i), frame=frame, object_type="with_intrinsic_front",
                prediction=pred, gold=gold)


def test_roundtrip(tmp_path):
    path = write_results([_row(1), {**_row(2), "seed": 0}], tmp_path / "x.csv")
    rows = read_results(path)
    assert list(rows[0])[:6] == list(REQUIRED_COLUMNS)
    assert rows[1]["seed"] == "0"


def test_missing_column_rejected(tmp_path):
    bad = _row(1)
    del bad["gold"]
    with pytest.raises(ValueError):
        write_results([bad], tmp_path / "x.csv")


def test_results_path():
    assert results_path("m1", "zero_shot", "org/Model 7B").name == "m1_zero_shot_org-Model-7B.csv"
    with pytest.raises(ValueError):
        results_path("m5", "x", "y")


def test_metrics():
    rows = [_row(1), _row(2, pred="b"), _row(3, frame="intrinsic")]
    acc = accuracy_by(rows, "frame")
    assert acc[("relative",)] == (0.5, 2)
    assert acc[("intrinsic",)] == (1.0, 1)
    cm = confusion_matrix([{**r, "implied_frame": "relative"} for r in rows])
    assert cm[("intrinsic", "relative")] == 1
