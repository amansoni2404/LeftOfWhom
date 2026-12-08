"""Layer-wise linear probes with control tasks (M3, RQ3).

Targets are binary (0 = relative, 1 = intrinsic) and always restricted to relata WITH an intrinsic
front: for front-less objects only the relative reading exists, so including them would let a probe
predict the frame from object type.

- intended:       the frame the context's cue names (synthetic cued items; FoREST clear items).
- implied_nocue:  the frame the model's own answer implies, on no-cue (ambiguous) items whose answer
                  reveals the frame and that the model answered in one of the two frames.
- implied_all:    the same, on every item whose answer reveals the frame (any cue).

Probe: StandardScaler + L2 logistic regression. For every (task, fold, position), C is chosen by
grouped inner cross-validation on the training items only, at a reference layer (the middle one),
then used at every layer and for the control tasks (same probe for real and control labels, as in
Hewitt & Liang 2019). Metric: balanced accuracy, so chance is 0.5 even when answers are unbalanced.

Controls (selectivity = real accuracy - control accuracy):
- hewitt_liang: each surface type (relatum, locatum, relation) gets a random label (P(1) = the real
                label rate), the same for all its items. Types recur between train and test, so a
                probe can score only by memorising type -> label from the representation.
- shuffled:     the real labels permuted across items; nothing consistent to learn (chance floor).

Schemes (synthetic): scene_cv (5 folds grouped by scene) and leave-one-value-out generalisation
tests, see HELDOUT_SCHEMES: unseen cue phrasing, unseen question perspective, unseen orientation.

Baselines without hidden states (all balanced accuracy on the same test items):
- symbolic (linear): logistic regression on one-hot (model's answer, relation, orientation, question
  perspective). The implied frame is a deterministic but NON-linear function of these, so this is a
  linear baseline matched to the linear probe, not a ceiling.
- lookup baselines: the best a table can do from a set of features (majority training label per joint
  value of the features; unseen combinations get the overall majority). `answer_setup` (the four
  symbolic features) is close to 1 on the synthetic set because it contains the label's definition.
  `setup` (cue frame, question perspective, relation, orientation: everything except the model's
  answer) is what is knowable BEFORE the model answers; a probe at question_end that beats it carries
  information about the model's frame choice beyond the prompt. `setup_no_question` drops the
  perspective, the part of the setup that context_end cannot see.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

FRAMES = ("relative", "intrinsic")  # label 0, 1
TARGETS = ("intended", "implied_nocue", "implied_all")
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
SYMBOLIC_FEATURES = ("prediction", "relation", "obj2_dir", "perspective")
LOOKUP_FEATURES = {
    "answer_setup": SYMBOLIC_FEATURES,
    "setup": ("frame", "perspective", "relation", "obj2_dir"),            # `frame` = the cue's frame
    "setup_no_question": ("frame", "relation", "obj2_dir"),
}
CONTROLS = ("hewitt_liang", "shuffled")


# ----------------------------------------------------------------------------- labels and groups
def eligible(rows: list[dict], target: str) -> np.ndarray:
    """Boolean mask of rows that belong to `target`'s probing set."""
    front = np.array([r["object_type"] == "with_intrinsic_front" for r in rows], dtype=bool)
    if target == "intended":
        return front & np.array([r["frame"] in FRAMES for r in rows], dtype=bool)
    reveal = np.array([str(r["distinguishable"]) == "1" and r["implied_frame"] in FRAMES for r in rows],
                      dtype=bool)
    if target == "implied_all":
        return front & reveal
    if target == "implied_nocue":
        return front & reveal & np.array([r["frame"] == "ambiguous" for r in rows], dtype=bool)
    raise ValueError(f"unknown target {target!r}")


def labels(rows: list[dict], target: str) -> np.ndarray:
    """0/1 label per row (-1 where the target does not apply)."""
    key = "frame" if target == "intended" else "implied_frame"
    return np.array([FRAMES.index(r[key]) if r[key] in FRAMES else -1 for r in rows])


def surface_types(rows: list[dict]) -> np.ndarray:
    return np.array([f"{r['relatum']}|{r['locatum']}|{r['relation']}" for r in rows])


def group_kfold(groups: np.ndarray, k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """k folds over positions 0..len(groups)-1; all items of a group land in the same fold."""
    uniq = np.unique(groups)
    np.random.default_rng(seed).shuffle(uniq)
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def hewitt_liang_labels(types: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    uniq = np.unique(types)
    lab = (rng.random(len(uniq)) < float(np.mean(y))).astype(int)
    if lab.min() == lab.max():  # all types got the same label: force both classes
        lab[rng.integers(len(lab))] ^= 1
    m = dict(zip(uniq, lab))
    return np.array([m[t] for t in types])


def shuffled_labels(y: np.ndarray, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(y)


# ----------------------------------------------------------------------------- probe
def make_probe(C: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))


def fit(X: np.ndarray, y: np.ndarray, C: float):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ConvergenceWarning at large C is expected; the fit is still scored
        return make_probe(C).fit(X, y)


def score(model, X: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import balanced_accuracy_score

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # single-class test folds warn
        return float(balanced_accuracy_score(y, model.predict(X)))


def select_C(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int,
             grid: tuple[float, ...] = C_GRID, k: int = 3) -> float:
    """C with the best grouped inner-CV balanced accuracy (ties -> the smaller, more regularised C)."""
    folds = [(tr, te) for tr, te in group_kfold(groups, k, seed) if len(np.unique(y[tr])) == 2]
    best, best_acc = grid[0], -1.0
    for C in grid:
        acc = float(np.mean([score(fit(X[tr], y[tr], C), X[te], y[te]) for tr, te in folds])) if folds else -1.0
        if acc > best_acc + 1e-9:
            best, best_acc = C, acc
    return best


def raw_direction(model) -> tuple[np.ndarray, float]:
    """Probe weights and bias in raw hidden-state space (undoing the standardisation)."""
    scaler, lr = model[0], model[-1]
    w = lr.coef_[0] / scaler.scale_
    return w, float(lr.intercept_[0] - np.dot(w, scaler.mean_))


# ----------------------------------------------------------------------------- tasks
@dataclass
class Task:
    """One probe fit: train on `train` rows of src_train, evaluate on `test` rows of src_test.

    scheme: scene_cv | heldout_phrasing | train_test | transfer | full (fit on everything, for the
    saved direction; no test set).
    """

    target: str
    scheme: str
    fold: int
    src_train: str
    src_test: str | None
    train: np.ndarray
    test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    groups_train: np.ndarray
    types_train: np.ndarray
    types_test: np.ndarray
    held_out: str = ""     # value held out in this fold (heldout_* schemes), e.g. "relatum"

    def control_labels(self, kind: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Control labels for train and test, drawn jointly so a type keeps one label across both."""
        y = np.concatenate([self.y_train, self.y_test])
        t = np.concatenate([self.types_train, self.types_test])
        lab = hewitt_liang_labels(t, y, seed) if kind == "hewitt_liang" else shuffled_labels(y, seed)
        return lab[: len(self.y_train)], lab[len(self.y_train):]


def _prep(rows: list[dict], target: str):
    idx = np.where(eligible(rows, target))[0]
    return (idx, labels(rows, target)[idx], np.array([r["scene_id"] for r in rows])[idx],
            surface_types(rows)[idx])


# Leave-one-value-out schemes on the synthetic set: (scheme, row column, targets it applies to).
# - heldout_phrasing:    unseen cue wording (the intended frame is the only target that has a cue).
# - heldout_perspective: train on camera-perspective questions, test on relatum-perspective ones and
#   vice versa. Echoing the context's word is the relative answer for camera questions but the
#   intrinsic answer for relatum questions, so a probe that learned "echo vs not" scores BELOW 0.5 on
#   the held-out perspective, while one that learned the frame stays high.
# - heldout_orientation: the answer word -> frame mapping changes with the relatum's orientation, so
#   a probe that only reads the answer word does not transfer to an unseen orientation.
HELDOUT_SCHEMES = (
    ("heldout_phrasing", "cue_phrasing", ("intended",)),
    ("heldout_perspective", "perspective", TARGETS),
    ("heldout_orientation", "obj2_dir", TARGETS),
)


def build_tasks(sources: dict[str, list[dict]], dataset: str, seed: int, k: int = 5) -> list[Task]:
    """All probe fits for one model.

    dataset == "synthetic": 5-fold CV grouped by scene for every target, plus the leave-one-value-out
        schemes in HELDOUT_SCHEMES.
    dataset == "forest": train on forest_train, test on forest_test; plus synthetic -> forest_test
        transfer when the synthetic extraction is available.
    """
    tasks: list[Task] = []
    empty = np.array([], dtype=int)
    for target in TARGETS:
        if dataset == "synthetic":
            rows = sources["synthetic"]
            idx, y, g, t = _prep(rows, target)
            for f, (tr, te) in enumerate(group_kfold(g, k, seed)):
                tasks.append(Task(target, "scene_cv", f, "synthetic", "synthetic",
                                  idx[tr], idx[te], y[tr], y[te], g[tr], t[tr], t[te]))
            for scheme, col, targets in HELDOUT_SCHEMES:
                if target not in targets:
                    continue
                vals = np.array([str(rows[i][col]) for i in idx])
                for f, v in enumerate(sorted(set(vals.tolist()))):
                    tr, te = vals != v, vals == v
                    tasks.append(Task(target, scheme, f, "synthetic", "synthetic",
                                      idx[tr], idx[te], y[tr], y[te], g[tr], t[tr], t[te], held_out=v))
            tasks.append(Task(target, "full", 0, "synthetic", None, idx, empty, y, y[:0], g, t, t[:0]))
        elif dataset == "forest":
            a = _prep(sources["forest_train"], target)
            b = _prep(sources["forest_test"], target)
            tasks.append(Task(target, "train_test", 0, "forest_train", "forest_test",
                              a[0], b[0], a[1], b[1], a[2], a[3], b[3]))
            if "synthetic" in sources:
                s = _prep(sources["synthetic"], target)
                tasks.append(Task(target, "transfer", 0, "synthetic", "forest_test",
                                  s[0], b[0], s[1], b[1], s[2], s[3], b[3]))
            tasks.append(Task(target, "full", 0, "forest_train", None, a[0], empty, a[1], a[1][:0],
                              a[2], a[3], a[3][:0]))
        else:
            raise ValueError(f"dataset must be synthetic or forest, got {dataset!r}")
    return [t for t in tasks if len(np.unique(t.y_train)) == 2]


def evaluate(task: Task, Xtr: np.ndarray, Xte: np.ndarray, C: float, control_seeds: int):
    """Real probe + controls on one task at one layer.

    Returns ([(control, seed, balanced_accuracy)], P(intrinsic) of the real probe on the test items).
    """
    model = fit(Xtr, task.y_train, C)
    out = [("none", -1, score(model, Xte, task.y_test))]
    p = model.predict_proba(Xte)[:, 1]
    for kind in CONTROLS:
        for s in range(control_seeds):
            ytr, yte = task.control_labels(kind, s)
            if len(np.unique(ytr)) == 2:
                out.append((kind, s, score(fit(Xtr, ytr, C), Xte, yte)))
    return out, p


def symbolic_baseline(task: Task, rows_train: list[dict], rows_test: list[dict]) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    def feats(rows, idx):
        return np.array([[rows[i][c] for c in SYMBOLIC_FEATURES] for i in idx], dtype=object)

    enc = OneHotEncoder(handle_unknown="ignore").fit(feats(rows_train, task.train))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegression(C=1.0, max_iter=1000).fit(enc.transform(feats(rows_train, task.train)), task.y_train)
    return score(m, enc.transform(feats(rows_test, task.test)), task.y_test)


def lookup_baseline(task: Task, rows_train: list[dict], rows_test: list[dict], features: tuple[str, ...]) -> float:
    """Balanced accuracy of a lookup table over the joint value of `features` (no hidden states)."""
    from collections import defaultdict

    from sklearn.metrics import balanced_accuracy_score

    def key(r):
        return tuple(str(r[c]) for c in features)

    cells = defaultdict(list)
    for i, y in zip(task.train, task.y_train):
        cells[key(rows_train[i])].append(y)
    prior = int(np.mean(task.y_train) >= 0.5)
    table = {k: int(np.mean(v) >= 0.5) for k, v in cells.items()}
    pred = [table.get(key(rows_test[i]), prior) for i in task.test]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(balanced_accuracy_score(task.y_test, pred))
