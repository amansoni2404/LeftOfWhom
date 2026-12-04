"""Random wrong viewpoint-first answers on items where the asked viewpoint and the camera disagree.

Writes results/m2_error_examples.md. Sampled with the shared seed, not hand-picked.
"""
from __future__ import annotations

import glob

import pandas as pd

from leftofwhom.common.config import REPO_ROOT

SEED, N = 595, 5
out = ["# M2 error examples (Qwen2.5-VL-7B, image, viewpoint-first, test split)", "",
       f"Random sample (seed {SEED}), {N} per viewpoint, from wrong answers on items whose gold differs from the",
       "camera's answer. Angle 0 = the position where the relation holds best for the camera. Images: `data/raw/comfort`.", ""]
f = glob.glob(str(REPO_ROOT / "results/m2_comfort_image_viewpoint_first_test_Qwen*.csv"))[0]
d = pd.read_csv(f)
d = d[(d.dataset != "ball") & d.viewpoint.isin(["addressee", "reference"])]
d = d[d.gold != d.answer_camera]
wrong = d[d.correct == 0]
out += [f"{len(wrong)} of {len(d)} such items are wrong.", ""]
for v in ("addressee", "reference"):
    for r in wrong[wrong.viewpoint == v].sample(N, random_state=SEED).itertuples():
        out += [f"## {r.item_id}", "", f"gold {r.gold}, predicted {r.prediction}, P(yes) {r.p_yes:.3f}, angle {r.angle}", "",
                *[f"> {line}" for line in str(r.raw_output).strip().splitlines()], ""]
(REPO_ROOT / "results/m2_error_examples.md").write_text("\n".join(out))
print("wrote results/m2_error_examples.md")
