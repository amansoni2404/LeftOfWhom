# M2: VLMs on COMFORT

## Design

- **Data:** COMFORT renders (HF `b1e5bcc`): a target object at 36 positions around a reference object.
  `ball` scenes: reference without a front. `car` scenes: 10 reference objects with a front, facing left or right,
  plus a woman (the addressee) at the image's left. 12,960 questions: "From the X's viewpoint, is the A to the left
  of the B?" with X = camera, woman, the object, or no viewpoint stated.
- **Splits:** by reference object, seed 595: dev 3 objects, test 12 (10,368 questions). Nothing is trained; dev is for prompt checks.
- **Labels:** COMFORT's: the relation holds when cos(angle + shift) > 0. Mapped to the shared labels: camera and woman ->
  `relative`, object -> `intrinsic`, no viewpoint on scenes with a front -> `ambiguous`. The exact viewpoint is in the
  `viewpoint` column. **COMFORT has no absolute frame.** On ambiguous items `gold` lists every answer some reading gives.
- **Modes:** `image` = render + question. `text_only` = no image, but a compass description of the same scene ("The camera
  is south of the car and looks north. The car faces west. ..."). It never says left/right/front/back, so no frame gets its
  answer for free. `text_camera` = no image, but the scene as the camera sees it ("mostly toward the left side of the picture
  and slightly closer to the camera"). `blind` = question alone: the answer prior, a floor for the others.
- **Changes after the dev check (Dec 4, before any test output was read):** `text_camera` added, because an image shows the
  camera's view directly while the compass text does not, and Qwen got only 61% of camera questions from the compass text;
  token limit 256 -> 512, because 19% of Qwen's text_only chain-of-thought outputs were cut off. Prompt wording unchanged.
- **After the test run:** the `lowest` column says `none` when no frame fits better than a flat answer (the cut-off already
  used for `implied`), instead of naming a frame for flat curves. No other number changed.
- **Answer:** P(yes) vs P(no) after `Answer:` (or after the model's own reasoning + `Final answer:`), as in COMFORT.
- **Models:** Qwen2.5-VL-7B-Instruct and LLaVA-1.5-7B, pinned commits in `configs/m2_vlm.yaml`, bfloat16, greedy.

## Run (CSE cluster, csegpu1/2)

```bash
python -c "from leftofwhom.m2_vlm.comfort import download; download()"   # COMFORT -> data/raw/comfort
bash scripts/m2/slurm/submit.sh     # dev check + full test for both VLMs; resubmitting resumes
bash scripts/m2/slurm/collect.sh    # copy finished results back into results/
python scripts/m2/analyze.py        # results/m2_analysis.md + tables
python scripts/m2/figures.py        # figures/m2_fig_*
python scripts/m2/error_examples.py # results/m2_error_examples.md (random sample of wrong answers)
```

The GPU nodes cannot see Turbo, and home is nearly full, so `submit.sh` copies the code to `~/leftofwhom-m2/repo` and the
job downloads model weights to the node's `/tmp` (deleted when a model finishes).
`data/splits/comfort_*.txt` was made once by `make_comfort_splits.py`; do not regenerate.
