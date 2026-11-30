# M1: FoREST behavior and prompting

## What the pipeline does

- **Data:** FoREST QA files (A-split = ambiguous context, C-split = clear context; questions asked from
  the camera's or the relatum's perspective). 25,464 items. Splits are by scenario
  (`scripts/m1/make_forest_splits.py`).
- **Answer:** forced choice over `left/right/front/back` by log-prob after `Answer:` (or after the model's
  own reasoning + `Final answer:` for chain-of-thought and viewpoint-first). No free-text parsing.
- **Frame implied by an answer:** for each item we compute the correct answer under a relative and under
  an intrinsic reading of the context (`forest.answer_under`, checked against all 25,464 FoREST answers in
  `tests/test_forest_geometry.py`). An answer then implies `relative`, `intrinsic`, `indistinguishable`
  (both readings give the same answer) or `neither`.
- **Tables** (`scripts/m1/analyze.py`): accuracy with bootstrap CIs; default frame on ambiguous items;
  intended vs implied frame on clear items.

## Great Lakes

1. Edit `ACCOUNT`, `SCRATCH_DIR`, `PY_MODULE` in `scripts/m1/slurm/env.sh`.
2. On a login node, from the repo root:
   ```bash
   bash scripts/m1/slurm/setup_env.sh Qwen/Qwen2.5-7B-Instruct      # add more model ids
   ```
   For gated models (Llama), request access on huggingface.co first, then `hf auth login`.
3. Create the splits once (team-agreed seed), commit them:
   ```bash
   source scripts/m1/slurm/env.sh
   python scripts/m1/make_forest_splits.py --seed <seed>
   ```
4. Smoke test, then full runs:
   ```bash
   bash scripts/m1/slurm/submit.sh --split dev --subset 50 --variants standard --time 00:30:00 Qwen/Qwen2.5-7B-Instruct
   bash scripts/m1/slurm/submit.sh --split test Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B-Instruct
   squeue -u $USER ; tail -f logs/m1-*.out
   ```
5. `python scripts/m1/analyze.py --split test` and commit `results/m1_*`.

## Analysis and figures (any machine with the results pulled)

```bash
python scripts/m1/deep_analysis.py   # results/m1_analysis*.{csv,md}, results/m1_error_examples.md
python scripts/m1/figures.py         # figures/m1_fig_*.{pdf,png}
```

- CIs resample whole FoREST scenarios (items from one scene are correlated).
- Prompt comparisons are paired on the same items: cluster-bootstrap CI of the difference plus an
  exact McNemar test, Holm-corrected over the 9 model x comparison tests.
- *Echo* = the answer repeats the context's relation word. On ambiguous items the echo answer is always
  accepted, so ambiguous-item accuracy and "default frame" partly measure echoing; the clear-item
  split by whether a viewpoint conversion is needed separates the two.
- Viewpoint-first: `stated_matches_question` checks whether the declared perspective just restates the
  question's perspective rather than identifying the context's frame.
