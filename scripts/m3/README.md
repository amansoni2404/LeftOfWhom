# M3: synthetic set and linear probing (RQ3)

Where things live on Great Lakes:

| What | Where | Size |
|---|---|---|
| Repo, job logs (`logs/`) | `$HOME/LeftOfWhom` | small |
| Python venv | `$HOME/venvs/leftofwhom-m3` | ~6 GB |
| Model weights + HF token | `$SCRATCH_DIR/hf_cache` (personal scratch) | ~15 GB per model |
| Hidden states, probe outputs | `$SCRATCH_DIR/leftofwhom_m3` (personal scratch) | ~5-7 GB per model |

Only small results (`results/m3_*.csv`) and figures (`figures/m3_*`) go into git.

## 1. One-time setup and model downloads

**Before you start (in a browser):**
- Request access to the two gated models on huggingface.co:
  [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and
  [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3).
- Create a **read** token at https://huggingface.co/settings/tokens.

**On a Great Lakes login node:**

```bash
# a) repo in your home directory
cd ~ && git clone https://github.com/amansoni2404/LeftOfWhom.git && cd LeftOfWhom
git checkout <branch with the M3 scripts>

# b) find your values
my_accounts                 # Slurm account(s) you can charge
ls /scratch                 # find your personal scratch: /scratch/<acct>_root/<acct>/<uniqname>
module avail python         # pick a Python >= 3.10

# c) set them once in ~/.bashrc (then: source ~/.bashrc)
export ACCOUNT=<slurm_account>
export SCRATCH_DIR=/scratch/<acct>_root/<acct>/$USER
# export PY_MODULE=python/3.11.5    # only if the default in env.sh is not available

# d) job 1: venv + FoREST + Qwen (not gated, no token needed)
bash scripts/m3/slurm/setup.sh Qwen/Qwen2.5-7B-Instruct
```

Watch it:

```bash
squeue -u $USER                         # PD = waiting, R = running; gone = finished
tail -f logs/m3-setup-<jobid>.out       # Ctrl-C stops watching, not the job
```

When job 1 has finished (the log ends with `done at ...`):

```bash
# e) store your HF token in personal scratch (paste it; answer "n" to the git-credential question).
#    Call the venv's hf by full path: a stray ~/.local/bin/hf from another Python can shadow it.
source scripts/m3/slurm/env.sh
"$VENV/bin/hf" auth login
"$VENV/bin/hf" auth whoami          # prints your HF username
ls -l "$HF_HOME/token"              # token is stored in personal scratch

# f) job 2: the gated models (Qwen is already cached and is skipped quickly)
bash scripts/m3/slurm/setup.sh
```

**Check the result:** the log prints, for each model, `ok <model>`, its `commit` and its size. Send
the Llama and Mistral commits back so they can be pinned in `configs/m3_probing.yaml`. A
`FAILED ... GatedRepoError` line means access has not been approved yet: wait, then re-run step f.

**If a job fails with connection errors** (compute nodes cannot reach the internet), stop and report
the log; the fallback is downloading through a different route.

## 2. Synthetic set

`src/leftofwhom/m3_probing/synthetic.py` (tests: `tests/test_m3_synthetic.py`). 8,112 items:
1,536 scenes with a front-facing relatum (relatum x locatum x relation x orientation x question
perspective), each as a no-cue item + 2 relative-cue + 2 intrinsic-cue items (same phrasing indices,
so they are minimal pairs), and 144 scenes with a front-less relatum (no-cue + 2 relative-cue).
Labels come from M1's `answer_under` geometry. Generation is deterministic (seed in
`configs/shared.yaml`); to look at the items:

```bash
python scripts/m3/make_synthetic.py     # -> data/processed/m3/synthetic_v1.jsonl (+ composition summary)
```

## 3. Hidden-state extraction (GPU)

Smoke test first (64 items, ~5 min incl. model loading), then the full set (~15-20 min):

```bash
bash scripts/m3/slurm/submit_extract.sh --subset 64 --time 00:15:00 Qwen/Qwen2.5-7B-Instruct
tail -f logs/m3-extract-Qwen2.5-7B-Instruct-synthetic-n64-<jobid>.out

bash scripts/m3/slurm/submit_extract.sh Qwen/Qwen2.5-7B-Instruct
```

Re-running a finished run refuses to overwrite; add `--overwrite` to redo it. Output:

- `$M3_DATA/hidden/<model>/synthetic[_n64]/answer.npy`, `context_end.npy`: float16
  `[items, layers + 1, hidden]` (layer 0 = embeddings), `rows.csv` (labels + the model's answer),
  `meta.json` (written last; marks a complete run). About 3.4 GB per model for the full set.
- `results/m3_synthetic[_n64]_<model>.csv` (+ `.meta.json`): behaviour in the shared format.

The log ends with accuracy by cue and the frame the model's answers imply; check that the
`option-scoring fallbacks` count is 0 (otherwise some answer options are multi-token and were
scored with M1's slower path, which is still correct).

## 4. FoREST extraction (GPU)

Same extraction on FoREST, loaded with M1's loader and the committed scenario splits. Only train and
test: **dev is never touched** (M4 tunes steering on it). Probes train on `forest_train` and are
evaluated on `forest_test`.

```bash
bash scripts/m3/slurm/submit_extract.sh --dataset forest_test    # 3 jobs, 5,182 items each
bash scripts/m3/slurm/submit_extract.sh --dataset forest_train   # 3 jobs, 15,204 items each
```

Disk (both positions): Qwen ~2.2 GB (test) + ~6.3 GB (train); Llama and Mistral ~2.8 + ~8.2 GB each,
about 30 GB in total. The `forest_test` logs end with the item-level **agreement with M1's
`standard` predictions** (same prompt and scoring): it should be close to 1 for Qwen (same weights);
Llama/Mistral may differ slightly if their pinned commits differ from M1's.

## 5. Probing (CPU)

`src/leftofwhom/m3_probing/probe.py` (method, targets, controls) and `scripts/m3/probe.py` (runner).
Per layer and position: standardised L2 logistic regression; C picked by grouped inner CV on the
training items at the middle layer; balanced accuracy; Hewitt & Liang and shuffled-label controls
(3 seeds each); symbolic baseline (model's answer + setup, no hidden states).

| `--dataset` | What is fitted |
|---|---|
| `synthetic` | 5-fold CV grouped by scene, for `intended`, `implied_nocue`, `implied_all`; plus leave-one-value-out tests: unseen cue phrasing (`intended`), unseen question perspective and unseen orientation (all targets). A probe that only tracks "did the model echo the context's word" scores below 0.5 on the held-out perspective; one that tracks the frame stays high |
| `forest` | train on `forest_train`, test on `forest_test`; plus synthetic -> `forest_test` transfer if the synthetic extraction exists |

Quick check on three layers first, then all layers (needs the extraction finished for that model):

```bash
bash scripts/m3/slurm/submit_probe.sh --dataset synthetic --layers 0,14,28 --time 00:30:00 Qwen/Qwen2.5-7B-Instruct
bash scripts/m3/slurm/submit_probe.sh --dataset synthetic        # all models, all layers
bash scripts/m3/slurm/submit_probe.sh --dataset forest           # after the FoREST extractions
tail -f logs/m3-probe-<model>-<dataset>-<jobid>.out
```

Outputs: `results/m3_summary_probe_<dataset>_<model>.csv` (per target/scheme/position/layer: `acc`,
`acc_hewitt_liang`, `acc_shuffled`, `selectivity_*`, `acc_symbolic_baseline`),
`results/m3_probe_items_<dataset>_<model>.csv` (held-out per-item probe predictions at the best
layer), and in `$M3_DATA/probes/<model>/`: every fold (`<dataset>_folds.csv`) and the probe
directions for every layer (`<dataset>_directions_<target>_<position>.npz`: `W`, `b` in raw
hidden-state space, `diff_means`), for the comparison with M4.

## 6. Handing the directions to M4

`probe.py` leaves the directions in personal scratch. `export_directions.py` copies the three M4 needs
per model (FoREST `intended` and `implied_all` at the answer token; synthetic `intended`) into
`results/m3_directions/` (~1 MB each, `index.json` documents the layout):

```bash
source scripts/m3/slurm/env.sh && python scripts/m3/export_directions.py
git add -f results/m3_directions        # *.npz is gitignored; these files are small and meant to be shared
```

Layer numbering matches M4's `forest_train.npz`: row `i` is the output of decoder block `i` (the index
their steering hook uses); M3's probing files count the embeddings as layer 0, so `m3_layer = i + 1`.

## 7. Follow-up tests: question-end position and a C sweep

**Question-end position.** `answer` is determined by the answer token itself and `context_end` cannot see
the question. `question_end` is the last token of the question text: the perspective has been read, the
model has not started answering. If a probe there predicts the implied frame better than the prompt
alone (`acc_lookup_setup`, a table over cue frame, perspective, relation and orientation), the frame
choice is represented before the answer. The extraction adds only this position to the finished runs
(`rows.csv` and `results/` are not touched; the log reports how often the new pass reproduces the model's
earlier answers, which should be about 1):

```bash
bash scripts/m3/slurm/submit_extract.sh --add-position question_end --subset 64 --time 00:20:00 Qwen/Qwen2.5-7B-Instruct   # smoke test on synthetic_n64
bash scripts/m3/slurm/submit_extract.sh --add-position question_end                       # synthetic, all models
bash scripts/m3/slurm/submit_extract.sh --add-position question_end --dataset forest_test
bash scripts/m3/slurm/submit_extract.sh --add-position question_end --dataset forest_train
```

Then re-run the probes (all positions every source has; the other two positions reproduce the earlier
numbers): `submit_probe.sh --dataset synthetic`, and `--dataset forest` after the FoREST additions.
New summary columns: `acc_lookup_answer_setup`, `acc_lookup_setup`, `acc_lookup_setup_no_question`
(tables from the features, no hidden states).

**C sweep.** The probes use one C per task chosen at the middle layer. `--c-sweep` fits every C in the
grid at 8 evenly spaced layers (one control seed) and writes `results/m3_csweep_<dataset>_<model>.csv`:

```bash
bash scripts/m3/slurm/submit_probe.sh --dataset synthetic --c-sweep --time 02:00:00
bash scripts/m3/slurm/submit_probe.sh --dataset forest --c-sweep --time 02:00:00
```
