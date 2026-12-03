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
# e) store your HF token in personal scratch (paste it; answer "n" to the git-credential question)
source scripts/m3/slurm/env.sh
hf auth login

# f) job 2: the gated models (Qwen is already cached and is skipped quickly)
bash scripts/m3/slurm/setup.sh
```

**Check the result:** the log prints, for each model, `ok <model>`, its `commit` and its size. Send
the Llama and Mistral commits back so they can be pinned in `configs/m3_probing.yaml`. A
`FAILED ... GatedRepoError` line means access has not been approved yet: wait, then re-run step f.

**If a job fails with connection errors** (compute nodes cannot reach the internet), stop and report
the log; the fallback is downloading through a different route.
