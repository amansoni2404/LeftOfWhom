# M4: Activation steering and side effects

## Setup

Copy `.env.example` to `.env` and fill in `SLURM_ACCOUNT` (and `HF_TOKEN` for gated Llama/Mistral models). `.env` is ignored by git. All paths default to `$HOME` (`$HOME/venvs/leftofwhom-m4`, `$HOME/hf_cache`, `$HOME/leftofwhom_m4`).

On Great Lakes:

```bash
bash scripts/m4/slurm/setup_env.sh
```

To download gated models after adding `HF_TOKEN` to `.env`:

```bash
bash scripts/m4/slurm/download_models.sh meta-llama/Llama-3.1-8B-Instruct mistralai/Mistral-7B-Instruct-v0.3
```

## Steps 1-3

```bash
bash scripts/m4/slurm/submit_steps1_3.sh
```

Use colon-separated lists when overriding `--layers` or `--alphas` through `sbatch --export`, for example `LAYERS="18:20"` and `ALPHAS="3.0:4.0:5.0:6.0:8.0"`.

## Step 4

```bash
LAYER=20 ALPHA=5.0 sbatch --account="$SLURM_ACCOUNT" --export=ALL scripts/m4/slurm/run_test.sbatch
```

## Step 5 (M3 cross-check) and Llama / Mistral

```bash
sbatch --account=cse595f26_class --export=ALL scripts/m4/slurm/run_m3_cross.sbatch
bash scripts/m4/slurm/submit_model.sh meta-llama/Llama-3.1-8B-Instruct
bash scripts/m4/slurm/submit_model.sh mistralai/Mistral-7B-Instruct-v0.3
```
