# M4: Activation steering and side effects

## Setup

Copy `.env.example` to `.env` and fill in `SLURM_ACCOUNT` (and optionally `HF_TOKEN`). `.env` is ignored by git. All paths default to `$HOME` (`$HOME/venvs/leftofwhom-m4`, `$HOME/hf_cache`, `$HOME/leftofwhom_m4`).

On Great Lakes:

```bash
bash scripts/m4/slurm/setup_env.sh
```

## Steps 1-3

```bash
python scripts/m4/build_side_effects.py
python scripts/m4/extract_directions.py
python scripts/m4/sweep_dev.py
```

Or on Slurm:

```bash
bash scripts/m4/slurm/submit_steps1_3.sh
```
