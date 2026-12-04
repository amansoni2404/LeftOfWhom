#!/bin/bash
if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

export SLURM_ACCOUNT="${SLURM_ACCOUNT:-}"
export PY_MODULE="${PY_MODULE:-python/3.11.5}"
export GPU_PARTITION="${GPU_PARTITION:-spgpu}"
export CPU_PARTITION="${CPU_PARTITION:-standard}"

export VENV="${VENV:-$HOME/venvs/leftofwhom-m4}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
export M4_DATA="${M4_DATA:-$HOME/leftofwhom_m4}"
export TOKENIZERS_PARALLELISM=false

module load "$PY_MODULE"
if [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
fi
