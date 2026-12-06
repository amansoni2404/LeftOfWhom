#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
source scripts/m4/slurm/env.sh

if [ -z "$SLURM_ACCOUNT" ]; then
  echo "Set SLURM_ACCOUNT in .env first." >&2
  exit 1
fi

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/m4/slurm/submit_model.sh <hf-model-id>" >&2
  exit 1
fi

mkdir -p logs
export MODEL="$1"

DIR_JOB=$(sbatch --parsable \
  --account="$SLURM_ACCOUNT" \
  --partition="$GPU_PARTITION" \
  --export=ALL \
  scripts/m4/slurm/run_directions.sbatch)

SWEEP_UNI=$(STEERING_MODE=uniform sbatch --parsable \
  --account="$SLURM_ACCOUNT" \
  --partition="$GPU_PARTITION" \
  --dependency=afterok:"$DIR_JOB" \
  --export=ALL \
  scripts/m4/slurm/run_sweep.sbatch)

SWEEP_TGT=$(STEERING_MODE=targeted sbatch --parsable \
  --account="$SLURM_ACCOUNT" \
  --partition="$GPU_PARTITION" \
  --dependency=afterok:"$DIR_JOB" \
  --export=ALL \
  scripts/m4/slurm/run_sweep.sbatch)

CROSS_JOB=$(sbatch --parsable \
  --account="$SLURM_ACCOUNT" \
  --partition="$GPU_PARTITION" \
  --dependency=afterok:"$DIR_JOB" \
  --export=ALL \
  scripts/m4/slurm/run_m3_cross.sbatch)

echo "submitted $MODEL: directions=$DIR_JOB uniform=$SWEEP_UNI targeted=$SWEEP_TGT m3_cross=$CROSS_JOB"
squeue -u "$USER"
