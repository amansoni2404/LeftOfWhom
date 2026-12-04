#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
source scripts/m4/slurm/env.sh

if [ -z "$SLURM_ACCOUNT" ]; then
  echo "Set SLURM_ACCOUNT in .env first." >&2
  exit 1
fi

mkdir -p logs

DIR_JOB=$(sbatch --parsable \
  --account="$SLURM_ACCOUNT" \
  --partition="$GPU_PARTITION" \
  scripts/m4/slurm/run_directions.sbatch)

SWEEP_JOB=$(sbatch --parsable \
  --account="$SLURM_ACCOUNT" \
  --partition="$GPU_PARTITION" \
  --dependency=afterok:"$DIR_JOB" \
  scripts/m4/slurm/run_sweep.sbatch)

echo "submitted directions=$DIR_JOB sweep=$SWEEP_JOB"
squeue -u "$USER"
