#!/bin/bash
# Submit the setup/download job. Run on a LOGIN node from the repo root:
#   bash scripts/m3/slurm/setup.sh                              # all models in configs/m3_probing.yaml
#   bash scripts/m3/slurm/setup.sh Qwen/Qwen2.5-7B-Instruct     # only these models
# The work itself runs as a CPU job (login nodes kill long-running processes).
set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/m3/slurm/env.sh

if [[ "$ACCOUNT" == CHANGE_ME || "$SCRATCH_DIR" == *CHANGE_ME* ]]; then
  echo "Set ACCOUNT and SCRATCH_DIR first (scripts/m3/slurm/env.sh or ~/.bashrc)." >&2; exit 1
fi
if [ ! -d "$(dirname "$SCRATCH_DIR")" ]; then
  echo "Parent of SCRATCH_DIR does not exist: $(dirname "$SCRATCH_DIR")  (check with: ls /scratch)" >&2; exit 1
fi

mkdir -p logs "$SCRATCH_DIR"
sbatch --account="$ACCOUNT" --partition="$CPU_PARTITION" \
  --export=ALL,MODELS="$*" \
  scripts/m3/slurm/setup.sbatch
squeue -u "$USER"
