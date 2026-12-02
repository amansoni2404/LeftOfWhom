#!/bin/bash
# Free-text check for all M1 models, one after another, on one GPU. Resubmit to continue:
# models whose output already exists are skipped.
#   mkdir -p logs && sbatch --account=$ACCOUNT --partition=spgpu scripts/m1/slurm/run_freetext.sbatch --split dev --subset 50
#SBATCH --job-name=m1-freetext
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/m1/slurm/env.sh
export HF_HUB_OFFLINE=1
python scripts/m1/run_freetext.py "$@"
