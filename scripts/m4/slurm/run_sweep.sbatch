#!/bin/bash
#SBATCH --job-name=m4-sweep-dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/m4/slurm/env.sh
export HF_HUB_OFFLINE=1

python scripts/m4/sweep_dev.py \
  ${MODEL:+--model "$MODEL"} \
  ${REVISION:+--revision "$REVISION"} \
  ${SUBSET:+--subset "$SUBSET"} \
  ${STEERING_MODE:+--steering-mode "$STEERING_MODE"} \
  ${POSITION_MODE:+--position-mode "$POSITION_MODE"} \
  ${LAYERS:+--layers "$LAYERS"} \
  ${ALPHAS:+--alphas "$ALPHAS"} \
  ${FULL_DEV:+--full-dev}
