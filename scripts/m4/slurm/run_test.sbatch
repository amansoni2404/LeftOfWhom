#!/bin/bash
#SBATCH --job-name=m4-eval-test
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/m4/slurm/env.sh
export HF_HUB_OFFLINE=1

python scripts/m4/eval_test.py \
  --layer "$LAYER" \
  --alpha "$ALPHA" \
  ${MODEL:+--model "$MODEL"} \
  ${REVISION:+--revision "$REVISION"} \
  ${STEERING_MODE:+--steering-mode "$STEERING_MODE"} \
  ${POSITION_MODE:+--position-mode "$POSITION_MODE"} \
  ${SKIP_BASELINE:+--skip-baseline} \
  ${TAG:+--tag "$TAG"}
