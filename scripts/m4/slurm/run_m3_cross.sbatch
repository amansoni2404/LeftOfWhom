#!/bin/bash
#SBATCH --job-name=m4-m3-cross
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/m4/slurm/env.sh
export HF_HUB_OFFLINE=1

python scripts/m4/compare_m3_m4.py \
  ${MODEL:+--model "$MODEL"}

python scripts/m4/steer_with_m3.py \
  ${MODEL:+--model "$MODEL"} \
  ${REVISION:+--revision "$REVISION"} \
  ${LAYERS:+--layers "$LAYERS"} \
  ${ALPHAS:+--alphas "$ALPHAS"} \
  ${SUBSET:+--subset "$SUBSET"} \
  ${SKIP_TEST:+--skip-test}
