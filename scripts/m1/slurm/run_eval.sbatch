#!/bin/bash
# One model x one prompt variant on one FoREST split. Submit through submit.sh (sets the
# account/partition and the variables below), or directly:
#   sbatch --account=<acct> --partition=spgpu \
#     --export=ALL,MODEL=Qwen/Qwen2.5-7B-Instruct,VARIANT=standard,SPLIT=dev,SUBSET=50 \
#     scripts/m1/slurm/run_eval.sbatch
#SBATCH --job-name=m1-forest
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/m1/slurm/env.sh
export HF_HUB_OFFLINE=1   # weights were pre-downloaded by setup_env.sh

echo "job $SLURM_JOB_ID on $(hostname): MODEL=$MODEL VARIANT=$VARIANT SPLIT=${SPLIT:-dev} SUBSET=${SUBSET:-all}"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/m1/run_eval.py \
  --model "$MODEL" \
  --variant "$VARIANT" \
  --split "${SPLIT:-dev}" \
  ${SUBSET:+--subset "$SUBSET"} \
  ${REVISION:+--revision "$REVISION"} \
  ${TAG:+--tag "$TAG"}
