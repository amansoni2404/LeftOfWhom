#!/bin/bash
# Hidden-state extraction for one model. Submit through submit_extract.sh (sets account, partition,
# time and the variables below). 2 h limit: loading weights from scratch alone took 4-14 min.
#SBATCH --job-name=m3-extract
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/m3/slurm/env.sh
export HF_HUB_OFFLINE=1   # weights were downloaded by setup.sbatch

echo "job ${SLURM_JOB_ID} on $(hostname) at $(date): MODEL=$MODEL DATASET=${DATASET:-synthetic} SUBSET=${SUBSET:-all}"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/m3/extract.py \
  --model "$MODEL" \
  --dataset "${DATASET:-synthetic}" \
  ${SUBSET:+--subset "$SUBSET"} \
  ${OVERWRITE:+--overwrite} \
  ${ADD_POSITION:+--add-position "$ADD_POSITION"}
echo "done at $(date)"
