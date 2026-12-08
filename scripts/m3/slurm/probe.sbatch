#!/bin/bash
# Layer-wise probes for one model on one dataset (CPU). Submit through submit_probe.sh.
#SBATCH --job-name=m3-probe
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/m3/slurm/env.sh
# One BLAS thread per worker; parallelism comes from fitting layers in separate processes.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "job ${SLURM_JOB_ID} on $(hostname) at $(date): MODEL=$MODEL DATASET=$DATASET LAYERS=${LAYERS:-all} CSWEEP=${CSWEEP:-no} POSITIONS=${POSITIONS:-default} CPUS=${SLURM_CPUS_PER_TASK}"
python scripts/m3/probe.py --model "$MODEL" --dataset "$DATASET" --jobs "${SLURM_CPUS_PER_TASK}" \
  ${LAYERS:+--layers "$LAYERS"} ${CSWEEP:+--c-sweep} ${POSITIONS:+--positions "$POSITIONS"}
echo "done at $(date)"
