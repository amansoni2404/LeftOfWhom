#!/bin/bash
# Submit one probing job (CPU) per model. Run on a login node from the repo root:
#   bash scripts/m3/slurm/submit_probe.sh --dataset synthetic --layers 0,14,28 --time 00:30:00 Qwen/Qwen2.5-7B-Instruct  # quick check
#   bash scripts/m3/slurm/submit_probe.sh --dataset synthetic Qwen/Qwen2.5-7B-Instruct
#   bash scripts/m3/slurm/submit_probe.sh --dataset forest            # every model in configs/m3_probing.yaml
#   bash scripts/m3/slurm/submit_probe.sh --dataset synthetic --c-sweep --time 02:00:00   # every C at 8 layers
# Other option: --positions answer,question_end (default: every position all sources have)
set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/m3/slurm/env.sh

DATASET=synthetic; LAYERS=""; TIME=""; CSWEEP=""; POSITIONS=""
while [[ $# -gt 0 && "$1" == --* ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --layers) LAYERS="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --c-sweep) CSWEEP=1; shift ;;
    --positions) POSITIONS="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
if [[ $# -eq 0 ]]; then
  set -- $(python -c "import yaml; print(' '.join(m['id'] for m in yaml.safe_load(open('configs/m3_probing.yaml'))['models']))")
fi

mkdir -p logs
for model in "$@"; do
  name="m3-probe-$(basename "$model")-${DATASET}${LAYERS:+-quick}${CSWEEP:+-csweep}"
  # Variables go through the environment: --export=VAR=a,b would split the comma-separated layer list.
  MODEL="$model" DATASET="$DATASET" LAYERS="$LAYERS" CSWEEP="$CSWEEP" POSITIONS="$POSITIONS" \
    sbatch --account="$ACCOUNT" --partition="$CPU_PARTITION" --job-name="$name" ${TIME:+--time="$TIME"} \
    --export=ALL scripts/m3/slurm/probe.sbatch
done
squeue -u "$USER"
