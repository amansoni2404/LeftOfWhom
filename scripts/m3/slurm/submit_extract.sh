#!/bin/bash
# Submit one extraction job per model. Run on a login node from the repo root:
#   bash scripts/m3/slurm/submit_extract.sh --subset 64 --time 00:15:00 Qwen/Qwen2.5-7B-Instruct   # smoke test
#   bash scripts/m3/slurm/submit_extract.sh Qwen/Qwen2.5-7B-Instruct                               # full set
#   bash scripts/m3/slurm/submit_extract.sh                          # every model in configs/m3_probing.yaml
# Options: --dataset NAME (default synthetic), --subset N, --time HH:MM:SS (default 01:00:00), --overwrite,
#          --add-position NAME (add one position, e.g. question_end, to a finished extraction)
set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/m3/slurm/env.sh

DATASET=synthetic; SUBSET=""; TIME=""; OVERWRITE=""; ADD_POSITION=""
while [[ $# -gt 0 && "$1" == --* ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --subset) SUBSET="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    --add-position) ADD_POSITION="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
if [[ $# -eq 0 ]]; then
  set -- $(python -c "import yaml; print(' '.join(m['id'] for m in yaml.safe_load(open('configs/m3_probing.yaml'))['models']))")
fi

mkdir -p logs
for model in "$@"; do
  name="m3-extract-$(basename "$model")-${DATASET}${SUBSET:+-n$SUBSET}${ADD_POSITION:+-add-$ADD_POSITION}"
  sbatch --account="$ACCOUNT" --partition="$GPU_PARTITION" --job-name="$name" ${TIME:+--time="$TIME"} \
    --export=ALL,MODEL="$model",DATASET="$DATASET",SUBSET="$SUBSET",OVERWRITE="$OVERWRITE",ADD_POSITION="$ADD_POSITION" \
    scripts/m3/slurm/extract.sbatch
done
squeue -u "$USER"
