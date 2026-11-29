#!/bin/bash
# Submit one job per (model, variant). Run from the repo root on a login node.
#   bash scripts/m1/slurm/submit.sh --split dev --subset 50 Qwen/Qwen2.5-7B-Instruct
#   bash scripts/m1/slurm/submit.sh --split test        # all models in configs/m1_prompting.yaml
#   bash scripts/m1/slurm/submit.sh --split test --variants "standard chain_of_thought viewpoint_first" \
#        Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B-Instruct
set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/m1/slurm/env.sh

SPLIT=dev; SUBSET=""; VARIANTS="standard chain_of_thought viewpoint_first"; TIME=""
while [[ $# -gt 0 && "$1" == --* ]]; do
  case "$1" in
    --split) SPLIT="$2"; shift 2 ;;
    --subset) SUBSET="$2"; shift 2 ;;
    --variants) VARIANTS="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
# No models given: use the list in configs/m1_prompting.yaml.
if [[ $# -eq 0 ]]; then
  set -- $(python -c "import yaml; print(' '.join(yaml.safe_load(open('configs/m1_prompting.yaml'))['models']))")
fi

mkdir -p logs
for model in "$@"; do
  for variant in $VARIANTS; do
    name="m1-$(basename "$model")-$variant-$SPLIT"
    sbatch --account="$ACCOUNT" --partition="$PARTITION" --job-name="$name" ${TIME:+--time="$TIME"} \
      --export=ALL,MODEL="$model",VARIANT="$variant",SPLIT="$SPLIT",SUBSET="$SUBSET" \
      scripts/m1/slurm/run_eval.sbatch
  done
done
squeue -u "$USER"
