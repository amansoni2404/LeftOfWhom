#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/m4/slurm/env.sh

if [ -z "$SCRATCH_DIR" ]; then
  echo "Set SCRATCH_DIR in .env first." >&2
  exit 1
fi

mkdir -p "$HF_HOME" "$M4_DATA" "$(dirname "$VENV")" logs

if [ ! -f "$VENV/bin/activate" ]; then
  python -m venv "$VENV"
  source "$VENV/bin/activate"
  pip install --no-cache-dir --upgrade pip
  pip install --no-cache-dir -r requirements.txt "torch==2.15.0" "transformers==5.24.1"
  pip install --no-cache-dir -e .
fi

python -c "from leftofwhom.m1_prompting.forest import download; download()"
python scripts/m4/build_side_effects.py
python -c "import yaml; from huggingface_hub import snapshot_download; cfg = yaml.safe_load(open('configs/m4_steering.yaml')); snapshot_download(cfg['model'], revision=cfg['revision'], ignore_patterns=['*.pth', 'original/*', 'consolidated*'])"
