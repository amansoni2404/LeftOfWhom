#!/bin/bash
# One-time setup on a Great Lakes LOGIN node, from the repo root:
#   bash scripts/m1/slurm/setup_env.sh            # models from configs/m1_prompting.yaml
# Creates the venv, installs the package, downloads FoREST and the given models into $HF_HOME,
# so jobs can run with HF_HUB_OFFLINE=1.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/m1/slurm/env.sh

if [[ "$ACCOUNT" == CHANGE_ME || "$SCRATCH_DIR" == *CHANGE_ME* ]]; then
  echo "Edit ACCOUNT and SCRATCH_DIR in scripts/m1/slurm/env.sh first." >&2; exit 1
fi

mkdir -p "$SCRATCH_DIR" "$HF_HOME" "$(dirname "$VENV")" logs
if [ ! -d "$VENV" ]; then
  python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir -r requirements.txt   # no pip cache: saves a few GB
pip install --no-cache-dir -e .

python -c "from leftofwhom.m1_prompting.forest import download; download(); print('FoREST downloaded')"

# Gated models (e.g. Llama) need an approved HF account and a token.
if ! hf auth whoami >/dev/null 2>&1; then
  echo "Not logged in to Hugging Face. Run: hf auth login   (token is stored under \$HF_HOME)"
fi

MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then  # default: models in configs/m1_prompting.yaml
  read -r -a MODELS <<< "$(python -c "import yaml; print(' '.join(yaml.safe_load(open('configs/m1_prompting.yaml'))['models']))")"
fi
for model in "${MODELS[@]}"; do
  echo "Downloading $model"
  # Skip duplicate weight copies (Llama original/*.pth, Mistral consolidated.safetensors, ~14 GB each).
  python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], ignore_patterns=['*.pth', 'original/*', 'consolidated*']))" "$model"
done

python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
PY
echo "Setup done. Venv: $VENV  HF cache: $HF_HOME"
