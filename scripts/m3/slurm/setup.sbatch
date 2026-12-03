#!/bin/bash
# One-time M3 setup as a CPU job: venv in $HOME, FoREST, model weights into $HF_HOME (personal scratch).
# Submit through setup.sh. Safe to re-run: the venv is only built if missing (REINSTALL=1 forces it),
# and models already in the cache are skipped quickly.
#SBATCH --job-name=m3-setup
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source scripts/m3/slurm/env.sh

echo "job ${SLURM_JOB_ID} on $(hostname) at $(date)"
echo "VENV=$VENV"
echo "HF_HOME=$HF_HOME"
echo "M3_DATA=$M3_DATA"
mkdir -p "$HF_HOME" "$M3_DATA" "$(dirname "$VENV")"

if [ ! -f "$VENV/bin/activate" ] || [ "${REINSTALL:-0}" = 1 ]; then
  echo "== building venv"
  python -m venv "$VENV"
  source "$VENV/bin/activate"
  pip install --no-cache-dir --upgrade pip
  # Same torch/transformers versions as M1's runs (results/m1_*.meta.json). --no-cache-dir keeps
  # pip's cache out of $HOME.
  pip install --no-cache-dir -r requirements.txt "torch==2.15.0" "transformers==5.24.1"
  pip install --no-cache-dir -e .
else
  echo "== venv exists, skipping install (REINSTALL=1 to rebuild)"
fi
python -c "import torch, transformers, sklearn; print('torch', torch.__version__, '| transformers', transformers.__version__, '| sklearn', sklearn.__version__)"

echo "== FoREST (small, into data/raw/forest in the repo)"
python -c "from leftofwhom.m1_prompting.forest import download; download(); print('FoREST ok')"

echo "== models"
if [ -f "$HF_HOME/token" ]; then
  echo "HF token found (gated models can download if your account was approved)"
else
  echo "No HF token yet: gated models (Llama, Mistral) will be skipped. See scripts/m3/README.md."
fi
# MODELS is empty -> all models in configs/m3_probing.yaml
python scripts/m3/download_models.py ${MODELS:-}

echo "== disk use"
du -sh "$HF_HOME" "$VENV" 2>/dev/null || true
echo "done at $(date)"
