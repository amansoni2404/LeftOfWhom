#!/bin/bash
# Copy the code and COMFORT to $RUN (visible to the GPU nodes) and submit the M2 job. Run on the login machine:
#   bash scripts/m2/slurm/submit.sh              # both VLMs, dev check then full test
#   DEV_ONLY=1 bash scripts/m2/slurm/submit.sh   # dev check only
#   bash scripts/m2/slurm/submit.sh --array=1    # extra arguments go to sbatch
# Afterwards: bash scripts/m2/slurm/collect.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
RUN="${RUN:-$HOME/leftofwhom-m2/repo}"
mkdir -p "$RUN/logs" "$RUN/results" "$RUN/data"

rsync -a --delete --exclude __pycache__ src scripts configs "$RUN/"
rsync -a --delete data/splits "$RUN/data/"
mkdir -p "$RUN/data/raw"
src="$(readlink -f data/raw/comfort)"
if [[ "$src" == "$(readlink -f "$HOME")"/* ]]; then   # already on shared storage: link, do not duplicate 1.4 GB
  ln -sfn "$src" "$RUN/data/raw/comfort"
else
  rsync -aL data/raw/comfort "$RUN/data/raw/"
fi
{ git rev-parse HEAD; git status --porcelain -- src scripts configs data/splits | grep -q . && echo "+uncommitted M2 changes"; } \
  | paste -sd' ' > "$RUN/.source_commit" || true

cd "$RUN"
sbatch --export=ALL,DEV_ONLY="${DEV_ONLY:-0}" "$@" scripts/m2/slurm/run_m2.sbatch
squeue -u "$USER"
