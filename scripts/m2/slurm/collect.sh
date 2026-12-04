#!/bin/bash
# Copy finished M2 result files from the run directory back into the repo.
set -euo pipefail
cd "$(dirname "$0")/../../.."
RUN="${RUN:-$HOME/leftofwhom-m2/repo}"
rsync -av --exclude '*.partial.jsonl' --include 'm2_*' --exclude '*' "$RUN/results/" results/
