#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
source scripts/m4/slurm/env.sh

mkdir -p "$HF_HOME" logs
python scripts/m4/download_models.py "$@"
