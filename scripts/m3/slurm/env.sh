# Sourced by every M3 script, on the login node and inside jobs. Set the CHANGE_ME values once,
# either here or (better, keeps them out of git) with `export` lines in ~/.bashrc.
#
#   ACCOUNT      Slurm account the jobs are charged to (`my_accounts` on a login node)
#   SCRATCH_DIR  YOUR personal scratch directory (not the class one); large data goes here.
#                Usually /scratch/<account>_root/<account>/<uniqname>; check with `ls /scratch`.
#                It may belong to a different account than ACCOUNT; that is fine.
#   PY_MODULE    Python module (`module avail python`; needs >= 3.10)

export ACCOUNT="${ACCOUNT:-CHANGE_ME}"
export SCRATCH_DIR="${SCRATCH_DIR:-/scratch/CHANGE_ME_root/CHANGE_ME/$USER}"
export PY_MODULE="${PY_MODULE:-python/3.11.5}"
export CPU_PARTITION="${CPU_PARTITION:-standard}"   # downloads, probing
export GPU_PARTITION="${GPU_PARTITION:-spgpu}"      # hidden-state extraction (A40 48 GB)

# venv in $HOME: tens of thousands of small files (scratch has file-count quotas), ~6 GB.
export VENV="${VENV:-$HOME/venvs/leftofwhom-m3}"
# Everything large lives in personal scratch: model weights + HF token, hidden states, probe outputs.
export HF_HOME="${HF_HOME:-$SCRATCH_DIR/hf_cache}"
export M3_DATA="${M3_DATA:-$SCRATCH_DIR/leftofwhom_m3}"
export TOKENIZERS_PARALLELISM=false

module load "$PY_MODULE"
if [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
fi
