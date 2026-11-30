# Sourced by the M1 setup and job scripts. Edit the four values below once.
#
#   ACCOUNT     your Slurm account (run `my_accounts` on a Great Lakes login node)
#   SCRATCH_DIR your scratch directory, usually /scratch/<account>_root/<account>/<uniqname>
#               (check with `ls /scratch`); model weights live here, not in $HOME
#   PY_MODULE   Python module to load (check `module avail python`; needs >= 3.10)
#   PARTITION   spgpu = A40 48 GB (recommended for 7-8B fp16); gpu = V100 16 GB (too small)

export ACCOUNT="${ACCOUNT:-CHANGE_ME}"
export SCRATCH_DIR="${SCRATCH_DIR:-/scratch/CHANGE_ME_root/CHANGE_ME/$USER}"
export PY_MODULE="${PY_MODULE:-python/3.11.5}"
export PARTITION="${PARTITION:-spgpu}"

# Both can be set separately (e.g. in ~/.bashrc). Recommended: venv in $HOME (tens of thousands of
# small files, ~6 GB) and HF_HOME in scratch (few, large files), since scratch filesets have file-count quotas.
export VENV="${VENV:-$SCRATCH_DIR/venvs/leftofwhom}"
export HF_HOME="${HF_HOME:-$SCRATCH_DIR/hf_cache}"   # model weights + HF token
export TOKENIZERS_PARALLELISM=false

module load "$PY_MODULE"
if [ -d "$VENV" ]; then
  source "$VENV/bin/activate"
fi
