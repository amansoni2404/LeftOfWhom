#!/bin/bash
# M2 on COMFORT: one array task per VLM (dev first, then the full test split). Submit with submit.sh.
# CSE cluster (csegpu1/2): home (/z) is the only storage shared with the login machine and is nearly full,
# so model weights are downloaded to node-local /tmp at the start of the job (about 14-17 GB per model).
# Safe to resubmit: finished runs are skipped, interrupted runs resume.
#SBATCH --job-name=m2-comfort
#SBATCH --partition=pdefault
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%A_%a.out
set -eo pipefail
MODELS=(Qwen/Qwen2.5-VL-7B-Instruct llava-hf/llava-1.5-7b-hf)   # same order as configs/m2_vlm.yaml
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

cd "$SLURM_SUBMIT_DIR"
source "${VENV:-$HOME/venvs/posttrain}/bin/activate"
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="/tmp/$USER-leftofwhom-m2/hf"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$HF_HOME"; chmod 700 "/tmp/$USER-leftofwhom-m2"

echo "job $SLURM_JOB_ID on $(hostname) at $(date): $MODEL"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; torch.ones(2, device='cuda').sum().item(); print('torch', torch.__version__)"

python scripts/m2/run_eval.py --model "$MODEL" --split dev --subset "${DEV_SUBSET:-256}"
if [[ "${DEV_ONLY:-0}" != 1 ]]; then
  python scripts/m2/run_eval.py --model "$MODEL" --split test
fi

# All runs finished: free the node's disk (kept on failure/timeout so a resubmit can reuse it).
rm -rf "$HF_HOME/hub/models--${MODEL//\//--}"
echo "done at $(date)"
