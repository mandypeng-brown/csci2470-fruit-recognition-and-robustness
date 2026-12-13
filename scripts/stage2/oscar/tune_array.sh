#!/bin/bash
# v2, step 1: hyperparameter grid, chosen per outer fold on Stage 1's inner validation split.
# 60 runs = 2 models (CLIP, SigLIP2) x 6 grid points (consistency weight 1/3/10 x 2 or 4
# unfrozen blocks) x 5 outer folds; text variant with v2 settings. Submit from the project root:
#   sbatch scripts/stage2/oscar/tune_array.sh
# Afterwards (any node, takes seconds):
#   python scripts/stage2/finetune_text_robustness.py select
# then: sbatch scripts/stage2/oscar/v2_array.sh
#SBATCH -J stage2-tune
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH --array=0-59%6
#SBATCH -o logs/tune_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.11.11-5e66
source "${VENV:-$HOME/envs/final2470}/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NVIDIA_TF32_OVERRIDE=0
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/stage2/finetune_text_robustness.py tune \
  --task-index "$SLURM_ARRAY_TASK_ID" --split stage1 \
  --tune-dir "${TUNE:-results/stage2/finetune_tune}" --workers "${SLURM_CPUS_PER_TASK:-4}"
