#!/bin/bash
# v2 settings on Stage 1's inner split, looping over 3 random seeds (same seeds as v4).
# 90 runs = 3 seeds x 3 models x 2 variants (text, clean control) x 5 outer folds.
# v2 settings: lr 3e-6 encoder / 1e-4 head, 4 unfrozen blocks, checkpoint with the best
# inner-validation mAP checked every half epoch, fixed card words, no consistency loss.
# No tuning step is needed, so this can run at the same time as tune_array.sh.
# Submit from the project root:
#   sbatch scripts/stage2/oscar/v2_stage1_array.sh
# Index -> run: seed = index / 30 (42, 43, 44); index mod 30 = model x variant x fold.
#SBATCH -J stage2-v2s1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH --array=0-89%6
#SBATCH -o logs/v2s1_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.11.11-5e66
source "${VENV:-$HOME/envs/final2470}/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NVIDIA_TF32_OVERRIDE=0
nvidia-smi --query-gpu=name,memory.total --format=csv

SEEDS=(42 43 44)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 30))]}
TASK=$((SLURM_ARRAY_TASK_ID % 30))
OUT="${OUT:-results/stage2/finetune_v2_stage1}/seed_${SEED}"

python scripts/stage2/finetune_text_robustness.py train \
  --task-index "$TASK" --seed "$SEED" --split stage1 \
  --unfreeze-blocks 4 --lr-backbone 3e-6 --lr-head 1e-4 \
  --select-metric map --evals-per-epoch 2 \
  --output "$OUT" --workers "${SLURM_CPUS_PER_TASK:-4}" ${EXTRA:-}
