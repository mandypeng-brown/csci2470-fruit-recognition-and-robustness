#!/bin/bash
# v2, step 2: final runs with the settings chosen by tuning, 3 seeds.
# v2 = v1 + consistency loss + varied card text (tuned per fold) + WiSE-FT.
# 90 runs = 3 seeds x 3 models x 2 variants (text, clean control) x 5 outer folds.
# Needs results/stage2/finetune_tune/selection.json (from `select`). Submit from the project root:
#   sbatch scripts/stage2/oscar/v2_array.sh
# Index -> run: seed = index / 30 (42, 43, 44); index mod 30 = model x variant x fold, as in train.
# DINOv3 is not tuned: it uses consistency weight 1 and 4 unfrozen blocks (no tuning).
# WiSE-FT: the blend ratio is chosen on validation; every ratio is also saved to
#   results/stage2/finetune_v2/seed_<s>_wise/alpha_<a>/ for the robustness/accuracy curve.
#SBATCH -J stage2-v2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH --array=0-89%6
#SBATCH -o logs/v2_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.11.11-5e66
source "${VENV:-$HOME/envs/final2470}/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NVIDIA_TF32_OVERRIDE=0
nvidia-smi --query-gpu=name,memory.total --format=csv

TUNE="${TUNE:-results/stage2/finetune_tune}"
if [ ! -f "$TUNE/selection.json" ]; then
  echo "Missing $TUNE/selection.json: run the tuning array and 'select' first" >&2; exit 1
fi
SEEDS=(42 43 44)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 30))]}
TASK=$((SLURM_ARRAY_TASK_ID % 30))
OUT="${OUT:-results/stage2/finetune_v2}/seed_${SEED}"

python scripts/stage2/finetune_text_robustness.py train \
  --task-index "$TASK" --seed "$SEED" --split stage1 --selection "$TUNE/selection.json" \
  --augment-text --consistency-weight 1.0 --unfreeze-blocks 4 \
  --select-metric map --evals-per-epoch 2 \
  --wise-alphas 0.25 0.5 0.75 1 --wise-save-all \
  --output "$OUT" --workers "${SLURM_CPUS_PER_TASK:-4}" ${EXTRA:-}
