#!/bin/bash
# 30 fine-tuning runs = 3 models x 2 variants x 5 held-out folds, one GPU each.
# Submit from the project root:
#   sbatch scripts/stage2/oscar/finetune_array.sh
# Array index -> run:  0-9 clip, 10-19 siglip2, 20-29 dinov3; within each, 5 "text" then 5 "clean".
# "%6" = at most 6 jobs at once (be kind to the shared queue); finished runs are skipped on resubmit.
#
# v2 settings (default here): lower learning rates (script defaults 3e-6 / 1e-4), validation every
# half epoch, keep the checkpoint with the best validation mAP. Results go to a new folder so the
# v1 runs in results/stage2/finetune/ are kept. Override with e.g. OUT=... EXTRA="--unfreeze-blocks 2".
#
# v3 (consistency loss + varied card text), into its own folder:
#   OUT=results/stage2/finetune_v3 EXTRA="--consistency-weight 1.0 --augment-text" \
#     sbatch scripts/stage2/oscar/finetune_array.sh
#SBATCH -J stage2-finetune
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH --array=0-29%6
#SBATCH -o logs/finetune_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:-$HOME/envs/final2470}/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NVIDIA_TF32_OVERRIDE=0
nvidia-smi --query-gpu=name,memory.total --format=csv

OUT="${OUT:-results/stage2/finetune_v2}"
python scripts/stage2/finetune_text_robustness.py train \
  --task-index "$SLURM_ARRAY_TASK_ID" --workers "${SLURM_CPUS_PER_TASK:-4}" \
  --output "$OUT" --select-metric map --evals-per-epoch 2 ${EXTRA:-}