#!/bin/bash
# Frozen Stage 1 baselines on the OSCAR-rendered images, so the frozen and fine-tuned
# columns of the summary are scored on identical pixels. Submit from the project root:
#   sbatch scripts/stage2/oscar/frozen_eval.sh
#SBATCH -J stage2-frozen
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/frozen_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:-$HOME/envs/final2470}/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NVIDIA_TF32_OVERRIDE=0   # exact float32, so the Stage 1 reproduction gate can pass on a GPU
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/stage2/evaluate_attack_variants.py --device cuda --sets factorial word
python scripts/stage2/evaluate_attack_variants.py --device cuda --sets word \
  --word-conditions data/stage2_typographic_patch/conditions.csv \
  --output results/stage2/attack_variants_patch
