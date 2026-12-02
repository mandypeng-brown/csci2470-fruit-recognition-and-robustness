#!/bin/bash
# Render every Stage 2 image set on OSCAR (CPU only). Submit from the project root:
#   sbatch scripts/stage2/oscar/generate_images.sh
#SBATCH -J stage2-images
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o logs/images_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:-$HOME/envs/final2470}/bin/activate"
FONT="${FONT:-$HOME/fonts/Arial.ttf}"   # the Arial.ttf you uploaded from your Mac

python scripts/stage2/generate_text_labels.py --font-path "$FONT"            # teammate's set (needed by the evaluator gate)
python scripts/stage2/generate_text_labels_factorial.py --font-path "$FONT"  # sentence captions
python scripts/stage2/generate_typographic_attack.py --font-path "$FONT"     # card words
python scripts/stage2/generate_typographic_attack.py --font-path "$FONT" --placement patch
