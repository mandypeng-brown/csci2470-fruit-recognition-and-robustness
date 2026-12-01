# Stage 2 fine-tuning on OSCAR

Fine-tunes the last 4 encoder blocks + linear head of the three Stage 1 linear models
(CLIP, SigLIP2, DINOv3) on clean + card-word images, then tests on held-out folds with
text in an **unseen position** (patch on the artwork) and an **unseen format** (sentence
captions). A clean-only control run uses the same number of steps.

Everything runs from the project root. Replace `<you>` with your OSCAR username.

## 1. What to put on OSCAR

| Item | How |
|---|---|
| The repository | `git clone` on OSCAR (code, `requirements.txt`, `folds.csv`) |
| Stage 2 scripts, if not committed yet: `generate_text_labels_factorial.py`, `generate_typographic_attack.py`, `evaluate_attack_variants.py`, `finetune_text_robustness.py`, and this `oscar/` folder | copy into `scripts/stage2/` |
| `data/processed/fruit_691/` (images + `labels_reviewed.json`) | upload (gitignored) |
| `results/stage1/grouped_oof/` files not in git (check with `git ls-files results/stage1/grouped_oof`) | upload what is missing, usually the `head.pt` files |
| `Arial.ttf` | upload from `/System/Library/Fonts/Supplemental/Arial.ttf` to `~/fonts/` |

Do **not** upload generated images (`data/stage2*`), `checkpoints/`, or model weights;
they are recreated on OSCAR.

From your Mac, in the project root:

```bash
rsync -avP data/processed/fruit_691 <you>@ssh.ccv.brown.edu:<project>/data/processed/
rsync -avP results/stage1/grouped_oof <you>@ssh.ccv.brown.edu:<project>/results/stage1/
rsync -avP /System/Library/Fonts/Supplemental/Arial.ttf <you>@ssh.ccv.brown.edu:fonts/
```

(For large uploads CCV recommends its transfer host; see the CCV file-transfer docs.)

## 2. One-time setup (OSCAR login node)

```bash
module avail python                      # pick a Python 3.11+ module
module load python/<version>
python -m venv ~/envs/csci2470
source ~/envs/csci2470/bin/activate
pip install -r requirements.txt          # pins transformers==4.57.6, timm==1.0.31

# Model weights go to scratch (home quota is small). Add this line to ~/.bashrc too.
export HF_HOME=~/scratch/hf

# DINOv3 is gated: accept its licence on huggingface.co while logged in, then:
huggingface-cli login                    # paste a read token; never commit it

# Download all three models now: compute nodes may have no internet access.
python scripts/stage2/finetune_text_robustness.py prefetch

mkdir -p logs
```

## 3. Run

```bash
# 1) Render the image sets (CPU job, ~30-60 min)
sbatch scripts/stage2/oscar/generate_images.sh

# 2) After it finishes: frozen baselines on the same images, and the 30 fine-tuning runs
sbatch scripts/stage2/oscar/frozen_eval.sh
sbatch scripts/stage2/oscar/finetune_array.sh

# Watch
squeue -u $USER
tail -f logs/finetune_<jobid>_0.out
```

Each fine-tuning log starts with the GPU name and the Stage 1 reproduction check:

```
reproduces Stage 1 on held-out originals: max |score delta| = ...
```

If a run stops with "does not reproduce Stage 1", the environment differs from Stage 1
(check `pip show transformers timm`). If `frozen_eval.sh` fails its gate on the GPU only,
rerun it with `--device cpu` (slower but exact).

Finished runs are skipped, so after a timeout or failure just resubmit the array. To rerun
one run: `python scripts/stage2/finetune_text_robustness.py train --task-index 7 --overwrite`.

## 4. Summarise and bring results home

```bash
python scripts/stage2/finetune_text_robustness.py summarize
```

This prints, per model, frozen vs fine-tuned-on-text vs fine-tuned-clean: clean mAP and
macro-F1, and the attack effects on card words (trained), patch words (unseen position) and
sentence captions (unseen format). Then, from your Mac:

```bash
rsync -avP <you>@ssh.ccv.brown.edu:<project>/results/stage2/ results/stage2/
```

## Settings worth knowing

| Option (`train`) | Default | Notes |
|---|---|---|
| `--unfreeze-blocks` | 4 | of 12 blocks; 0 = retrain the head only |
| `--epochs` | 8 | best epoch by validation loss is kept (epoch 0 = Stage 1 included) |
| `--batch-size` | 32 | lower it if a GPU runs out of memory |
| `--lr-backbone` / `--lr-head` | 1e-5 / 1e-3 | |
| `--save-weights` | off | keeps the fine-tuned parameters (~100 MB per run) |

Folds: run `fold f` holds out Stage 1 outer fold *f*, validates on fold *f mod 5 + 1*
(epoch choice and thresholds), and trains on the other three.
