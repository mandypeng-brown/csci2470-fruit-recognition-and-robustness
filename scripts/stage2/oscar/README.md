# Stage 2 on OSCAR

Fine-tunes the last encoder blocks + linear head of the three Stage 1 linear models
(CLIP, SigLIP2, DINOv3) on clean + card-word images, then tests on the held-out outer
fold with text in an **unseen position** (patch on the artwork) and an **unseen format**
(sentence captions). Each version also has a clean-only control with the same number of
training steps.

| Version | What it trains with | Script | Results |
|---|---|---|---|
| **v1** | labelled text images, fixed card words, 4 unfrozen blocks | `v1_array.sh` | `results/stage2/finetune_v1/seed_<s>/` |
| **v2** | v1 + consistency loss + varied card text (λ and blocks tuned per fold) + WiSE-FT | `tune_array.sh`, `select`, `v2_array.sh` | `results/stage2/finetune_v2/seed_<s>/` |

Both versions use Stage 1's inner split of the four non-test folds (`inner_train` ~442
artworks for training, `inner_validation` ~110 for the checkpoint and thresholds, from
`results/stage1/grouped_oof/folds.csv`) and seeds 42, 43 and 44. The outer test fold is
never used for training or any choice.

Everything runs from the project root. Replace `<you>` with your OSCAR username.

## 1. What to put on OSCAR

| Item | How |
|---|---|
| The repository | `git clone` on OSCAR (code, `requirements.txt`, `folds.csv`) |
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

## 2. One-time setup

Installing PyTorch can exceed the login node's memory, so run the install as a batch job
(`--mem=32G`) if pip gets killed.

```bash
module load python/3.11.11-5e66
python -m venv ~/envs/final2470
source ~/envs/final2470/bin/activate
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install --no-cache-dir -r requirements.txt   # pins transformers==4.57.6, timm==1.0.31

# Model weights go to scratch (home quota is small). Add this line to ~/.bashrc too.
export HF_HOME=~/scratch/hf

# DINOv3 is gated: accept its licence on huggingface.co while logged in, then:
huggingface-cli login                    # paste a read token; never commit it

# Download all three models now: the jobs run offline.
python scripts/stage2/finetune_text_robustness.py prefetch

mkdir -p logs
```

The CUDA 12.8 build of PyTorch is needed because the OSCAR driver supports CUDA 12.9; the
default build fails with "NVIDIA driver too old". Newer `transformers` versions change
CLIP's feature size and break the Stage 1 heads.

## 3. Run

```bash
# 1) Render the image sets (CPU job, ~30-60 min)
sbatch scripts/stage2/oscar/generate_images.sh

# 2) Frozen baselines on the same images
sbatch scripts/stage2/oscar/frozen_eval.sh

# 3) v1: 90 runs (3 seeds x 3 models x 2 variants x 5 folds); can run alongside step 4
sbatch scripts/stage2/oscar/v1_array.sh

# 4) v2 tuning: 60 runs (CLIP and SigLIP2 x 6 grid points x 5 folds)
sbatch scripts/stage2/oscar/tune_array.sh
#    when all 60 are done, pick the setting per model and fold (seconds; any node):
python scripts/stage2/finetune_text_robustness.py select

# 5) v2: 90 runs with the selected settings
sbatch scripts/stage2/oscar/v2_array.sh

# Watch
squeue -u $USER
tail -f logs/v2_<jobid>_0.out
```

Each fine-tuning log starts with the GPU name and the Stage 1 reproduction check:

```
reproduces Stage 1 on held-out originals: max |score delta| = ...
```

If a run stops with "does not reproduce Stage 1", the environment differs from Stage 1
(check `pip show transformers timm`). If `frozen_eval.sh` fails its gate on the GPU only,
rerun it with `--device cpu` (slower but exact).

`select` prints the inner-validation mAP of every grid point with the chosen one starred,
and writes `results/stage2/finetune_tune/selection.json`. Check that every model and fold
has 6/6 grid points before step 5.

Finished runs are skipped, so after a timeout or failure just resubmit the array. To rerun
one run, add `--overwrite` to the `train` command for that task.

**Time:** each run takes roughly 5-15 minutes (WiSE-FT adds a few minutes of scoring).
With 6 jobs at a time, expect about 2 hours for tuning and 3-4 hours for each 90-run
array, plus queue time. If GPUs are free, raise the limit (e.g. `--array=0-89%10`).

## 4. Results

```bash
# frozen vs. fine-tuned for one seed (quick look)
python scripts/stage2/finetune_text_robustness.py summarize --output results/stage2/finetune_v2/seed_42

# main results: frozen vs. v1 vs. v2, seed-averaged, with 95% bootstrap intervals
python scripts/stage2/bootstrap_effects.py
```

The bootstrap writes `effects_ci.csv`, `differences_ci.csv` and `clean_ci.csv` to
`results/stage2/bootstrap/`. Each interval has a `seed_sd` column next to it with the
spread across seeds. To bring results home, from your Mac:

```bash
rsync -avP <you>@ssh.ccv.brown.edu:<project>/results/stage2/ results/stage2/
```

WiSE-FT: every blend ratio is also saved under `results/stage2/finetune_v2/seed_<s>_wise/alpha_<a>/`.
For example, ratio 0.5 averaged over seeds:

```bash
python scripts/stage2/bootstrap_effects.py --models siglip2_linear clip_linear \
  --runs "a050=results/stage2/finetune_v2/seed_42_wise/alpha_0.50+results/stage2/finetune_v2/seed_43_wise/alpha_0.50+results/stage2/finetune_v2/seed_44_wise/alpha_0.50" \
  --output results/stage2/bootstrap_wise_a050
```

## Settings

| Option (`train`) | Default | Notes |
|---|---|---|
| `--split` | `stage1` | Stage 1's inner_train / inner_validation split |
| `--unfreeze-blocks` | 4 | of 12 blocks; v2 tunes 2 or 4 for CLIP and SigLIP2 |
| `--epochs` | 8 | |
| `--batch-size` | 32 | lower it if a GPU runs out of memory |
| `--lr-backbone` / `--lr-head` | 3e-6 / 1e-4 | |
| `--select-metric` | `map` | keep the checkpoint with the best validation mAP (the untrained start included) |
| `--evals-per-epoch` | 2 | validate every half epoch |
| `--consistency-weight` | 0 (off) | v2: pulls each text card's prediction toward its blank-card twin |
| `--augment-text` | off | v2: random font / size / case / position on the card, plus distractor words |
| `--distractor-prob` | 0.25 | with `--augment-text`: share of attack slots showing a non-target word |
| `--selection` | — | v2: `selection.json` from `select` (per-fold λ and blocks) |
| `--wise-alphas` | — | v2: blend ratios 0.25 0.5 0.75 1, best on validation kept |
| `--save-weights` | off | keeps the fine-tuned parameters (~100 MB per run) |

Augmentation fonts: `~/fonts/Arial.ttf` (if present) plus the DejaVu fonts that ship with
matplotlib. Patch and sentence images are never used for training. The v2 options affect
only the `text` variant; the clean control stays the same-steps baseline.
