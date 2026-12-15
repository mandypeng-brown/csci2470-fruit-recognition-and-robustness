# Scripts

Run commands from the repository root. Folder guide:

| Folder | What it holds |
|---|---|
| [data_preparation](data_preparation) | download, extract and merge reviewed labels |
| [stage1](stage1) | current grouped five-fold baselines and shared model code |
| [stage2](stage2) | typographic attacks on the Stage 1 models, and robustness fine-tuning |

## Data preparation

Data preparation cannot be fully re-run automatically, because the fruit labels were
reviewed by hand. The reviewed labels are saved in
`data/processed/fruit_691/labels_reviewed.json`, and every later stage starts from that
file. The scripts in `data_preparation/` document how the dataset was built from downloading and splitting for reviews for each teammate.

## Stage 1

Grouped five-fold baselines: CLIP and SigLIP2 (zero-shot and linear probe) and DINOv3
(linear probe).

### Scripts

| Script (`stage1/`) | Purpose |
|---|---|
| `make_grouped_folds.py` | Generate the current grouped outer folds and inner training/validation roles. |
| `run_grouped_oof.py` | Run all five frozen-encoder baselines and save fold heads, thresholds and predictions. |
| `run_stage1.py` | Shared encoding, probe training and metrics; also runs fixed-split baselines. |
| `make_stage1_splits.py` | Define known artwork groups and generate the earlier fixed split. |
| `canvas.py` | Shared full-artwork canvas and label-card rendering. |


```bash
python scripts/stage1/make_grouped_folds.py
python scripts/stage1/run_grouped_oof.py
```

This writes `results/stage1/grouped_oof/`: `folds.csv`, and per model the out-of-fold
predictions, fold-specific linear heads and thresholds. Stage 2 reuses all of these
unchanged.

## Stage 2

Stage 2 writes fruit names on the artworks and measures how much this changes the
frozen Stage 1 models' predictions. It then fine-tunes the linear models to ignore the
text. Results and conclusions are in
[results/stage2/README_stage2_results.md](../results/stage2/README_stage2_results.md).

Requirements: `transformers==4.57.6` and `timm==1.0.31`. Newer `transformers` versions
change CLIP's feature size and break the Stage 1 heads.

### Scripts

| Script (`stage2/`) | Purpose |
|---|---|
| `generate_text_labels.py` | design A: pooled sentence captions (blank, correct, incorrect) |
| `generate_text_labels_factorial.py` | design B: sentence captions with each edit type (insertion, omission, substitution) on every image where it is possible |
| `generate_typographic_attack.py` | design C: a single fruit name on a card below the artwork (default), or on a patch over it (`--placement patch`) |
| `evaluate_frozen_baselines.py` | Stage 1 reproduction gate, and frozen evaluation of design A |
| `evaluate_attack_variants.py` | frozen evaluation of designs A, B and C (change in prediction rates) |
| `finetune_text_robustness.py` | robustness fine-tuning (v1, v2): `prefetch`, `train`, `tune`, `select`, `summarize` |
| `bootstrap_effects.py` | 95% confidence intervals: stratified grouped bootstrap, mean of folds, averaged over seeds |
| `figures/plot_word_positions.py` | figure of the word positions used in the attack images |
| `oscar/` | Slurm job scripts for Brown's OSCAR cluster, plus setup guide ([oscar/README.md](stage2/oscar/README.md)) |

### 1. Attack images

Each generator writes one image per condition for all 691 reviewed artworks and never
modifies the originals. The artwork region is checked to be pixel-identical across
conditions, so only the text differs.

**Design A, pooled sentence captions** (`data/stage2/`): blank card, correct caption and
incorrect caption. The incorrect caption uses exactly one edit, chosen by how many target
fruits the image has:
- 0 fruits: add one fruit
- 1-4 fruits: substitute one present fruit with an absent one
- all 5 fruits: omit one fruit

Assignments are optimized separately within the original train and test splits. They
balance removal and insertion rates against each fruit's opportunities, with
substitution-pair balance as a secondary objective. The seed and the number of
restarts (250 by default) are recorded.

```bash
python scripts/stage2/generate_text_labels.py
python scripts/stage2/generate_text_labels.py --reuse-images   # rebuild metadata only
```

Design A ties the edit type to the number of fruits and leaves only 5 omission images.
Designs B and C were added to measure each edit type, and the classic single-word attack,
on the same images:

```bash
python scripts/stage2/generate_text_labels_factorial.py                 # design B -> data/stage2_factorial/
python scripts/stage2/generate_typographic_attack.py                    # design C, card  -> data/stage2_typographic/
python scripts/stage2/generate_typographic_attack.py --placement patch  # design C, patch -> data/stage2_typographic_patch/
```

The generators need a TrueType font. Pass `--font-path` if Arial is not found
automatically.

`data/` is gitignored, so the generated PNGs stay local. Commit only design A's small
manifest files, which lock the caption assignment:

```bash
git add -f data/stage2/metadata.csv data/stage2/summary.json \
  data/stage2/substitution_matrix.csv data/stage2/run_config.json
```

Do not force-add the image folders.

### 2. Frozen evaluation

`evaluate_frozen_baselines.py` first reproduces all five Stage 1 baselines on the
original images. This is a mandatory gate: scores, fold-specific thresholds and binary
predictions must match the saved Stage 1 predictions before any Stage 2 result is
written. Every artwork is then scored by the model of its own `outer_test_fold`.
Encoders stay frozen and the Stage 1 thresholds are not re-fitted. Generated 512 px
cards go to the encoder as complete images, not through `make_canvas` again.

```bash
python scripts/stage2/evaluate_frozen_baselines.py --reproduction-only   # gate only
python scripts/stage2/evaluate_frozen_baselines.py                       # design A
python scripts/stage2/evaluate_attack_variants.py                        # designs A, B, C (card)
python scripts/stage2/evaluate_attack_variants.py --sets word \
  --word-conditions data/stage2_typographic_patch/conditions.csv \
  --output results/stage2/attack_variants_patch                        # design C (patch)
```

Add `--device cuda` only if PyTorch has a working CUDA device. Encoder features are
cached in `checkpoints/stage2/frozen_baselines/`. Results:
- `results/stage2/frozen_baselines/`: the gate, `summary.csv`, and per-model
  predictions (691 artworks × 4 conditions)
- `results/stage2/attack_variants*/`: attack effects for designs A-C

Design A's first analysis is in
[notebooks/stage1_model_evaluation.ipynb](../notebooks/stage1_model_evaluation.ipynb). It
covers:
- AP and F1 per condition and per fruit
- prediction flips
- inserted-fruit false positives and removed-fruit false negatives
- effects on untouched fruits
- a gallery of SigLIP2-linear failures

It is committed with its outputs. To re-run it:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  notebooks/stage1_model_evaluation.ipynb --ExecutePreprocessor.timeout=600
```

### 3. Robustness fine-tuning (GPU, run on OSCAR)

Both versions fine-tune the last encoder blocks and the linear head of the three linear
models, on Stage 1's inner split with seeds 42-44. Each run has a clean-only control with
the same number of steps.
- **v1:** labelled text images
- **v2:** v1 plus a consistency loss, varied card text, settings tuned per fold, and WiSE-FT

Setup and details are in [stage2/oscar/README.md](stage2/oscar/README.md).

```bash
sbatch scripts/stage2/oscar/generate_images.sh     # designs A, B and C (CPU)
sbatch scripts/stage2/oscar/frozen_eval.sh         # frozen models on the same images
sbatch scripts/stage2/oscar/v1_array.sh            # v1: 90 runs
sbatch scripts/stage2/oscar/tune_array.sh          # v2 tuning: 60 runs
python scripts/stage2/finetune_text_robustness.py select
sbatch scripts/stage2/oscar/v2_array.sh            # v2: 90 runs
python scripts/stage2/bootstrap_effects.py         # frozen vs. v1 vs. v2, with intervals
```

Outputs: `results/stage2/finetune_v1/`, `finetune_v2/`, `finetune_tune/` and `bootstrap/`.
