# Fruit Recognition in Historical Artworks

CSCI 2470 · Brown University · Fall 2026

We study fruit recognition in historical artworks, and how robust it is to typographic
attacks: fruit names written on the image.

## Start here

The reviewed dataset contains 691 paintings across five fruit classes (apple, pear, peach,
grapes, lemon).

### Stage 1 · Clean-image baselines

The fixed split has 494 training, 120 validation and 77 test images; the main results use
grouped five-fold cross-validation over all 691.

| To find | Open |
|---|---|
| Grouped five-fold scores across 691 paintings | [Main results](results/summary.csv) |
| Fixed-split scores for six configurations | [Test results](results/stage1/README.md) |
| All five fruit predictions for each painting | [SigLIP 2 Linear test predictions](results/stage1/siglip2/linear/test_predictions.csv) |
| Final labels and image assignments | [Reviewed JSON](data/processed/fruit_691/labels_reviewed.json) · [Split CSV](data/processed/fruit_691/stage1/splits.csv) |
| Model code, reproduction instructions and earlier experiments | [Stage 1 project guide](docs/stage1.md) |

### Stage 2 · Typographic attacks and robustness fine-tuning

| To find | Open |
|---|---|
| Results, headline conclusions and future extensions | [Stage 2 results](results/stage2/README_stage2_results.md) |
| Attack effects with 95% confidence intervals | [effects_ci.csv](results/stage2/bootstrap/effects_ci.csv) · [differences_ci.csv](results/stage2/bootstrap/differences_ci.csv) |
| Clean accuracy before and after fine-tuning | [clean_ci.csv](results/stage2/bootstrap/clean_ci.csv) |
| Scripts, attack designs and reproduction commands | [Scripts guide](scripts/README.md) |
| GPU setup and job scripts (Brown OSCAR) | [OSCAR guide](scripts/stage2/oscar/README.md) |

**Key findings:**
- **Vision-language models read the text and are fooled by it.** Writing an absent
  fruit's name on the image makes SigLIP 2 predict it 42–45 percentage points more often,
  and CLIP zero-shot 31–37 points more often.
- **DINOv3, trained on images only, is unaffected.**
- **Fine-tuning on text images (v2) almost removes the attack.** For SigLIP 2 the effect
  falls from +45 to +1.5 points. The improvement also holds for text in an unseen position
  and an unseen format, and clean accuracy is not hurt.

## Overview

This project investigates fruit recognition in historical artworks and the robustness of
pretrained vision models to misleading text embedded in images. We ask whether
museum-style labels cause models to falsely recognize absent fruits, or to miss fruits
that are actually present.

## Research Questions

1. How well do pretrained vision models recognize fruits in historical artworks?
2. How do misleading text labels affect model predictions?
3. How does robustness vary across pretrained models and classification methods?
4. Can training with text images reduce interference from misleading labels?

## Dataset

We use the ODOR (Object Detection for Olfactory References) dataset, which contains
historical artwork images with object-level annotations:
https://huggingface.co/datasets/biglam/odor-olfactory-artwork-detection

Reviewed image-level labels are included. Download and extract the original images using
the setup instructions below.

## Models and Methods

Encoders:
- CLIP
- SigLIP 2
- DINOv3

Stage 1 (clean images):
- zero-shot classification (CLIP, SigLIP 2)
- linear probing on frozen features (all three)

Stage 2 (images with text):
- **Attack images**, with the artwork pixel-identical across conditions:
  - no card, or a blank card below the artwork
  - correct and incorrect sentence captions on the card
  - a single fruit name on the card, or on a patch over the artwork
- **Frozen evaluation:** every Stage 1 model on every condition. The attack effect is the
  change in how often the edited fruit is predicted.
- **Robustness fine-tuning** of the linear models: the last encoder blocks plus the head,
  trained on card-word images labelled with the true fruits.
  - **v1:** labelled text images
  - **v2:** v1 plus a consistency loss, varied text and per-fold tuning
  - each version is compared with a clean-only control trained for the same number of
    steps

## Repository Structure

| Directory | Purpose |
|---|---|
| [scripts/data_preparation](scripts/data_preparation) | Dataset download, extraction and review merging |
| [scripts/stage1](scripts/stage1) | Stage 1 baselines, grouped evaluation and supplementary experiments |
| [scripts/stage2](scripts/stage2) | Attack image generation, frozen evaluation, fine-tuning, bootstrap intervals |
| [scripts/archive](scripts/archive) | Historical scripts and supporting artifacts |
| [data/processed/fruit_691](data/processed/fruit_691) | Current reviewed labels and fixed split |
| [results/stage1](results/stage1) | Stage 1 predictions, trained heads and experiment reports |
| [results/stage2](results/stage2) | Stage 2 frozen evaluations, fine-tuning runs and confidence intervals |
| [docs](docs) | Project documentation and review galleries |

## Setup

Run the following commands from the repository root. The code was run with
**Python 3.11**.

### Create a Python environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

`transformers` and `timm` are pinned on purpose: newer `transformers` versions change
CLIP's feature size and break the saved Stage 1 heads. For a GPU with a recent driver
(for example on OSCAR), install PyTorch's CUDA 12.8 build first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### Download ODOR

```bash
python scripts/data_preparation/data_download.py
```

This downloads the dataset card and four Parquet files containing the original images and
annotations to `data/raw/odor/`.

### Extract the review candidates

```bash
python scripts/data_preparation/data_extract_complete.py
```

This extracts 691 full images and writes `labels.json` under `data/processed/fruit_691/`.
Sampling uses seed 42. The pool contains:

- `main`: 586 images with at least one target fruit annotation.
- `generic_fruit`: 55 additional images with generic `fruit` annotations.
- `other_fruit`: 30 sampled images with other fruit annotations.
- `similar_scene`: 20 sampled vegetable or similar still-life images.

The target classes are apple, pear, peach, grapes, and lemon. All 691 images have been
manually reviewed; the extra 50 images are negative candidates, not confirmed negatives.
Source train/test assignments are preserved and are not final cross-validation splits.

To separately extract only the 586 primary candidates, optionally run:

```bash
python scripts/data_preparation/data_extract.py
```

This optional command writes to `data/processed/fruit_586/`. It is not required before
running `data_extract_complete.py`.

```text
data/
  raw/odor/
    README.md
    data/                     # Four downloaded Parquet files
  processed/
    fruit_586/                # Optional primary candidate extraction
    fruit_691/
      images/
        main/
        generic_fruit/
        other_fruit/
        similar_scene/
      labels.json
```

See [Data preparation](docs/data_preparation.md) for the preparation record. The reviewed
JSON and split files are tracked. Run the scripts locally to obtain the original images.
Reproduction assumes the same source dataset version.

### Merge the four manual reviews

The labels were reviewed by hand, so this step cannot be redone automatically; the review
files and the merged result are tracked. After extracting the 691 review candidates, run:

```bash
python scripts/data_preparation/merge_reviewed_labels.py
```

The script joins the four JSON files in `data/reviews/` by image `key`, checks that each
image has exactly one review, and applies the team's label decisions for four groups of
similar images and five confirmed pear corrections. It writes
`data/processed/fruit_691/labels_reviewed.json`.

Use `targets` for the final binary labels in `class_order`. The output also includes
`original_targets`, `reviewed_labels`, and `reviewed_by`. Image paths remain relative to
`data/processed/fruit_691/`.

### Run Stage 1 and Stage 2

Stage 1 and Stage 2 commands are listed in the [Scripts guide](scripts/README.md). Stage 2
fine-tuning needs a GPU; it was run on Brown's OSCAR cluster
([OSCAR guide](scripts/stage2/oscar/README.md)).

## Project Status

- **Stage 1:** clean-image baselines evaluated with grouped five-fold cross-validation and
  on the fixed test split.
- **Stage 2:**
  - typographic attacks evaluated on all five frozen baselines
  - robustness fine-tuning (v1, v2) evaluated with 3 seeds and bootstrap confidence
    intervals

## Team

Carrie Deng,
Yitong Peng,
Yumeng Peng,
Xinxin Zhou

## References

- ODOR dataset: https://huggingface.co/datasets/biglam/odor-olfactory-artwork-detection
- CLIP: https://arxiv.org/abs/2103.00020
- SigLIP 2: https://arxiv.org/abs/2502.14786
- DINOv3: https://arxiv.org/abs/2508.10104
- SCAM: https://arxiv.org/abs/2504.04893
- Typographic attacks (Goh et al., 2021, Multimodal Neurons): https://distill.pub/2021/multimodal-neurons/
- WiSE-FT (Wortsman et al., 2022): https://arxiv.org/abs/2109.01903

## Note
Claude Opus 5.5 was used to debug during code development.