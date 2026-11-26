# csci2470-fruit-recognition-and-robustness
CSCI 2470 Final Project: Fruit recognition and robustness to typographic attacks in historical artworks.


# Fruit Recognition in Historical Artworks:
# Robustness to Typographic Attacks

CSCI 2470: Deep Learning — Fall 2026  
Brown University

## Overview

This project investigates fruit recognition in historical
artworks and the robustness of pretrained vision models to
misleading text embedded in images.

We aim to understand whether museum-style labels cause
models to falsely recognize absent fruits or fail to
recognize fruits that are actually present.

## Research Questions

1. How well do pretrained vision models recognize fruits
   in historical artworks?
2. How do misleading text labels affect model predictions?
3. How does robustness vary across pretrained models and
   classification methods?
4. Can text augmentation during training reduce
   interference from misleading labels?

## Dataset

We use the ODOR (Object Detection for Olfactory References)
dataset, which contains historical artwork images with
object-level annotations.

Dataset:
https://huggingface.co/datasets/biglam/odor-olfactory-artwork-detection

We plan to select fruit categories and construct
image-level multilabel annotations.

The dataset is not included in this repository.

## Models and Methods

Models under consideration:
- CLIP
- SigLIP 2
- DINOv3

Planned methods:
- Zero-shot classification
- Standard linear probing
- Text-augmented linear probing

We will evaluate model predictions under four conditions:
- No label card
- Blank label card
- Correct fruit label
- Incorrect fruit label

The experimental design is subject to further refinement.

## Repository Structure

- `notebooks/`: Exploratory analysis and experiments
- `code/`: Dataset download and extraction scripts
- `data/`: Local datasets and processed files
- `outputs/`: Local experiment outputs
- `docs/`: Project documentation and presentation materials

## Setup

Run the following commands from the repository root.

### Create a Python environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

### Download ODOR

```bash
python code/data_download.py
```

This downloads the dataset card and four Parquet files containing the
original images and annotations to `data/raw/odor/`.

### Extract the review candidates

```bash
python code/data_extract_complete.py
```

This extracts 691 full images and writes `labels.json` under
`data/processed/fruit_691/`. Sampling uses seed 42. The pool contains:

- `main`: 586 images with at least one target fruit annotation.
- `generic_fruit`: 55 additional images with generic `fruit` annotations.
- `other_fruit`: 30 sampled images with other fruit annotations.
- `similar_scene`: 20 sampled vegetable or similar still-life images.

The target classes are apple, pear, peach, grapes, and lemon. All images
require manual verification; the extra 50 images are negative candidates,
not confirmed negatives. Source train/test assignments are preserved and
are not final cross-validation splits.

To separately extract only the 586 primary candidates, optionally run:

```bash
python code/data_extract.py
```

This optional command writes to `data/processed/fruit_586/`. It is not
required before running `data_extract_complete.py`.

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

See [Data preparation](docs/data_preparation.md) for the preparation record.
The `data/` directory is excluded from Git; collaborators should run the
scripts locally. Reproduction assumes the same source dataset version.

### Merge the four manual reviews

After extracting the 691 review candidates, run:

```bash
python code/merge_reviewed_labels.py
```

The script joins the four JSON files in `docs/reviews/` by image `key`,
checks that each image has exactly one review, and applies the team's
label decisions for four groups of similar images. It writes
`data/processed/fruit_691/labels_reviewed.json`.

Use `targets` for the final binary labels in `class_order`. The output
also includes `original_targets`, `reviewed_labels` (the individual
review before the team decisions), and `reviewed_by`. Image paths remain
relative to `data/processed/fruit_691/`.

## Project Status

Current phase: Dataset exploration and experimental design.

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
