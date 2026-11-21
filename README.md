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
- `src/`: Reusable Python code
- `data/`: Local datasets and processed files (not tracked)
- `outputs/`: Local experiment outputs (not tracked)
- `docs/`: Project documentation and presentation materials

## Setup

1. Clone this repository.
2. Create and activate a Python environment.
3. Install dependencies from `requirements.txt`.
4. Download the ODOR dataset following its official
   instructions and store it under `data/`.

Setup instructions will be updated as implementation
progresses.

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
