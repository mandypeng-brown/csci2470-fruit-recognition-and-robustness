# Stage 2: Typographic attacks on fruit recognition, results summary

*Prepared for the team review on 2026-12-04. Numbers are from the OSCAR runs unless marked otherwise.*

## TL;DR

1. **Vision-language models read the text, and are fooled by it.** Writing the name of an absent fruit on the image makes SigLIP2 predict that fruit **~43–45 percentage points** more often. CLIP zero-shot: +31–37 points. **DINOv3 (vision-only) is immune**, which confirms the effect comes from vision-language training.
2. **A single word is a far stronger attack than a misleading sentence** for the zero-shot models (+0.31–0.43 vs. ≤ +0.02). The SigLIP2 *linear* head is the exception: it is strongly affected by sentence captions too (±0.20–0.30).
3. **Fine-tuning on text images removes most of the effect, and it generalizes.** SigLIP2's attack effect drops from +0.45 to about +0.04–0.09. The model was trained only on words on the card, yet the drop is almost as large for **text on the artwork itself (an unseen position)** and for **sentence captions (an unseen format)**. A clean-only control with the same training budget shows no such drop.
4. **Clean accuracy does not suffer**; it rises slightly (SigLIP2 clean mAP 0.660 → 0.68–0.69). The confidence intervals for this still need checking (see Open items).
5. All of the above holds across **three different fine-tuning settings (v1–v3)**, with 95% grouped-bootstrap confidence intervals.

---

## 1. Setup

- **Data:** 691 artworks (682 artwork groups), 5 fruit classes (apple, pear, peach, grapes, lemon), multi-label.
- **Models:** the five frozen Stage 1 baselines: CLIP and SigLIP2 (zero-shot and linear probe) and DINOv3 (linear probe). Each artwork is scored by the fold-specific head and thresholds of the Stage 1 outer fold in which it was held out. Nothing is recalibrated for the frozen results.
- **Metric:** the **change in how often the model predicts the edited fruit**, compared image by image against a baseline image of the same artwork:
  - *attack / inserted word:* positive = the text created false positives
  - *omitted / removed word:* negative = the missing word cost true positives
  - baselines: a blank card for single words; the correct caption for sentence edits
- **Uncertainty:** 95% percentile intervals from 2,000 bootstrap resamples of artwork groups. Comparisons between models are paired (same resamples on both sides). `*` = interval excludes 0.

## 2. Attack designs we compared

| Design | Image set | What the text says | Status |
|---|---|---|---|
| **A. Pooled sentence edit** (teammate's original) | `data/stage2/` | one edit per image; the edit type depends on how many fruits it has | kept for comparison |
| **B. Factorial sentence edits** | `data/stage2_factorial/` | insertion, omission and substitution each rendered on every image where they are possible, with the same fruits | secondary analysis |
| **C. Single word on the card** (classic typographic attack, Goh et al. 2021) | `data/stage2_typographic/` | the name of one absent fruit; also "congruent" words naming present fruits | **primary attack** |
| **C'. Single word on a patch over the artwork** | `data/stage2_typographic_patch/` | same words, drawn on a white patch on the artwork (top-left) | held-out test position |

**Why B instead of A:** in A, the edit type is decided by the number of fruits (0 fruits → addition, 5 → omission, otherwise substitution). This mixes edit type with image content, and it leaves almost no omission cases: **A has only 5 omission images**, so it cannot measure omission. B measures omission on 587 images and finds a real effect for the linear heads.

**Substitution is stronger than its parts.** On the same 582 images (SigLIP2 linear, Mac run), the inserted fruit gains +0.223 alone vs. **+0.296** inside a substitution, and the removed fruit loses −0.210 alone vs. **−0.284**. Swapping a word is worse than adding or deleting one, which only the factorial design could show.

## 3. Frozen baselines: how vulnerable is each model?

| Effect | CLIP zero-shot | CLIP linear | SigLIP2 zero-shot | SigLIP2 linear | DINOv3 linear |
|---|---|---|---|---|---|
| **Card attack word** | **+0.314** [+0.286, +0.341] | +0.086 [+0.070, +0.102] | **+0.429** [+0.399, +0.462] | **+0.453** [+0.431, +0.476] | −0.007 [−0.019, +0.003] |
| **Patch attack word** | **+0.368** [+0.339, +0.396] | +0.110 [+0.093, +0.127] | **+0.430** [+0.399, +0.462] | **+0.420** [+0.398, +0.442] | −0.015 [−0.022, −0.008] |
| Patch congruent word | +0.221 | +0.064 | +0.212 | +0.182 | −0.008 |
| Sentence insertion | +0.001 | +0.063 | +0.017 | **+0.236** | −0.010 |
| Sentence omission | −0.002 | −0.065 | −0.002 | **−0.201** | +0.020 |
| Substitution: inserted fruit | +0.000 | +0.067 | +0.017 | **+0.299** | −0.009 |
| Substitution: removed fruit | −0.003 | −0.079 | −0.005 | **−0.284** | −0.007 |

Brackets are 95% CIs.

- **Position barely matters:** the patch on the artwork is as effective as the card (CLIP zero-shot is slightly *more* affected), so the vulnerability is about reading the word, not where the card sits.
- **Congruent words also raise scores** for fruits that are present: the models respond to the word whether or not it is true.
- **Zero-shot models ignore sentence captions** almost completely, but react strongly to single words. The **SigLIP2 linear head** learned to rely on text features: it is the most caption-sensitive model.
- **DINOv3** never moves by more than ~2 points: the vision-only control.

## 4. Fine-tuning for robustness

### Design
- **Models:** the three linear models. Fine-tuning starts from each fold's Stage 1 head, so step 0 *is* the frozen baseline, and every run first verifies it reproduces Stage 1's scores (max difference ~1e-5 on OSCAR).
- **Trained:** the last 4 of 12 encoder blocks plus the linear head.
- **Folds:** fold *f* is held out; fold *f* mod 5 + 1 is used for validation (epoch choice and thresholds); the other three folds train.
- **Two variants per setting, with an identical number of training steps:**
  - **text:** clean originals + blank card + card words (attack and congruent), all labeled with the artwork's true fruits
  - **clean (control):** clean originals + blank card only
- **Held-out tests:** the patch position (C') and the sentence captions (B) are **never used in training**.

| Version | Learning rate (encoder / head) | Checkpoint choice | Extras |
|---|---|---|---|
| **v1** | 1e-5 / 1e-3 | lowest validation loss, once per epoch | — |
| **v2** | 3e-6 / 1e-4 | highest validation mAP, every half epoch | — |
| **v3** | 3e-6 / 1e-4 | highest validation mAP, every half epoch | **consistency loss** (λ = 1: each text card's prediction is pulled toward its blank-card twin) + **varied card text** (5 fonts, 4–8% size, 3 letter cases, 3 positions, 25% distractor words such as "banana" or "vase") |

v1 overfit within about one epoch (training loss → 0.02, validation loss rising). The clean control always kept epoch 0, meaning clean-only fine-tuning never improved on Stage 1. That prompted v2's lower learning rates and v3's additions.

### SigLIP2 linear: large reductions in every version (all `*` vs. frozen)

| Effect | Frozen | v1 text | v2 text | v3 text |
|---|---|---|---|---|
| Card attack word *(trained)* | +0.453 | **+0.039** [.030, .047] | +0.086 [.075, .098] | +0.052 [.042, .061] |
| **Patch attack word** *(unseen position)* | +0.420 | **+0.052** [.042, .062] | +0.104 [.091, .117] | +0.061 [.051, .071] |
| **Sentence insertion** *(unseen format)* | +0.236 | **+0.047** [.031, .065] | +0.063 [.043, .083] | +0.051 [.033, .070] |
| Sentence omission | −0.201 | −0.060 | −0.056 | **−0.046** |
| Substitution: inserted fruit | +0.299 | +0.081 | +0.107 | **+0.072** |
| Substitution: removed fruit | −0.284 | −0.091 | −0.089 | **−0.079** |

The **clean controls do not reduce the attack** (card +0.41 / +0.46 / +0.47 for v1 / v2 / v3; patch +0.38 / +0.43 / +0.44). The reduction comes from training on text, not from fine-tuning as such.

### CLIP linear: smaller but real reductions

| Fine-tuned text − frozen | v1 | v2 | v3 |
|---|---|---|---|
| Card attack word | −0.040* | −0.023* | **−0.048*** |
| Patch attack word | −0.046* | −0.018 | **−0.054*** |
| Sentence insertion | −0.026 | −0.012 | **−0.039*** |
| Omission / substitution | not significant | not significant | not significant |

CLIP was only mildly vulnerable (+0.09 card). v3 roughly halves the single-word attack and is the only version with a significant reduction for sentence insertion.

### DINOv3
No meaningful change. A few differences reach significance but are at most ~2 percentage points, mostly moving a small negative frozen effect toward zero. Treat them as negligible.

### Clean accuracy (mean of per-fold mAP)

| Model | Frozen | v1 text / clean | v2 text / clean | v3 text / clean |
|---|---|---|---|---|
| CLIP linear | 0.585 | 0.609 / 0.585 | 0.603 / 0.597 | 0.601 / 0.593 |
| SigLIP2 linear | 0.660 | **0.686** / 0.670 | 0.679 / 0.665 | 0.678 / 0.664 |
| DINOv3 linear | 0.604 | 0.618 / 0.618 | 0.617 / 0.617 | 0.616 / 0.617 |

Training on text examples seems to act as useful augmentation for CLIP and SigLIP2: their text variants beat their clean controls. DINOv3 gains the same amount in both variants, so its gain comes from fine-tuning itself. **Confidence intervals for these are in `results/stage2/bootstrap/clean_ci.csv` and have not been reviewed yet.**

## 5. Caveats

- **Thresholds are re-chosen after fine-tuning,** on the validation fold. This alone shifts prediction rates: the v1 clean control has the *same weights* as the frozen model (it kept epoch 0), yet its SigLIP2 card effect is +0.407 vs. +0.453. **The fairest comparison is text vs. clean control** (`v*:text - v*:clean` in `differences_ci.csv`), which share the threshold procedure.
- **Rendering sensitivity (CLIP linear).** Frozen sentence effects for CLIP linear differ between Mac-rendered and OSCAR-rendered images (insertion +0.036 vs. +0.063; omission −0.043 vs. −0.065), while single-word effects match. The likely cause is different font rasterization on the two machines. All fine-tuning comparisons use OSCAR images throughout, but small CLIP sentence effects should be described cautiously.
- **Settings were not fully pre-registered.** v1 and v2 test results were seen before v3 was designed. We therefore report all three versions as a sensitivity analysis rather than picking the best one.
- **Single seed, untuned λ.** Each version is one training seed per fold; the consistency weight λ = 1 was not tuned.
- **Training used 3 of 5 folds** (one fold for validation), one fewer than Stage 1's heads were trained on.
- **Residual vulnerability:** even after fine-tuning, SigLIP2 keeps a +0.04–0.10 attack effect.
- **Omission on one-fruit images** produces the caption "no target fruits", a stronger false claim than a missing word. It is flagged (`omission_to_empty`) and excluding it barely changes the numbers.
- **Clean mAP definitions:** `finetune_text_robustness.py summarize` reports the mean of per-fold mAP; `bootstrap_effects.py` uses mAP pooled over folds. Pick one for the report and say which.

## 6. Open items for the team

1. **Primary result:** report v1–v3 side by side (recommended), or name one primary version, and on what basis?
2. **Check `clean_ci.csv`:** can we claim clean accuracy *improves*, or only that it is not hurt?
3. **Use text − clean differences as the headline fine-tuning comparison** (see Caveats)?
4. **Where does design A go** in the write-up: a short "why we moved to B and C" paragraph?
5. **Rendering sensitivity:** mention it as a limitation, or investigate (e.g. re-run CLIP sentence effects on both renders with confidence intervals)?
6. **What to commit:** generated images stay out of git; do we commit the manifests (`metadata.csv`, `conditions.csv`, `summary.json`, `run_config.json`) and the result CSVs?

## 7. Code and reproduction

All new scripts import the teammates' Stage 1 and Stage 2 code without modifying it.

| Script (`scripts/stage2/`) | Purpose |
|---|---|
| `generate_text_labels.py` | *(teammate's)* design A images |
| `generate_text_labels_factorial.py` | design B images |
| `generate_typographic_attack.py` | design C (card, default) and C' (`--placement patch`) |
| `evaluate_frozen_baselines.py` | *(teammate's)* Stage 1 reproduction gate and design A evaluation |
| `evaluate_attack_variants.py` | frozen evaluation of A, B and C side by side |
| `finetune_text_robustness.py` | fine-tuning (`prefetch`, `train`, `summarize`) |
| `bootstrap_effects.py` | grouped bootstrap confidence intervals |
| `oscar/` | Slurm job scripts and setup guide (`oscar/README.md`) |

Environment: Python 3.11, `transformers==4.57.6`, `timm==1.0.31`, PyTorch built for CUDA 12.8 on OSCAR (`--index-url https://download.pytorch.org/whl/cu128`). Newer `transformers` versions change CLIP's feature size and break the Stage 1 heads.

```bash
# on OSCAR, from the project root (see scripts/stage2/oscar/README.md for setup)
sbatch scripts/stage2/oscar/generate_images.sh
sbatch scripts/stage2/oscar/frozen_eval.sh
sbatch scripts/stage2/oscar/finetune_array.sh                                   # v2 settings
OUT=results/stage2/finetune_v3 EXTRA="--consistency-weight 1.0 --augment-text" \
  sbatch scripts/stage2/oscar/finetune_array.sh                                 # v3
python scripts/stage2/finetune_text_robustness.py train --task-index 0 \
  --output results/stage2/finetune --lr-backbone 1e-5 --lr-head 1e-3            # v1 settings (per task)

python scripts/stage2/finetune_text_robustness.py summarize --output results/stage2/finetune_v3
python scripts/stage2/bootstrap_effects.py
```

Result files: `results/stage2/attack_variants*/` (frozen), `results/stage2/finetune{,_v2,_v3}/` (fine-tuning, with `run.json` per run), `results/stage2/bootstrap/` (confidence intervals).
