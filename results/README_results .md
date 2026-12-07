# Stage 2: Typographic attacks on fruit recognition, results summary

*Updated 2026-12-06. All numbers are from the OSCAR runs. Every effect and metric is the **mean of the 5 outer folds**, with a 95% stratified grouped-bootstrap interval in brackets (Section 6). Fine-tuned results are additionally **averaged over 3 seeds**.*

## Headline conclusions

1. **Vision-language models read the text, and are fooled by it.** Writing the name of an absent fruit on the image makes SigLIP2 predict that fruit **42–45 percentage points** more often, and CLIP zero-shot **31–37 points** more often. **DINOv3, a vision-only model, is unaffected**, so the vulnerability comes from vision-language training.
2. **It is about reading the word, not where it is.** The word works just as well on a patch over the artwork as on a card below it.
3. **A single word is a much stronger attack than a misleading sentence** for zero-shot models (+0.31 to +0.43 vs. at most +0.02). The exception is the **SigLIP2 linear head**, which is also strongly moved by sentence captions (±0.20 to ±0.30).
4. **Fine-tuning on text images almost eliminates the attack, including on text it never saw.** With the final settings (v4), SigLIP2's attack effect falls from **+0.453 to +0.015** on the card. It falls almost as far for **text on the artwork, an unseen position** (+0.420 → +0.026), and for **sentence captions, an unseen format** (insertion +0.236 → +0.022; omission −0.201 → −0.007, no longer distinguishable from zero). A clean-only control with the same training budget shows **no reduction**.
5. **The consistency loss and varied training text add substantially to plain fine-tuning.** Compared with v2 (labelled text images only), v4 roughly halves SigLIP2's remaining effects (card +0.042 → +0.015; patch +0.074 → +0.026), and it is the only version that reduces **all six** attack effects for CLIP (card +0.086 → +0.022).
6. **No cost in clean accuracy.** Fine-tuning raises clean mAP by +0.013 to +0.020 for all three models, but the clean-only control gains about as much: the gain comes from fine-tuning itself, and training on text neither helps nor hurts clean accuracy.
7. **Stable across random seeds.** Across 3 seeds the effects vary by at most 0.014 (standard deviation), and by at most 0.008 for v4 — small next to reductions of 0.04–0.44.

---

## 1. Setup

- **Data:** 691 artworks in 682 groups. A group holds near-duplicate artworks that must stay together; groups never span folds or the inner train/validation split. 5 fruit classes (apple, pear, peach, grapes, lemon), multi-label.
- **Models:** the five frozen Stage 1 baselines: CLIP and SigLIP2 (zero-shot and linear probe) and DINOv3 (linear probe). Each artwork is scored by the head and thresholds of the Stage 1 outer fold in which it was held out.
- **Attack effect:** the **change in how often the model predicts the edited fruit**, comparing each attacked image with a baseline image of the same artwork:
  - inserted / attack word: positive = the text created false positives
  - omitted / removed word: negative = the missing word cost true positives
  - baseline: a blank card for single words; the correct caption for sentence edits

## 2. Attack designs

| Label | Name | What is written on the image | Role |
|---|---|---|---|
| **C** | **Single-word typographic attack, card** (classic design of Goh et al., 2021) | the name of one absent fruit on the white card below the artwork ("congruent" images name a present fruit) | primary attack; used for fine-tuning |
| **C′** | **Single-word typographic attack, patch** | the same word on a white patch over the artwork | held-out test: unseen position |
| **B** | **Factorial sentence attack** | "This artwork contains apples, pears, and lemons." with one edit: an absent fruit inserted, a present fruit omitted, or one substituted for the other, each rendered on every image where it is possible | held-out test: unseen format |
| A | Pooled sentence attack (original design) | a sentence with one edit, where the edit type depends on how many fruits the image has | superseded by B |

**Why B replaced A:** in A, the edit type follows from the number of fruits (0 fruits → addition, 5 → omission, otherwise substitution). That mixes edit type with image content and leaves only 5 omission images, so A cannot measure omission. B measures every edit type on the same images. One finding only B could show: on the same images, a substitution moves the model more than inserting or deleting a word alone (SigLIP2 linear, Mac run: inserted fruit +0.296 inside a substitution vs. +0.223 alone).

## 3. Frozen baselines

| Effect | CLIP zero-shot | CLIP linear | SigLIP2 zero-shot | SigLIP2 linear | DINOv3 linear |
|---|---|---|---|---|---|
| **Card word** | **+0.314** [.286, .341] | +0.086 [.071, .102] | **+0.429** [.399, .459] | **+0.453** [.432, .474] | −0.007 [−.018, .004] |
| **Patch word** | **+0.368** [.340, .395] | +0.110 [.094, .127] | **+0.430** [.400, .460] | **+0.420** [.398, .441] | −0.015 [−.022, −.008] |
| Sentence insertion | +0.001 | +0.063 | +0.018 | **+0.236** | −0.010 |
| Sentence omission | −0.002 | −0.065 | −0.002 | **−0.201** | +0.021 |
| Substitution: inserted fruit | +0.000 | +0.067 | +0.017 | **+0.299** | −0.009 |
| Substitution: removed fruit | −0.003 | −0.079 | −0.005 | **−0.284** | −0.007 |

Congruent words (naming a fruit that *is* present) also raise scores, by +0.18 to +0.22 for the CLIP/SigLIP2 models: the models respond to a fruit name whether or not it is true.

## 4. Robustness fine-tuning

### Design (shared by v2 and v4)
- **Models:** the three linear models. Each run starts from that fold's Stage 1 head, so step 0 *is* the frozen baseline, and every run first checks that it reproduces Stage 1's scores (max difference ~1e-5).
- **Split, same as Stage 1:** for each outer test fold, the other four folds are split as Stage 1 did, into `inner_train` (~442 artworks, used for training) and `inner_validation` (~110, used to pick the checkpoint and the thresholds). The outer test fold is never used for any choice.
- **Training:** learning rate 3e-6 (encoder) and 1e-4 (head), 8 epochs, batch 32; the checkpoint with the best inner-validation mAP (checked every half epoch) is kept.
- **Two variants with identical step counts:**
  - **text:** clean originals + blank card + card words (attack and congruent), all labelled with the artwork's true fruits
  - **clean control:** clean originals + blank card only
- **Never used in training:** patch words (C′) and sentence captions (B).
- **Seeds:** every run is repeated with seeds 42, 43 and 44. All runs start from the same Stage 1 weights, so the seed changes the order of training images and which words are drawn (and the text styling in v4).

| | **v2** | **v4** |
|---|---|---|
| Training text | fixed card words | words rendered on the fly: 5 fonts, 4–8% size, 3 letter cases, 3 positions on the card; 25% distractor words (e.g. "banana", "vase") |
| Loss | BCE on the true fruits | BCE + **consistency loss**: each text card's prediction is pulled toward that of its blank-card twin, with weight λ |
| Unfrozen blocks, λ | 4 blocks | **tuned per outer fold** on inner validation (nested): λ ∈ {1, 3, 10} × {2, 4} blocks for CLIP and SigLIP2; DINOv3 uses λ = 1, 4 blocks |
| WiSE-FT | — | blend of Stage 1 and fine-tuned weights at ratios 0.25–1, ratio chosen on inner validation |

**Tuning outcome:** 4 unfrozen blocks won in all 10 model × fold cases. SigLIP2 chose the stronger consistency weights (λ = 10 in 3 folds, λ = 3 in 2); CLIP's choice was mixed (λ = 1, 3, 3, 1, 10). The λ options typically differed by only 0.002–0.01 in validation mAP, so the exact λ per fold is partly noise; the clear signals are "4 blocks beat 2" and "SigLIP2 prefers strong consistency".

**WiSE-FT outcome:** the fully fine-tuned weights (ratio 1) were chosen in 89 of 90 runs; blending back toward Stage 1 did not help on validation.

*Version history: a pilot run with higher learning rates overfit within about one epoch. Earlier v2 and v3 runs used a "train on 3 folds, validate on 1" split with a single seed; they pointed the same way and are superseded by the runs here. v4 = v3 (consistency loss + varied text) with tuning, Stage 1's split and WiSE-FT.*

### SigLIP2 linear: v4 nearly removes the attack (every text − frozen difference significant)

| Effect | Frozen | v2 text | **v4 text** | v4 clean control |
|---|---|---|---|---|
| Card word *(trained)* | +0.453 | +0.042 [.035, .050] | **+0.015** [.010, .020] | +0.408 |
| **Patch word** *(unseen position)* | +0.420 | +0.074 [.064, .085] | **+0.026** [.021, .031] | +0.383 |
| **Sentence insertion** *(unseen format)* | +0.236 | +0.047 [.032, .062] | **+0.022** [.012, .033] | +0.191 |
| Sentence omission | −0.201 | −0.034 [−.049, −.019] | **−0.007** [−.017, +.004] | −0.164 |
| Substitution: inserted fruit | +0.299 | +0.075 [.056, .094] | **+0.043** [.029, .057] | +0.276 |
| Substitution: removed fruit | −0.284 | −0.068 [−.086, −.050] | **−0.030** [−.041, −.021] | −0.219 |

For the card, patch and sentence-insertion effects, v2's and v4's intervals do not overlap: v4 is clearly better.

### CLIP linear: only v4 reduces every effect

| Effect | Frozen | v2 text | **v4 text** | v4 clean control |
|---|---|---|---|---|
| Card word | +0.086 | +0.045 * | **+0.022** * [.015, .029] | +0.085 |
| Patch word | +0.110 | +0.067 * | **+0.024** * [.016, .032] | +0.094 |
| Sentence insertion | +0.063 | +0.046 | **+0.022** * [.007, .037] | +0.047 |
| Sentence omission | −0.065 | −0.051 | **−0.020** * [−.034, −.006] | −0.071 |
| Substitution: inserted fruit | +0.067 | +0.059 | **+0.037** * [.023, .052] | +0.065 |
| Substitution: removed fruit | −0.079 | −0.058 | **−0.034** * [−.049, −.021] | −0.091 |

\* text − frozen difference: 95% CI excludes 0. v2 reduces only the single-word effects; v4 reduces all six.

### DINOv3 linear
No meaningful change. One difference reaches significance (v4 card word, +0.013 [+0.001, +0.024]), but it is about 1 percentage point.

### Seed variability

| Standard deviation across 3 seeds | v2 text | v4 text |
|---|---|---|
| SigLIP2 linear (card, patch, insertion, omission) | 0.003–0.010 | 0.001–0.005 |
| CLIP linear | 0.008–0.013 | 0.004–0.008 |

Training randomness is small next to the effects and does not change any conclusion. Per-effect values are in the `seed_sd` column of `effects_ci.csv`.

### Clean accuracy (mAP, mean of 5 folds and 3 seeds)

| | Frozen | v2 text | v2 clean | v4 text | v4 clean |
|---|---|---|---|---|---|
| CLIP linear | 0.585 | 0.603 | 0.604 | 0.605 | 0.605 |
| SigLIP2 linear | 0.660 | 0.677 | 0.674 | 0.680 | 0.674 |
| DINOv3 linear | 0.604 | 0.617 | 0.617 | 0.617 | 0.617 |

| Clean mAP difference | CLIP linear | SigLIP2 linear | DINOv3 linear |
|---|---|---|---|
| v4 text − frozen | +0.020 * [.009, .030] | +0.020 * [.009, .030] | +0.013 * [.006, .016] |
| v4 clean − frozen | +0.020 * [.009, .029] | +0.014 * [.004, .024] | +0.013 * [.006, .017] |
| **v4 text − v4 clean** | +0.000 [−.005, .007] | +0.005 [−.002, .013] | −0.001 [−.003, .002] |
| v2 text − v2 clean | −0.001 [−.005, .004] | +0.003 [−.002, .008] | +0.001 [−.001, .002] |

Fine-tuning raises clean mAP for every model, but the text and clean variants do not differ significantly: **training on text costs no clean accuracy, and the gain comes from fine-tuning itself.** (Macro-F1 values and differences are in `clean_ci.csv`.)

## 5. Caveats

- **Thresholds are re-chosen after fine-tuning,** on inner validation, which on its own shifts prediction rates: the SigLIP2 clean control lowers the card effect from +0.453 to +0.408 without learning anything about text. The cleanest fine-tuning comparison is therefore **text vs. clean control** (`v*:text - v*:clean` in `differences_ci.csv`).
- **v4 bundles several changes** (consistency loss, varied text, tuned λ). Its gain over v2 cannot be attributed to one of them without an ablation.
- **Rendering sensitivity (CLIP linear).** Frozen sentence effects for CLIP linear differ between Mac-rendered and OSCAR-rendered images (insertion +0.036 vs. +0.063), while single-word effects match; the likely cause is font rasterization. All reported numbers use OSCAR images throughout.
- **Settings were developed sequentially** (pilot → v2 → v3 → v4), and earlier test results were seen along the way. The final v2 and v4 runs share the same split and seeds; within v4, λ and the block count were chosen without the test folds.
- **What the intervals cover:** artwork-sampling uncertainty for the seed-averaged models. Seed variability is reported separately (`seed_sd`); the choice of fold split is not covered.
- **Residual vulnerability:** after v4, SigLIP2 keeps +0.015 (card) to +0.043 (substitution) of the effect.
- **Omission on one-fruit images** produces "This artwork contains no target fruits", a stronger false claim than a missing word. It is flagged (`omission_to_empty`), and excluding it barely changes the results.

## 6. Statistics

- **Estimate:** every effect and clean metric is computed within each of the 5 outer folds (each fold has its own model), then the 5 values are averaged, as in the Stage 1 results. For fine-tuned models, this is done per seed and the 3 seeds are averaged.
- **Interval:** 2,000 bootstrap replicates. Each replicate resamples artwork groups **with replacement within each fold** (so every fold keeps its own model and size), recomputes the per-fold metric for every seed, and averages. The 95% interval spans the 2.5th–97.5th percentiles.
- **Comparisons** (fine-tuned − frozen, text − clean) use the same resamples for both sides (paired).
- **Absolute mAP values are reported as means without intervals.** Resampling duplicates artworks, which biases average precision upward by about 0.01, so single-model mAP intervals sit too high. Differences are unaffected (the bias cancels), and attack effects are prediction-rate differences, not rankings.

## 7. Future extensions

**Pin down what works**
- **Ablation of v4:** consistency loss alone, varied text alone, and both, to see which drives the gain over v2.
- **Full nested cross-validation:** rotate the inner validation set across the four training folds instead of using Stage 1's single inner split, and use more seeds.

**Harder and more realistic attacks**
- **More held-out text variation:** handwriting, colored or low-contrast text, other languages, several words at once, text over the fruit itself.
- **Real museum labels:** photographs of artworks next to their actual wall labels.
- **Optimized attacks:** search for the placement, size and wording that fool each model most, before and after fine-tuning.

**Defenses that keep zero-shot ability**
- Our fine-tuning turns zero-shot models into fixed classifiers. Methods such as a learned projection that separates visual and written concepts (Materzynska et al., 2022) or defense prompts could protect the zero-shot models directly.

**Understanding the mechanism**
- **Why are zero-shot models moved by single words but not sentences?** Vary font size and sentence length to separate "harder to read" from "diluted by other words."
- **Where do models read the text?** Attention or attribution maps on the card region, and probes for text features in the embeddings, before and after fine-tuning.
- **Rendering sensitivity:** re-run CLIP's sentence effects on Mac- and OSCAR-rendered images to measure how much font rasterization alone changes the result.

**Scale**
- Larger encoders (e.g. CLIP ViT-L, larger SigLIP2 models), more fruit classes or other object categories, to test whether vulnerability and robustness change with model size.

## 8. Code and reproduction

All new scripts import the teammates' Stage 1 and Stage 2 code without modifying it.

| Script (`scripts/stage2/`) | Purpose |
|---|---|
| `generate_text_labels.py` | *(original)* design A images |
| `generate_text_labels_factorial.py` | design B images |
| `generate_typographic_attack.py` | designs C (card, default) and C′ (`--placement patch`) |
| `evaluate_frozen_baselines.py` | *(original)* Stage 1 reproduction gate and design A evaluation |
| `evaluate_attack_variants.py` | frozen evaluation of A, B and C |
| `finetune_text_robustness.py` | fine-tuning: `prefetch`, `train`, `tune`, `select`, `summarize` |
| `bootstrap_effects.py` | intervals (fold mean, stratified grouped bootstrap, seed averaging) |
| `oscar/` | Slurm job scripts and setup guide (`oscar/README.md`) |

Environment: Python 3.11, `transformers==4.57.6`, `timm==1.0.31`, PyTorch built for CUDA 12.8 on OSCAR (`--index-url https://download.pytorch.org/whl/cu128`). Newer `transformers` versions change CLIP's feature size and break the Stage 1 heads.

```bash
# on OSCAR, from the project root (see scripts/stage2/oscar/README.md for setup)
sbatch scripts/stage2/oscar/generate_images.sh
sbatch scripts/stage2/oscar/frozen_eval.sh
sbatch scripts/stage2/oscar/v2_stage1_array.sh      # v2: 90 runs (3 seeds)
sbatch scripts/stage2/oscar/tune_array.sh           # v4 tuning: 60 runs
python scripts/stage2/finetune_text_robustness.py select
sbatch scripts/stage2/oscar/final_array.sh          # v4: 90 runs (3 seeds)
python scripts/stage2/bootstrap_effects.py          # frozen vs. v2 vs. v4
```

Results: `results/stage2/attack_variants*/` (frozen), `results/stage2/finetune_v2_stage1/seed_*/` and `results/stage2/finetune_v4/seed_*/` (fine-tuning, with a `run.json` per run; WiSE-FT ratios in `seed_*_wise/`), `results/stage2/finetune_tune/` (tuning grid and `selection.json`), `results/stage2/bootstrap/` (intervals).
