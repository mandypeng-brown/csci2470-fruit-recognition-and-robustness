# Stage 2 text-label generation

Run from the project root after `data/processed/fruit_691/labels_reviewed.json`
and `results/stage1/grouped_oof/folds.csv` are available:

```powershell
.\.venv\python.exe scripts\stage2\generate_text_labels.py
```

The text-label generator creates one blank, correct-label, and incorrect-label image for
each of the 691 reviewed originals under `data/stage2/`. It does not copy or
modify the original images.

Incorrect captions use exactly one edit:

- zero target fruits: add one target fruit;
- one to four target fruits: substitute one present fruit with one absent fruit;
- all five target fruits: omit one target fruit.

Assignments are optimized separately within the original `train` and `test`
source splits. The primary objective balances removal and insertion rates
relative to each fruit's legal opportunities; substitution-pair rates are a
secondary objective. The random seed and number of optimization restarts are
configurable and recorded (250 restarts by default).

Outputs:

```text
data/stage2/
  blank_card/
  correct_label/
  incorrect_label/
  metadata.csv
  substitution_matrix.csv
  summary.json
  run_config.json
```

The repository ignores `data/`, so the 2,073 generated PNG files remain local.
The four lightweight manifest/report files should be committed to lock the
caption assignment and generation configuration. Add only those files with:

```powershell
git add -f data/stage2/metadata.csv `
  data/stage2/summary.json `
  data/stage2/substitution_matrix.csv `
  data/stage2/run_config.json
```

Do not force-add the three condition image directories.

The renderer uses a fixed global font size and wrapping rule. It validates
that the artwork region is pixel-identical across the three generated
conditions for every source image.

If all condition images already exist and only the metadata/report files need
to be rebuilt, validate and reuse the existing images with:

```powershell
.\.venv\python.exe scripts\stage2\generate_text_labels.py --reuse-images
```

## Frozen Stage 1 baseline evaluation

`evaluate_frozen_baselines.py` first reproduces all five saved Stage 1 grouped
OOF baselines on the original images. This is a mandatory gate: scores,
fold-specific thresholds, and binary predictions must agree with the saved
Stage 1 predictions before any Stage 2 result is written.

After the gate passes, the script evaluates Original, Blank, Correct, and
Incorrect as paired conditions. Every artwork uses its saved `outer_test_fold`,
the corresponding fold-specific linear head (where applicable), and the
original Stage 1 thresholds. Encoders remain frozen and thresholds are never
recalibrated. Generated 512 px cards are passed to the encoder as complete
images and are not put through `make_canvas` a second time.

Run the reproduction gate by itself first:

```powershell
.\.venv\python.exe scripts\stage2\evaluate_frozen_baselines.py --reproduction-only
```

Then run all paired conditions (the original encodings are cached and reused):

```powershell
.\.venv\python.exe scripts\stage2\evaluate_frozen_baselines.py
```

Use `--device cuda` only when the installed PyTorch build and machine provide a
working CUDA device. Encoder features and zero-shot scores are cached under
`checkpoints/stage2/frozen_baselines/`. Results are written to:

```text
results/stage2/frozen_baselines/
  reproduction.json
  run_config.json
  fold_metrics.csv
  summary.csv
  clip_zero_shot/predictions.csv
  clip_linear/predictions.csv
  siglip2_zero_shot/predictions.csv
  siglip2_linear/predictions.csv
  dinov3_linear/predictions.csv
```

Each model prediction file has 2,764 rows: 691 artworks times four paired
conditions. It retains the ground truth, raw per-class scores, saved thresholds,
binary predictions, and incorrect-caption operation metadata.

## Analysis notebook

[`notebooks/stage1_model_evaluation.ipynb`](../../notebooks/stage1_model_evaluation.ipynb)
reads the saved predictions and provides the initial robustness analysis:

- overall and per-fruit AP/F1 across all four conditions;
- paired score shifts and prediction flips;
- targeted inserted-fruit false positives and removed-fruit false negatives;
- separate substitution, addition, and omission summaries;
- collateral effects on untouched fruits;
- a visual gallery of high-impact SigLIP2-linear failure cases.

The committed notebook includes its executed outputs. To reproduce it from the
repository root after generating the predictions, run:

```powershell
.\.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace `
  notebooks\stage1_model_evaluation.ipynb `
  --ExecutePreprocessor.timeout=600
```
