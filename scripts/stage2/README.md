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
