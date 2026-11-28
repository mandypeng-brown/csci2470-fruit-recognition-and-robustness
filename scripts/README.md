# Scripts

Run commands from the repository root.

- [data_preparation](data_preparation): download, extract and merge reviewed labels.
- [stage1](stage1): current grouped five-fold baselines and shared model code.
- [stage1/experiments](stage1/experiments): supplementary tuning and historical comparisons.
- [archive](archive): historical working files and supporting artifacts; not the current entry point.

Current Stage 1 evaluation:

```bash
python scripts/stage1/make_grouped_folds.py
python scripts/stage1/run_grouped_oof.py
```

These commands regenerate folds and results. To inspect completed experiments, start with `results/summary.csv` and `docs/stage1.md`.
