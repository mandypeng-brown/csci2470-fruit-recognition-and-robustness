# Supplementary Stage 1 Experiments

These scripts support earlier comparisons and optional extensions. They are not required to inspect or reproduce the current grouped OOF baselines.

| Script | Purpose |
|---|---|
| `tune_stage1.py` | Compare fixed-split prompt and linear-probe settings. |
| `tune_siglip2_probe.py` | Tune the frozen SigLIP 2 classifier. |
| `compare_probe_heads.py` | Compare normalized and raw-feature SigLIP 2 heads. |
| `grouped_probe_cv.py` | Compare two fixed SigLIP 2 heads within the earlier 494-image training set. |
| `finetune_siglip2_last_block.py` | Run the optional last-block fine-tuning experiment. |

Run from the repository root using the full path, for example:

```bash
python scripts/stage1/experiments/tune_stage1.py --help
```

`compare_probe_heads.py` and `grouped_probe_cv.py` take two positional arguments: the dataset directory and an output directory. They execute an experiment rather than providing a help menu. Historical baseline checkpoints may be required. Moving the scripts does not change their training settings or output arguments.
