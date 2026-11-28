# Stage 1

Run commands from the repository root. Keep the main pipeline and its shared modules together; supplementary experiments are in `experiments/`.

| Script | Purpose |
|---|---|
| `make_grouped_folds.py` | Generate the current grouped outer folds and inner training/validation roles. |
| `run_grouped_oof.py` | Run all five frozen-encoder baselines and save fold heads, thresholds and predictions. |
| `run_stage1.py` | Shared encoding, probe training and metrics; also runs fixed-split baselines. |
| `make_stage1_splits.py` | Define known artwork groups and generate the earlier fixed split. |
| `canvas.py` | Shared full-artwork canvas and label-card rendering. |

Main evaluation:

```bash
python scripts/stage1/make_grouped_folds.py
python scripts/stage1/run_grouped_oof.py
```

Inputs: `data/processed/fruit_691/`. Outputs: `results/stage1/grouped_oof/` and `results/summary.csv`. Feature caches remain under `checkpoints/grouped_oof/`.

For a separate fixed-split SigLIP 2 rerun:

```bash
python scripts/stage1/run_stage1.py --dataset data/processed/fruit_691 --output-dir results/rerun_siglip2 --model siglip2 --method both
```

See [the experiment guide](../../docs/stage1.md) and [supplementary scripts](experiments).
