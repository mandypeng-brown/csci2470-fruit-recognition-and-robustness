# Data Preparation

Run commands from the repository root. Data remains under `data/`.

| Script | Purpose |
|---|---|
| `data_download.py` | Download the original ODOR dataset. |
| `data_extract_complete.py` | Extract the 691 review candidates and original labels. |
| `merge_reviewed_labels.py` | Merge the four reviews and apply the agreed label corrections. |
| `data_extract.py` | Optional extraction of only the 586 primary candidates. |
| `split_data_review.py` | Prepare each person's local review folder. |

For a fresh checkout:

```bash
python scripts/data_preparation/data_download.py
python scripts/data_preparation/data_extract_complete.py
python scripts/data_preparation/merge_reviewed_labels.py
```

The final reviewed labels are `data/processed/fruit_691/labels_reviewed.json`. Existing extracted images do not need to be downloaded again after the script reorganization.
