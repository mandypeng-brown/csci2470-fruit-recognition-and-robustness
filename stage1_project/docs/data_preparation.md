# Data Preparation

Downloaded the ODOR dataset from Hugging Face and extracted 691 full-image candidates for manual review:

- `main`: 586 images with at least one target fruit annotation.
- `generic_fruit`: 55 additional images annotated as `fruit`, without target fruit annotations.
- `other_fruit`: 30 randomly sampled images with other fruit annotations.
- `similar_scene`: 20 randomly sampled vegetable or similar still-life images.

The five target categories are apple, pear, peach, grapes, and lemon. Random sampling uses seed 42.

Images are saved under `data/processed/fruit_691/`, with labels and source information in `labels.json`. Original image bytes and source train/test assignments are preserved.

All images require manual label verification. The additional 50 images are negative candidates, not confirmed negatives. Artwork deduplication and final evaluation splits are pending.
