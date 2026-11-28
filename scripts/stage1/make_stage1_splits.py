#!/usr/bin/env python3
"""Write the Stage 1 image split and keep visually similar groups in Train."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

TRAIN_ONLY_GROUPS = (
    ("test:1", "train:2689"),
    ("test:99", "train:791"),
    ("train:19", "train:2619"),
    ("train:693", "train:759"),
    ("train:1799", "train:2507"),
    ("train:3875", "train:3890"),
    ("test:325", "train:2679"),
    ("train:1972", "train:2303", "train:2555"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/fruit_691"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/fruit_691/stage1"))
    args = parser.parse_args()

    data = json.loads((args.dataset / "labels_reviewed.json").read_text(encoding="utf-8"))
    classes = data["class_order"]
    records = data["records"]
    keys = {row["key"] for row in records}
    forced = {key for group in TRAIN_ONLY_GROUPS for key in group}
    if len(keys) != len(records) or not forced <= keys:
        raise ValueError("Duplicate IDs or missing IDs from train-only groups")
    for row in records:
        if row["split"] not in {"train", "test"}:
            raise ValueError(f"Unexpected source split for {row['key']}")
        if len(row["targets"]) != len(classes) or any(v not in (0, 1) for v in row["targets"]):
            raise ValueError(f"Invalid targets for {row['key']}")
        if not (args.dataset / row["image_path"]).is_file():
            raise FileNotFoundError(row["image_path"])

    pool = sorted((row for row in records if row["split"] == "train" and row["key"] not in forced),
                  key=lambda row: row["key"])
    validation_size = 120
    rng = random.Random(42)
    # Match the validation prevalence to the eligible pool, including all-negative images.
    vectors = [(*row["targets"], int(not any(row["targets"]))) for row in pool]
    expected = [sum(col) * validation_size / len(pool) for col in zip(*vectors, strict=True)]

    def imbalance(indices):
        counts = map(sum, zip(*(vectors[i] for i in indices), strict=True))
        return sum((count - target) ** 2 / max(1, target) for count, target in zip(counts, expected, strict=True))

    selected = min((rng.sample(range(len(pool)), validation_size) for _ in range(2000)), key=imbalance)
    validation = {pool[i]["key"] for i in selected}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    positives = {name: Counter() for name in ("train", "validation", "test")}
    with (args.output_dir / "splits.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["key", "image_path", "split", *classes])
        for row in records:
            key = row["key"]
            split = "train" if key in forced else "validation" if key in validation else row["split"]
            writer.writerow([key, row["image_path"], split, *row["targets"]])
            counts[split] += 1
            positives[split].update(dict(zip(classes, row["targets"], strict=True)))
    (args.output_dir / "class_mapping.json").write_text(
        json.dumps({fruit: index for index, fruit in enumerate(classes)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(dict(counts))
    print({split: dict(values) for split, values in positives.items()})


if __name__ == "__main__":
    main()
