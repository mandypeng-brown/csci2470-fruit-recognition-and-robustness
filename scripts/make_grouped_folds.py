"""Create reproducible nested group partitions using the reviewed image labels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from make_stage1_splits import TRAIN_ONLY_GROUPS

DATA = Path("data/processed/fruit_691")
OUT = Path("results/stage1/grouped_oof")
CLASSES = ("apple", "pear", "peach", "grapes", "lemon")


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def dataset(path):
    obj = json.loads((path / "labels_reviewed.json").read_text())
    rows = obj["records"]
    keys = [r["key"] for r in rows]
    group = {k: g[0] for g in TRAIN_ONLY_GROUPS for k in g}
    y = np.array([r["targets"] for r in rows])
    assert tuple(obj["class_order"]) == CLASSES and len(set(keys)) == len(rows) == 691
    assert set(group) <= set(keys) and y.shape == (691, 5) and np.isin(y, [0, 1]).all()
    return rows, y, np.array([group.get(k, k) for k in keys])


def partitions(indices, y, groups, seed):
    # Select among fixed seeds by label/size balance only, independent of predictions.
    def imbalance(parts):
        counts = np.array([[len(v), *y[v].sum(0)] for _, v in parts])
        return np.square((counts - counts.mean(0)) / counts.mean(0)).sum()

    candidates = []
    for offset in range(16):
        splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed + offset)
        candidates.append(
            [
                (indices[t], indices[v])
                for t, v in splitter.split(indices, y[indices, 1], groups[indices])
            ]
        )
    return min(candidates, key=imbalance)


def build(path, output):
    rows, y, groups = dataset(path)
    result = []
    for fold, (outer, test) in enumerate(
        partitions(np.arange(len(rows)), y, groups, 42), 1
    ):
        train, val = partitions(outer, y, groups, 100 * fold)[0]
        for role, indices in (
            ("inner_train", train),
            ("inner_validation", val),
            ("outer_test", test),
        ):
            for i in indices:
                result.append(
                    dict(key=rows[i]["key"], group=groups[i], fold=fold, role=role)
                )
    write_csv(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUT / "folds.csv")
    args = parser.parse_args()
    build(args.dataset, args.output)
