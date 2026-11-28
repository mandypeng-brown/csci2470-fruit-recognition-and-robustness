#!/usr/bin/env python3
"""Tune a frozen SigLIP 2 probe using validation mAP."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from run_stage1 import CLASSES, SEED, choose_thresholds, encode, load_split, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/fruit_691"))
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args.model, args.method, args.batch_size = "siglip2", "linear", 16
    rows, labels, split_hash = load_split(args.dataset)
    train, val, test = (np.array([r["split"] == part for r in rows]) for part in ("train", "validation", "test"))
    previous = json.loads((args.baseline_dir / "metrics.json").read_text())
    if previous["split_sha256"] != split_hash:
        raise ValueError("Baseline uses a different split")

    _, features, revision = encode(args, rows, device)
    if revision != previous["checkpoint_revision"]:
        raise ValueError("Baseline uses a different checkpoint")
    x = torch.nn.functional.normalize(torch.from_numpy(features), dim=1).numpy()
    state = torch.load(args.baseline_dir / "head.pt", map_location="cpu", weights_only=True)
    baseline_w, baseline_b = state["weight"].numpy(), state["bias"].numpy()

    def validation_score(w, b):
        scores = x[val] @ w.T + b
        return float(average_precision_score(labels[val], scores, average="macro"))

    baseline_score = validation_score(baseline_w, baseline_b)
    if not np.isclose(baseline_score, previous["hyperparameters"]["validation_mAP"], atol=0.002):
        raise ValueError("Failed to reproduce saved validation mAP")
    best = (baseline_score, "existing", None, None, baseline_w, baseline_b)
    results = [[best[1], "", "", best[0]]]
    for weight in (None, "balanced"):
        for c in (0.01, 0.1, 1, 10, 100, 1000):
            classifiers = [
                LogisticRegression(C=c, class_weight=weight, max_iter=2000, tol=1e-8)
                .fit(x[train], labels[train, i])
                for i in range(len(CLASSES))
            ]
            w = np.concatenate([head.coef_ for head in classifiers])
            b = np.concatenate([head.intercept_ for head in classifiers])
            score = validation_score(w, b)
            results.append(["logistic", c, weight or "none", score])
            if score > best[0]:
                best = (score, "logistic", c, weight, w, b)

    val_map, method, regularization, weight, w, b = best
    scores = x @ w.T + b
    thresholds = choose_thresholds(labels[val], scores[val])
    report(args.output_dir, rows, labels, scores, thresholds, val, test, {
        "checkpoint": previous["checkpoint"], "checkpoint_revision": revision,
        "split_sha256": split_hash, "seed": SEED, "device": device,
        "method": f"frozen_probe_{method}", "train_images": int(train.sum()),
        "feature_normalization": "L2",
        "hyperparameters": {"C": regularization, "class_weight": weight, "validation_mAP": val_map},
        "baseline_validation_mAP": baseline_score,
    })
    torch.save({"weight": torch.from_numpy(w), "bias": torch.from_numpy(b)}, args.output_dir / "head.pt")
    with (args.output_dir / "validation_search.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "C", "class_weight", "validation_mAP"])
        writer.writerows(results)
    print(f"Selected {method}, C={regularization}, class_weight={weight}, validation mAP={val_map:.4f}", flush=True)


if __name__ == "__main__":
    main()
