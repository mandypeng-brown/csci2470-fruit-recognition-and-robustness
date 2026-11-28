import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_stage1 import (CLASSES, choose_thresholds, encode, load_split, report)
import numpy as np
import torch
from sklearn.metrics import average_precision_score

dataset, out = map(Path, sys.argv[1:])
torch.set_num_threads(4)
rows, labels, checksum = load_split(dataset)
baseline = Path(__file__).resolve().parents[3] / "results/stage1/experiments/stage1/siglip2_linear"
config = json.loads((baseline / "metrics.json").read_text())
assert checksum == config["split_sha256"]
args = Namespace(dataset=dataset, model="siglip2", method="linear", batch_size=16)
_, raw, revision = encode(args, rows, "cpu")
assert revision == config["checkpoint_revision"]
train, val, test = (np.array([r["split"] == s for r in rows]) for s in ("train", "validation", "test"))
results = []
best_ap = -1
for norm in ("L2", "raw"):
    x = torch.from_numpy(raw)
    if norm == "L2":
        x = torch.nn.functional.normalize(x, dim=1)
    tx = x[train]
    ty = torch.from_numpy(labels[train]).float()
    for decay in (0., .01, .1):
        torch.manual_seed(42)
        head = torch.nn.Linear(x.shape[1], len(CLASSES))
        opt = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=decay)
        for epoch in range(1, 201):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(head(tx), ty).backward()
            opt.step()
            if epoch not in (50, 100, 200):
                continue
            with torch.no_grad():
                scores = head(x).numpy()
            aps = average_precision_score(labels[val], scores[val], average=None)
            pear = scores[val, 1]
            positive = labels[val, 1].astype(bool)
            cutoff = np.sort(pear[positive])[-24]
            record = dict(normalization=norm, weight_decay=decay, epochs=epoch,
                          train_mAP=average_precision_score(labels[train], scores[train]),
                          validation_mAP=aps.mean(), pear_AP=aps[1],
                          pear_TP=int(sum(positive & (pear >= cutoff))),
                          pear_FP=int(sum(~positive & (pear >= cutoff))))
            results.append(record)
            if norm == "L2" and decay == 0 and epoch == 200:
                assert abs(aps.mean() - config["hyperparameters"]["validation_mAP"]) < 1e-6
            if aps.mean() > best_ap:
                best_ap = aps.mean()
                best = record
                predictions = scores.copy()
                state = {k: v.detach().clone() for k, v in head.state_dict().items()}
out.mkdir(exist_ok=True, parents=True)
with (out / "validation_comparison.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
report(out, rows, labels, predictions, choose_thresholds(labels[val], predictions[val]), val, test,
       {k: config[k] for k in ("checkpoint", "checkpoint_revision", "split_sha256","seed","device","method","train_images")} |
       dict(feature_normalization=best["normalization"], hyperparameters=best, learning_rate=.01))
torch.save(state, out / "head.pt")
for norm in ("L2", "raw"):
    print(max((r for r in results if r["normalization"] == norm), key=lambda r:r["validation_mAP"]))
