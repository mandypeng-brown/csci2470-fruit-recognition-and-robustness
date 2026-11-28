import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, f1_score
root = Path("outputs")
folders = [root / d / "siglip2_linear" for d in ("stage1_letterbox", "stage1_384")]
metrics = [json.loads((f / "metrics.json").read_text()) for f in folders]
for field in ("split_sha256", "checkpoint_revision", "seed", "padding_rgb", "feature_normalization"):
    assert metrics[0][field] == metrics[1][field]
classes = ("apple", "pear", "peach", "grapes", "lemon")
records = []
for split in ("validation", "test"):
    datasets = [list(csv.DictReader((f / f"{split}_predictions.csv").open())) for f in folders]
    assert [r['key'] for r in datasets[0]] == [r['key'] for r in datasets[1]]
    for rows in zip(*datasets):
        assert all(rows[0]["label_"+c] == rows[1]["label_"+c] for c in classes)
    target = sum(int(r["label_pear"]) * int(r["prediction_pear"]) for r in datasets[0])
    for m, data in zip(metrics, datasets):
        def matrix(prefix, dtype):
            return np.array([[dtype(r[prefix+"_"+c]) for c in classes] for r in data])
        y,s,p = matrix("label",int),matrix("score",float),matrix("prediction",int)
        ap = average_precision_score(y,s,average=None)
        order = np.argsort(-s[:,1],kind="stable")
        cutoff = s[order[np.flatnonzero(np.cumsum(y[order,1]) == target)[0]],1]
        matched = s[:,1] >= cutoff
        assert sum(matched * y[:,1]) == target
        result = dict(split=split,resolution=m["input_size"], mAP=ap.mean(), macro_F1=f1_score(y,p,average="macro"), **dict(zip(classes,ap)), pear_TP=int(sum(p[:,1]*y[:,1])),pear_FP=int(sum(p[:,1]*(1-y[:,1]))),matched_pear_TP=target, matched_pear_FP=int(sum(matched*(1-y[:,1]))))
        assert abs(result["mAP"] - (m["hyperparameters"]["validation_mAP"] if split=="validation" else m["mAP"])) < 1e-6
        records.append(result)
with (folders[1].parent / "comparison.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=records[0]); w.writeheader(); w.writerows(records)
for r in records:
    print(r)
