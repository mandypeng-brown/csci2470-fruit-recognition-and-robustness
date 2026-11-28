"""Compare the two fixed heads on grouped five-fold splits of Stage 1 Train."""
import csv
import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from make_stage1_splits import TRAIN_ONLY_GROUPS
from run_stage1 import CLASSES, encode, load_split

dataset, out = map(Path, sys.argv[1:])
rows, labels, _ = load_split(dataset)
included = [i for i, r in enumerate(rows) if r["split"] == "train"]
rows = [rows[i] for i in included]
y = labels[included]
ids = [r["key"] for r in rows]
known = {key: group[0] for group in TRAIN_ONLY_GROUPS for key in group}
assert set(known) <= set(ids) and len(ids) == 494
groups = np.array([known.get(key, key) for key in ids])
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(ids, y[:,1], groups))
assert sorted(np.concatenate([v for _, v in folds])) == list(range(len(ids)))
torch.set_num_threads(4)
_, raw, _ = encode(Namespace(dataset=dataset, model="siglip2", method="linear", batch_size=16), rows, "cpu")
features = torch.from_numpy(raw)
results = []
assignment = np.zeros(len(ids), dtype=int)
for fold, (t, v) in enumerate(folds, 1):
    assert not set(groups[t]).intersection(groups[v])
    assert (y[v].min(0) == 0).all() and (y[v].max(0) == 1).all()
    assignment[v] = fold
    for name, epochs, decay in [('original',200,0.), ('new',50,.1)]:
        x = torch.nn.functional.normalize(features, dim=1) if name == 'original' else features
        tx, ty = x[t], torch.from_numpy(y[t]).float()
        torch.manual_seed(42)
        head = torch.nn.Linear(x.shape[1],len(CLASSES))
        opt = torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=decay)
        for _ in range(epochs):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(head(tx),ty).backward()
            opt.step()
        with torch.no_grad():
            scores = head(x).numpy()
        ap = average_precision_score(y[v], scores[v], average=None)
        results.append(dict(fold=fold, head=name, held_out=len(v), pears=int(y[v,1].sum()),
                            train_mAP=average_precision_score(y[t],scores[t]), held_out_mAP=ap.mean(),
                            **dict(zip(CLASSES,ap))))
out.mkdir(exist_ok=True,parents=True)
for filename, records in [('metrics.csv',results),('folds.csv',[dict(key=k,group=g,fold=f) for k,g,f in zip(ids,groups,assignment)])]:
    with (out/filename).open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
for r in results:
    print(r['fold'],r['head'],r['held_out'],r['pears'],*[round(r[k],4) for k in ('train_mAP','held_out_mAP','pear')])
