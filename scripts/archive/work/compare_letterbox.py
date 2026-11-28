import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

root=Path("outputs")
base=root/"stage1"
new=root/"stage1_letterbox"
models=("clip_zero_shot","clip_linear","siglip2_zero_shot","siglip2_linear","dinov3_linear")
classes=("apple","pear","peach","grapes","lemon")
digest=hashlib.sha256((base/"splits.csv").read_bytes()).hexdigest()

def read(path):
    with path.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))

def output(path, fields, lines):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(lines)

def metrics(folder, split, config):
    predictions=read(folder/f"{split}_predictions.csv")
    keys=[row["key"] for row in predictions]
    y=np.array([[int(row[f"label_{c}"]) for c in classes] for row in predictions])
    s=np.array([[float(row[f"score_{c}"]) for c in classes] for row in predictions],dtype=np.float32)
    p=np.array([[int(row[f"prediction_{c}"]) for c in classes] for row in predictions])
    thresholds=np.array([config["classes"][c]["threshold"] for c in classes])
    assert np.isfinite(s).all() and np.array_equal(p,s>=thresholds)
    if split=="validation":
        for i,t in enumerate(thresholds):
            expected=max(np.unique(s[:,i]),key=lambda v:(f1_score(y[:,i],s[:,i]>=v,zero_division=0),v))
            assert t==expected
    ap=average_precision_score(y,s,average=None)
    f1=f1_score(y,p,average=None,zero_division=0)
    fp=((y==0)&(p==1)).sum(0)
    fn=((y==1)&(p==0)).sum(0)
    return keys,y,ap,f1,fp,fn

overall=[]
details=[]
split_counts={"validation":120,"test":77}
for model in models:
    folders=[base/model,new/model]
    configs=[json.loads((folder/"metrics.json").read_text()) for folder in folders]
    assert all(cfg["split_sha256"]==digest for cfg in configs)
    assert configs[0]["checkpoint"]==configs[1]["checkpoint"]
    assert configs[0]["checkpoint_revision"]==configs[1]["checkpoint_revision"]
    assert configs[1]["preprocessing"]=="letterbox"
    if model.endswith("zero_shot"):
        assert configs[0]["prompts"]==configs[1]["prompts"]
    for split,size in split_counts.items():
        a,b=[metrics(folder,split,cfg) for folder,cfg in zip(folders,configs,strict=True)]
        assert len(a[0])==size and a[0]==b[0] and np.array_equal(a[1],b[1])
        if split=="test":
            for result,cfg in zip((a,b),configs,strict=True):
                np.testing.assert_allclose([result[2].mean(),result[3].mean()],[cfg["mAP"],cfg["macro_f1"]])
        overall.append([model,split,size,a[2].mean(),b[2].mean(),a[3].mean(),b[3].mean(),
                        a[2][1],b[2][1],a[4][1],b[4][1],a[5][1],b[5][1]])
        for j,c in enumerate(classes):
            details.append([model,split,c,int(a[1][:,j].sum()),*[r[k][j] for k in (2,3,4,5) for r in (a,b)]])
        print(overall[-1])
output(new/"comparison.csv",
       ["baseline","split","images","default_mAP","letterbox_mAP","default_macro_F1","letterbox_macro_F1",
        "default_pear_AP","letterbox_pear_AP","default_pear_FP","letterbox_pear_FP","default_pear_FN","letterbox_pear_FN"],overall)
output(new/"per_class_comparison.csv",
       ["baseline","split","class","positives","default_AP","letterbox_AP","default_F1","letterbox_F1",
        "default_FP","letterbox_FP","default_FN","letterbox_FN"],details)
with ZipFile(root/"stage1_letterbox_results.zip","w",ZIP_DEFLATED) as z:
    for path in sorted(new.rglob("*")):
        if path.is_file():
            z.write(path,path.relative_to(root))
    for path in (root/"run_stage1.py",base/"splits.csv",base/"class_mapping.json"):
        z.write(path,path.relative_to(root))
    for model in models:
        for filename in ("metrics.json","validation_predictions.csv","test_predictions.csv"):
            path=base/model/filename
            z.write(path,path.relative_to(root))
    for name in ("requirements-stage1.txt","letterbox_reproduction.txt"):
        z.write(Path("work")/name,name)
with ZipFile(root/"stage1_letterbox_results.zip") as z:
    assert z.testzip() is None
