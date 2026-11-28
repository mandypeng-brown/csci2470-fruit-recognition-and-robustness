import csv, json, math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

root = Path("outputs")
baseline = root / "stage1/siglip2_linear"
tuned = root / "stage1_siglip2_finetune"
names = ["apple", "pear", "peach", "grapes", "lemon"]


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


metrics = [json.loads((p / "metrics.json").read_text()) for p in (baseline, tuned)]
assert metrics[0]["split_sha256"] == metrics[1]["split_sha256"]
lines = []
for split, count in (("validation", 120), ("test", 77)):
    a, b = [read(p / f"{split}_predictions.csv") for p in (baseline, tuned)]
    assert len(a) == len(b) == count
    assert [r["key"] for r in a] == [r["key"] for r in b]
    for label, rows, info in zip(("Frozen linear probe", "Last block fine-tuned"), (a, b), metrics, strict=True):
        truths = np.array([[int(r[f"label_{c}"]) for c in names] for r in rows])
        assert truths.tolist() == [[int(r[f"label_{c}"]) for c in names] for r in a]
        raw = np.array([[float(r[f"score_{c}"]) for c in names] for r in rows], dtype="float32")
        pred = np.array([[int(r[f"prediction_{c}"]) for c in names] for r in rows])
        thresholds = np.array([info["classes"][c]["threshold"] for c in names])
        assert np.array_equal(pred, raw >= thresholds)
        ap = average_precision_score(truths, raw, average=None)
        f1 = f1_score(truths, pred, average=None, zero_division=0)
        if split == "test":
            assert math.isclose(float(ap.mean()), info["mAP"])
            assert math.isclose(float(f1.mean()), info["macro_f1"])
        else:
            assert math.isclose(float(ap.mean()), metrics[1]["frozen_validation_mAP" if label.startswith("Frozen") else "validation_mAP"])
        y, p = truths[:, 1], pred[:, 1]
        tp, fp, fn = (int(x.sum()) for x in ((y==1)&(p==1),(y==0)&(p==1),(y==1)&(p==0)))
        lines.append([split, label, ap.mean(), f1.mean(), ap[1], f1[1], tp, fp, fn,
                      tp / max(1, tp+fp), tp / max(1, tp+fn)])
        print(lines[-1])
with (tuned / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["split", "model", "mAP", "macro_F1", "pear_AP", "pear_F1", "pear_TP", "pear_FP", "pear_FN",
                     "pear_precision", "pear_recall"])
    writer.writerows(lines)
assert metrics[1]["best_epoch"] == max(metrics[1]["validation_history"], key=lambda row: row["validation_mAP"])["epoch"]
assert (tuned / "last_block_and_head.pt").stat().st_size > 0

with ZipFile(root / "stage1_siglip2_finetune.zip", "w", ZIP_DEFLATED) as out:
    for path in sorted(tuned.iterdir()):
        out.write(path, path.relative_to(root))
    for path in (root / "finetune_siglip2_last_block.py", root / "run_stage1.py", baseline / "metrics.json",
                 baseline / "head.pt", baseline / "validation_predictions.csv", baseline / "test_predictions.csv",
                 root / "stage1/splits.csv"):
        out.write(path, path.relative_to(root))
    out.write("work/requirements-stage1.txt", "requirements-stage1.txt")
    out.write("work/finetune_reproduction.txt", "reproduction.txt")
with ZipFile(root / "stage1_siglip2_finetune.zip") as out:
    assert out.testzip() is None
