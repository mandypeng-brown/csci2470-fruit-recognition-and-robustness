import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

out = Path("outputs")
stage = out / "stage1"
split_path = stage / "splits.csv"
split_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
classes = ("apple", "pear", "peach", "grapes", "lemon")
baselines = {
    "clip_zero_shot": ("CLIP ViT-B/32", "Zero-shot"),
    "clip_linear": ("CLIP ViT-B/32", "Linear Probe"),
    "siglip2_zero_shot": ("SigLIP 2 ViT-B/16", "Zero-shot"),
    "siglip2_linear": ("SigLIP 2 ViT-B/16", "Linear Probe"),
    "dinov3_linear": ("DINOv3 ViT-S/16", "Linear Probe"),
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


split_rows = read_csv(split_path)
summary = []
class_summary = []
for name, (model, method) in baselines.items():
    folder = stage / name
    m = json.loads((folder / "metrics.json").read_text())
    assert m["split_sha256"] == split_sha
    assert m["validation_images"] == 120 and m["test_images"] == 77
    if method == "Linear Probe":
        assert (folder / "head.pt").stat().st_size > 0 and m["train_images"] == 494
    for split in ("validation", "test"):
        rows = read_csv(folder / f"{split}_predictions.csv")
        expected = [r for r in split_rows if r["split"] == split]
        assert [r["key"] for r in rows] == [r["key"] for r in expected]
        for c in classes:
            y = np.array([int(r[f"label_{c}"]) for r in rows])
            scores = np.array([float(r[f"score_{c}"]) for r in rows])
            predictions = np.array([int(r[f"prediction_{c}"]) for r in rows])
            metrics = m["classes"][c]
            assert y.tolist() == [int(r[c]) for r in expected]
            assert np.isfinite(scores).all()
            # CSV floats are shortest round-trips for the stored float32 scores.
            scores = scores.astype("float32")
            assert np.array_equal(predictions, scores >= metrics["threshold"])
            if split == "validation":
                best = max(f1_score(y, scores >= t, zero_division=0) for t in np.unique(scores))
                assert math.isclose(f1_score(y, predictions, zero_division=0), best)
            else:
                assert math.isclose(average_precision_score(y, scores), metrics["ap"])
                assert math.isclose(f1_score(y, predictions, zero_division=0), metrics["f1"])
                assert y.sum() == metrics["test_positives"]
                class_summary.append([model, method, c, metrics["ap"], metrics["f1"], int(y.sum()), metrics["threshold"]])
    assert math.isclose(float(np.mean([x["ap"] for x in m["classes"].values()])), m["mAP"])
    assert math.isclose(float(np.mean([x["f1"] for x in m["classes"].values()])), m["macro_f1"])
    summary.append([model, method, m["mAP"], m["macro_f1"], 77, m["checkpoint"], m["checkpoint_revision"]])
    print(name, f'{m["mAP"]:.4f}', f'{m["macro_f1"]:.4f}')

for path, header, rows in [
    (stage / "results.csv", ["model", "method", "mAP", "macro_F1", "test_images", "checkpoint", "checkpoint_revision"], summary),
    (stage / "per_class_results.csv", ["model", "method", "class", "AP", "F1", "test_positives", "validation_threshold"], class_summary),
]:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)

with ZipFile(out / "stage1_baseline_results.zip", "w", ZIP_DEFLATED) as bundle:
    for path in sorted(stage.rglob("*")):
        if path.is_file():
            bundle.write(path, path.relative_to(out))
    for p in [out / "make_stage1_splits.py", out / "run_stage1.py",
              Path("work/requirements-stage1.txt"), Path("work/stage1_reproduction.txt")]:
        bundle.write(p, p.name)
with ZipFile(out / "stage1_baseline_results.zip") as bundle:
    assert bundle.testzip() is None
