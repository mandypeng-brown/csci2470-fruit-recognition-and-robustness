import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

root = Path("outputs")
out = root / "stage1_tuned"
base = root / "stage1"
split_hash = hashlib.sha256((base/"splits.csv").read_bytes()).hexdigest()
models = ("clip_zero_shot", "clip_linear", "siglip2_zero_shot", "siglip2_linear", "dinov3_linear")
classes = ("apple", "pear", "peach", "grapes", "lemon")


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


summary = []
for variant in models:
    baseline = json_file(base / variant / "metrics.json")
    selected = json_file(out / variant / "metrics.json")
    assert baseline["split_sha256"] == selected["split_sha256"] == split_hash
    search = read(out / variant / "validation_search.csv")
    assert len(search) == (5 if variant.endswith("zero_shot") else 13)
    assert max(float(r["validation_mAP"]) for r in search) == selected["validation_mAP"]
    for part, expected_n in (("validation",120), ("test",77)):
        a, b = (read(p / variant / f"{part}_predictions.csv") for p in (base, out))
        assert len(a) == len(b) == expected_n
        assert [r["key"] for r in a] == [r["key"] for r in b]
        y = np.array([[int(r[f"label_{c}"]) for c in classes] for r in b])
        assert y.tolist() == [[int(r[f"label_{c}"]) for c in classes] for r in a]
        if selected["selected"] == "template_rank_average":
            dtype = np.float64
        else:
            dtype = np.float32
        s = np.array([[float(r[f"score_{c}"]) for c in classes] for r in b], dtype=dtype)
        p = np.array([[int(r[f"prediction_{c}"]) for c in classes] for r in b])
        thresholds = np.array([selected["classes"][c]["threshold"] for c in classes])
        assert np.array_equal(s >= thresholds, p)
        if part == "test":
            np.testing.assert_allclose(average_precision_score(y,s,average="macro"),selected["mAP"])
            np.testing.assert_allclose(f1_score(y,p,average="macro",zero_division=0),selected["macro_f1"])
        else:
            np.testing.assert_allclose(average_precision_score(y,s,average="macro"),selected["validation_mAP"])
            for i,t in enumerate(thresholds):
                expected = max(np.unique(s[:,i]), key=lambda v:(f1_score(y[:,i],s[:,i]>=v,zero_division=0),v))
                assert t == expected
    old_pear_fp = sum(r["label_pear"]=="0" and r["prediction_pear"]=="1" for r in a)
    new_pear_fp = sum(r["label_pear"]=="0" and r["prediction_pear"]=="1" for r in b)
    old_pear_fn = sum(r["label_pear"]=="1" and r["prediction_pear"]=="0" for r in a)
    new_pear_fn = sum(r["label_pear"]=="1" and r["prediction_pear"]=="0" for r in b)
    summary.append([variant, selected["selected"], selected.get("C"), selected.get("class_weight"), selected["baseline_validation_mAP"],
                    selected["validation_mAP"], baseline["mAP"], selected["mAP"], baseline["macro_f1"], selected["macro_f1"],
                    baseline["classes"]["pear"]["ap"], selected["classes"]["pear"]["ap"], old_pear_fp, new_pear_fp,
                    old_pear_fn, new_pear_fn])
    print(summary[-1])
with (out / "comparison.csv").open("w",newline="",encoding="utf-8") as stream:
    writer=csv.writer(stream)
    writer.writerow(["baseline", "val_selected_candidate", "C", "class_weight", "old_val_mAP", "new_val_mAP",
                     "old_test_mAP", "new_test_mAP", "old_test_macro_F1", "new_test_macro_F1",
                     "old_test_pear_AP", "new_test_pear_AP", "old_test_pear_FP", "new_test_pear_FP",
                     "old_test_pear_FN", "new_test_pear_FN"])
    writer.writerows(summary)

with ZipFile(root / "stage1_tuning_results.zip", "w", ZIP_DEFLATED) as z:
    for path in sorted(out.rglob("*")):
        if path.is_file():
            z.write(path, path.relative_to(root))
    for path in [root/"tune_stage1.py", root/"run_stage1.py", base/"splits.csv"]:
        z.write(path, path.relative_to(root))
    for variant in models:
        for filename in ["metrics.json", "validation_predictions.csv", "test_predictions.csv", "head.pt"]:
            path = base / variant / filename
            if path.exists():
                z.write(path, path.relative_to(root))
    z.write("work/requirements-stage1.txt","requirements-stage1.txt")
    z.write("work/tuning_reproduction.txt","reproduction.txt")
with ZipFile(root / "stage1_tuning_results.zip") as z:
    assert z.testzip() is None
