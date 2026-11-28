"""Run five frozen-encoder Stage 1 baselines on the saved nested folds."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score

from make_grouped_folds import DATA, OUT, build, dataset, write_csv
from run_stage1 import (
    CHECKPOINTS,
    CLASSES,
    CLIP_WEIGHTS_REVISION,
    INPUT_SIZE,
    PROMPTS,
    REVISIONS,
    choose_thresholds,
    encode,
    train_probe,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load_roles(path, rows, groups):
    ids = [r["key"] for r in rows]
    with path.open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 5 * len(rows)
    roles = []
    for fold in range(1, 6):
        subset = {r["key"]: r for r in records if int(r["fold"]) == fold}
        assert set(subset) == set(ids)
        assert all(subset[k]["group"] == g for k, g in zip(ids, groups))
        role = np.array([subset[k]["role"] for k in ids])
        assert set(role) == {"inner_train", "inner_validation", "outer_test"}
        for g in set(groups):
            assert len(set(role[groups == g])) == 1
        roles.append(role)
    assert np.all((np.array(roles) == "outer_test").sum(0) == 1)
    return roles


def features(args, rows, image_hashes):
    name = args.model
    meta = dict(
        model=CHECKPOINTS[name],
        revision=REVISIONS[name],
        size=INPUT_SIZE[name],
        weights_revision=CLIP_WEIGHTS_REVISION if name == "clip" else REVISIONS[name],
        prompts=list(PROMPTS),
        device=args.device,
        canvas="none",
        padding=[127] * 3,
        implementation=[
            digest(Path(__file__).with_name(f)) for f in ("canvas.py", "run_stage1.py")
        ],
        images=image_hashes,
    )
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    args.cache.mkdir(parents=True, exist_ok=True)
    file = args.cache / f"{name}-{key}.npz"
    if not file.exists():
        zero, x, _ = encode(args, rows, args.device)
        temp = file.with_suffix(".tmp.npz")
        np.savez(temp, x=x, zero=zero if zero is not None else np.empty((len(x), 0)))
        temp.replace(file)
    with np.load(file) as data:
        x, zero = data["x"], data["zero"]
    assert x.shape[0] == len(rows) and zero.shape == (
        len(rows),
        0 if name == "dinov3" else 5,
    )
    assert np.isfinite(x).all() and np.isfinite(zero).all()
    return x, zero, key


def evaluate(args, rows, y, groups, roles, x, zero, key, method):
    out = args.output / f"{args.model}_{method}"
    out.mkdir(exist_ok=True, parents=True)
    metrics = []
    predictions = []
    for fold, role in enumerate(roles, 1):
        val = role == "inner_validation"
        test = role == "outer_test"
        folder = out / f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        params = {}
        if method == "linear":
            scores, params, state = train_probe(x, y, role == "inner_train", val)
            torch.save(state, folder / "head.pt")
            calibration = val
        else:
            scores = zero
            calibration = ~test
        ts = choose_thresholds(y[calibration], scores[calibration])
        dump(
            folder / "settings.json",
            dict(
                model=CHECKPOINTS[args.model],
                cache_key=key,
                classes=CLASSES,
                thresholds=ts.tolist(),
                hyperparameters=params,
                calibration="inner_validation" if method == "linear" else "outer_train",
                feature_normalization="L2" if method == "linear" else None,
            ),
        )
        pred = scores[test] >= ts
        if method == "linear":
            weights = torch.load(
                folder / "head.pt", map_location="cpu", weights_only=True
            )
            normalized = torch.nn.functional.normalize(torch.from_numpy(x[test]), dim=1)
            replay = torch.nn.functional.linear(
                normalized, weights["weight"], weights["bias"]
            ).numpy()
            np.testing.assert_allclose(replay, scores[test], atol=1e-5, rtol=1e-5)
            saved = json.loads((folder / "settings.json").read_text())["thresholds"]
            np.testing.assert_array_equal(replay >= saved, pred)
        ap = average_precision_score(y[test], scores[test], average=None)
        metrics.append(
            dict(
                fold=fold,
                images=int(test.sum()),
                mAP=ap.mean(),
                macro_F1=f1_score(y[test], pred, average="macro"),
                **dict(zip(CLASSES, ap)),
            )
        )
        for j, i in enumerate(np.flatnonzero(test)):
            record = dict(key=rows[i]["key"], group=groups[i], fold=fold)
            for prefix, values in (
                ("label", y[i]),
                ("score", scores[i]),
                ("threshold", ts),
                ("prediction", pred[j].astype(int)),
            ):
                record.update({f"{prefix}_{c}": v for c, v in zip(CLASSES, values)})
            predictions.append(record)
    assert len(predictions) == len({r["key"] for r in predictions}) == len(rows)
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "fold_metrics.csv", metrics)
    summary = dict(model=out.name)
    for metric in ("mAP", "macro_F1", *CLASSES):
        values = [r[metric] for r in metrics]
        label = metric if metric not in CLASSES else metric + "_AP"
        summary[label + "_mean"] = np.mean(values)
        summary[label + "_sd"] = np.std(values, ddof=1)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=Path("checkpoints/grouped_oof"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows, y, groups = dataset(args.dataset)
    folds = args.output / "folds.csv"
    if not folds.exists():
        build(args.dataset, folds)
    roles = load_roles(folds, rows, groups)
    hashes = [
        (r["key"], r["image_path"], digest(args.dataset / r["image_path"]))
        for r in rows
    ]
    summaries = []
    caches = {}
    for name in CHECKPOINTS:
        args.model = name
        args.preprocessing = "letterbox"
        args.method = "linear" if name == "dinov3" else "both"
        x, z, key = features(args, rows, hashes)
        caches[name] = key
        methods = ("linear",) if name == "dinov3" else ("zero_shot", "linear")
        for method in methods:
            summaries.append(evaluate(args, rows, y, groups, roles, x, z, key, method))
    summary_dir = OUT.parents[1] if args.output.resolve() == OUT.resolve() else args.output
    write_csv(summary_dir / "summary.csv", summaries)
    dump(
        args.output / "verification.json",
        dict(
            images=len(rows),
            groups=len(set(groups)),
            pear_positives=int(y[:, 1].sum()),
            folds_sha256=digest(folds),
            labels_sha256=digest(args.dataset / "labels_reviewed.json"),
            caches=caches,
            held_out_once=True,
            groups_disjoint=True,
            reloaded_heads=15,
            binary_predictions_reproduced=True,
        ),
    )


if __name__ == "__main__":
    main()
