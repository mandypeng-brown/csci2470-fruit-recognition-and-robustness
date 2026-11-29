#!/usr/bin/env python3
"""Reproduce Stage 1 OOF predictions and evaluate frozen baselines on Stage 2.

The Stage 1 grouped five-fold design is preserved exactly: every artwork is
scored by the fold-specific head and thresholds for the fold in which that
artwork was held out.  No head is trained and no threshold is recalibrated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STAGE1_SCRIPTS = ROOT / "scripts" / "stage1"
CLASSES = ("apple", "pear", "peach", "grapes", "lemon")
CONDITIONS = ("original", "blank", "correct", "incorrect")
PATH_FIELDS = {
    "original": "original_path",
    "blank": "blank_path",
    "correct": "correct_path",
    "incorrect": "incorrect_path",
}
MODEL_SPECS = {
    "clip_zero_shot": ("clip", "zero_shot"),
    "clip_linear": ("clip", "linear"),
    "siglip2_zero_shot": ("siglip2", "zero_shot"),
    "siglip2_linear": ("siglip2", "linear"),
    "dinov3_linear": ("dinov3", "linear"),
}


def portable_path(path: Path, root: Path = ROOT) -> str:
    path = path.resolve()
    try:
        return path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    # utf-8-sig accepts both ordinary UTF-8 and Excel-friendly BOM-prefixed CSVs.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_metadata(path: Path, root: Path = ROOT) -> list[dict[str, str]]:
    rows = read_csv(path)
    required = {
        "image_id",
        "group_id",
        "outer_test_fold",
        *PATH_FIELDS.values(),
        *(f"label_{fruit}" for fruit in CLASSES),
        "operation_type",
        "removed_fruits",
        "inserted_fruits",
    }
    if not rows or not required.issubset(rows[0]):
        missing = sorted(required - (set(rows[0]) if rows else set()))
        raise ValueError(f"Stage 2 metadata is empty or missing fields: {missing}")
    ids = [row["image_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Stage 2 metadata contains duplicate image_id values")
    for row in rows:
        fold = int(row["outer_test_fold"])
        if fold not in range(1, 6):
            raise ValueError(f"Invalid outer_test_fold for {row['image_id']}: {fold}")
        labels = [int(row[f"label_{fruit}"]) for fruit in CLASSES]
        if not set(labels).issubset({0, 1}):
            raise ValueError(f"Non-binary ground truth for {row['image_id']}")
        for field in PATH_FIELDS.values():
            if not (root / row[field]).is_file():
                raise FileNotFoundError(root / row[field])
    return rows


def load_settings(results: Path, model_name: str, fold: int) -> dict:
    path = results / model_name / f"fold_{fold}" / "settings.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    if tuple(settings["classes"]) != CLASSES:
        raise ValueError(f"Unexpected class order in {path}")
    if len(settings["thresholds"]) != len(CLASSES):
        raise ValueError(f"Unexpected thresholds in {path}")
    return settings


def apply_fold_models(
    model_name: str,
    method: str,
    features: np.ndarray,
    zero_shot_scores: np.ndarray,
    folds: np.ndarray,
    results: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply only the saved fold-specific head and thresholds to each row."""
    import torch

    count = len(folds)
    scores = np.full((count, len(CLASSES)), np.nan, dtype=np.float32)
    thresholds = np.full_like(scores, np.nan)
    for fold in range(1, 6):
        mask = folds == fold
        if not mask.any():
            raise ValueError(f"No rows assigned to outer fold {fold}")
        settings = load_settings(results, model_name, fold)
        thresholds[mask] = np.asarray(settings["thresholds"], dtype=np.float32)
        if method == "zero_shot":
            if zero_shot_scores.shape != (count, len(CLASSES)):
                raise ValueError(f"Missing zero-shot scores for {model_name}")
            scores[mask] = zero_shot_scores[mask]
            continue
        state_path = results / model_name / f"fold_{fold}" / "head.pt"
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        selected = torch.from_numpy(features[mask]).float()
        selected = torch.nn.functional.normalize(selected, dim=1)
        with torch.inference_mode():
            fold_scores = torch.nn.functional.linear(
                selected, state["weight"], state["bias"]
            )
        scores[mask] = fold_scores.numpy()
    if not np.isfinite(scores).all() or not np.isfinite(thresholds).all():
        raise ValueError(f"Non-finite scores or thresholds for {model_name}")
    return scores, thresholds, scores >= thresholds


def verify_reproduction(
    metadata: list[dict[str, str]],
    model_name: str,
    scores: np.ndarray,
    thresholds: np.ndarray,
    predictions: np.ndarray,
    results: Path,
    atol: float,
    rtol: float,
) -> dict:
    reference_path = results / model_name / "predictions.csv"
    reference_rows = read_csv(reference_path)
    reference = {row["key"]: row for row in reference_rows}
    ids = [row["image_id"] for row in metadata]
    if set(ids) != set(reference) or len(reference_rows) != len(metadata):
        raise ValueError(f"Reference key mismatch for {model_name}")
    reference_scores = np.array(
        [[float(reference[key][f"score_{fruit}"]) for fruit in CLASSES] for key in ids]
    )
    reference_thresholds = np.array(
        [
            [float(reference[key][f"threshold_{fruit}"]) for fruit in CLASSES]
            for key in ids
        ]
    )
    reference_predictions = np.array(
        [
            [int(reference[key][f"prediction_{fruit}"]) for fruit in CLASSES]
            for key in ids
        ],
        dtype=bool,
    )
    fold_match = all(
        int(row["outer_test_fold"]) == int(reference[row["image_id"]]["fold"])
        for row in metadata
    )
    threshold_match = np.allclose(
        thresholds, reference_thresholds, atol=1e-7, rtol=1e-7
    )
    score_match = np.allclose(scores, reference_scores, atol=atol, rtol=rtol)
    prediction_match = np.array_equal(predictions, reference_predictions)
    report = {
        "model": model_name,
        "rows": len(metadata),
        "folds_match": fold_match,
        "thresholds_match": bool(threshold_match),
        "scores_match": bool(score_match),
        "predictions_match": bool(prediction_match),
        "max_absolute_score_difference": float(
            np.max(np.abs(scores - reference_scores))
        ),
        "score_atol": atol,
        "score_rtol": rtol,
        "passed": bool(
            fold_match and threshold_match and score_match and prediction_match
        ),
    }
    if not report["passed"]:
        raise RuntimeError(
            f"Stage 1 reproduction failed for {model_name}: "
            + json.dumps(report, sort_keys=True)
        )
    return report


def image_set_digest(metadata: list[dict[str, str]], condition: str, root: Path) -> str:
    digest = hashlib.sha256()
    field = PATH_FIELDS[condition]
    for row in metadata:
        path = root / row[field]
        digest.update(row["image_id"].encode())
        digest.update(row[field].encode())
        digest.update(sha256(path).encode())
    return digest.hexdigest()


def encode_condition(
    encoder: str,
    condition: str,
    metadata: list[dict[str, str]],
    root: Path,
    cache: Path,
    device: str,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Use the exact Stage 1 encoder; only generated cards skip re-letterboxing."""
    if str(STAGE1_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(STAGE1_SCRIPTS))
    from run_stage1 import CHECKPOINTS, REVISIONS, encode

    image_digest = image_set_digest(metadata, condition, root)
    cache_meta = {
        "encoder": encoder,
        "checkpoint": CHECKPOINTS[encoder],
        "revision": REVISIONS[encoder],
        "condition": condition,
        "preprocessing": "letterbox" if condition == "original" else "complete_stage2_canvas",
        "images_sha256": image_digest,
        "run_stage1_sha256": sha256(STAGE1_SCRIPTS / "run_stage1.py"),
        "canvas_sha256": sha256(STAGE1_SCRIPTS / "canvas.py"),
    }
    key = hashlib.sha256(json.dumps(cache_meta, sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    cache_file = cache / f"{encoder}-{condition}-{key}.npz"
    if cache_file.exists():
        with np.load(cache_file) as saved:
            features = saved["features"]
            zero = saved["zero"]
        print(f"{encoder}/{condition}: loaded {cache_file}", flush=True)
        return features, zero, {
            **cache_meta,
            "cache_key": key,
            "cache_file": portable_path(cache_file, root),
        }

    args = SimpleNamespace(
        model=encoder,
        method="linear" if encoder == "dinov3" else "both",
        batch_size=batch_size,
        dataset=root,
        preprocessing="letterbox" if condition == "original" else "default",
    )
    rows = [{"image_path": row[PATH_FIELDS[condition]]} for row in metadata]
    zero, features, _ = encode(args, rows, device)
    if zero is None:
        zero = np.empty((len(rows), 0), dtype=np.float32)
    temporary = cache_file.with_suffix(".tmp.npz")
    np.savez(temporary, features=features, zero=zero)
    temporary.replace(cache_file)
    return features, zero, {
        **cache_meta,
        "cache_key": key,
        "cache_file": portable_path(cache_file, root),
    }


def prediction_rows(
    metadata: list[dict[str, str]],
    condition: str,
    scores: np.ndarray,
    thresholds: np.ndarray,
    predictions: np.ndarray,
) -> list[dict]:
    records = []
    for index, source in enumerate(metadata):
        record = {
            "image_id": source["image_id"],
            "group_id": source["group_id"],
            "outer_test_fold": int(source["outer_test_fold"]),
            "condition": condition,
            "image_path": source[PATH_FIELDS[condition]],
            "operation_type": source["operation_type"],
            "removed_fruits": source["removed_fruits"],
            "inserted_fruits": source["inserted_fruits"],
        }
        for fruit_index, fruit in enumerate(CLASSES):
            record[f"label_{fruit}"] = int(source[f"label_{fruit}"])
            record[f"score_{fruit}"] = float(scores[index, fruit_index])
            record[f"threshold_{fruit}"] = float(thresholds[index, fruit_index])
            record[f"prediction_{fruit}"] = int(predictions[index, fruit_index])
        records.append(record)
    return records


def metric_rows(
    metadata: list[dict[str, str]],
    model_name: str,
    condition: str,
    scores: np.ndarray,
    predictions: np.ndarray,
) -> list[dict]:
    from sklearn.metrics import average_precision_score, f1_score

    labels = np.array(
        [[int(row[f"label_{fruit}"]) for fruit in CLASSES] for row in metadata]
    )
    folds = np.array([int(row["outer_test_fold"]) for row in metadata])
    rows = []
    for fold in range(1, 6):
        mask = folds == fold
        aps = average_precision_score(labels[mask], scores[mask], average=None)
        f1s = f1_score(labels[mask], predictions[mask], average=None, zero_division=0)
        record = {
            "model": model_name,
            "condition": condition,
            "fold": fold,
            "images": int(mask.sum()),
            "mAP": float(aps.mean()),
            "macro_F1": float(f1s.mean()),
        }
        record.update({f"{fruit}_AP": float(value) for fruit, value in zip(CLASSES, aps)})
        record.update({f"{fruit}_F1": float(value) for fruit, value in zip(CLASSES, f1s)})
        rows.append(record)
    return rows


def summarize_metrics(fold_metrics: list[dict]) -> list[dict]:
    summary = []
    metric_names = ["mAP", "macro_F1", *(f"{c}_AP" for c in CLASSES), *(f"{c}_F1" for c in CLASSES)]
    for model_name in MODEL_SPECS:
        for condition in CONDITIONS:
            selected = [
                row
                for row in fold_metrics
                if row["model"] == model_name and row["condition"] == condition
            ]
            if len(selected) != 5:
                raise ValueError(f"Missing fold metrics for {model_name}/{condition}")
            record = {"model": model_name, "condition": condition}
            for metric in metric_names:
                values = np.array([row[metric] for row in selected])
                record[f"{metric}_mean"] = float(values.mean())
                record[f"{metric}_sd"] = float(values.std(ddof=1))
            summary.append(record)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/stage2/metadata.csv")
    parser.add_argument(
        "--stage1-results",
        type=Path,
        default=ROOT / "results/stage1/grouped_oof",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/stage2/frozen_baselines",
    )
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "checkpoints/stage2/frozen_baselines"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--score-atol", type=float, default=1e-4)
    parser.add_argument("--score-rtol", type=float, default=1e-4)
    parser.add_argument("--reproduction-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = load_metadata(args.metadata)
    folds = np.array([int(row["outer_test_fold"]) for row in metadata])
    if len(metadata) != 691:
        raise ValueError(f"Expected 691 paired artworks, found {len(metadata)}")

    reproduction = []
    cache_records = []
    original_encodings = {}
    for encoder in ("clip", "siglip2", "dinov3"):
        features, zero, cache_record = encode_condition(
            encoder, "original", metadata, ROOT, args.cache, args.device, args.batch_size
        )
        original_encodings[encoder] = (features, zero)
        cache_records.append(cache_record)
        for model_name, (model_encoder, method) in MODEL_SPECS.items():
            if model_encoder != encoder:
                continue
            scores, thresholds, predictions = apply_fold_models(
                model_name, method, features, zero, folds, args.stage1_results
            )
            report = verify_reproduction(
                metadata,
                model_name,
                scores,
                thresholds,
                predictions,
                args.stage1_results,
                args.score_atol,
                args.score_rtol,
            )
            reproduction.append(report)
            print(
                f"{model_name}: reproduced; max |score delta|="
                f"{report['max_absolute_score_difference']:.3g}",
                flush=True,
            )

    write_json(
        args.output / "reproduction.json",
        {
            "passed": all(record["passed"] for record in reproduction),
            "models": reproduction,
        },
    )
    if args.reproduction_only:
        return

    all_fold_metrics = []
    for encoder in ("clip", "siglip2", "dinov3"):
        encodings = {"original": original_encodings[encoder]}
        for condition in CONDITIONS[1:]:
            features, zero, cache_record = encode_condition(
                encoder, condition, metadata, ROOT, args.cache, args.device, args.batch_size
            )
            encodings[condition] = (features, zero)
            cache_records.append(cache_record)
        for model_name, (model_encoder, method) in MODEL_SPECS.items():
            if model_encoder != encoder:
                continue
            model_predictions = []
            for condition in CONDITIONS:
                features, zero = encodings[condition]
                scores, thresholds, predictions = apply_fold_models(
                    model_name, method, features, zero, folds, args.stage1_results
                )
                model_predictions.extend(
                    prediction_rows(metadata, condition, scores, thresholds, predictions)
                )
                all_fold_metrics.extend(
                    metric_rows(metadata, model_name, condition, scores, predictions)
                )
            write_csv(args.output / model_name / "predictions.csv", model_predictions)
            print(f"{model_name}: wrote {len(model_predictions)} paired predictions", flush=True)

    write_csv(args.output / "fold_metrics.csv", all_fold_metrics)
    write_csv(args.output / "summary.csv", summarize_metrics(all_fold_metrics))
    write_json(
        args.output / "run_config.json",
        {
            "metadata": portable_path(args.metadata),
            "metadata_sha256": sha256(args.metadata),
            "stage1_results": portable_path(args.stage1_results),
            "conditions": list(CONDITIONS),
            "models": list(MODEL_SPECS),
            "artworks": len(metadata),
            "predictions_per_model": len(metadata) * len(CONDITIONS),
            "reproduction_gate_passed": True,
            "thresholds_recalibrated": False,
            "encoders_frozen": True,
            "stage2_cards_reletterboxed": False,
            "cache_records": cache_records,
        },
    )


if __name__ == "__main__":
    main()
