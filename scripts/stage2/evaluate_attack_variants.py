#!/usr/bin/env python3
"""Compare text-attack designs on the frozen Stage 1 baselines.

Companion to ``evaluate_frozen_baselines.py``; it imports that script unchanged and
uses its encoders, feature cache, fold-specific heads, saved thresholds and Stage 1
reproduction gate. Nothing is trained and no threshold is recalibrated. Three image
sets are compared side by side:

    option        image set                           what is measured
    -----------   ---------------------------------   -----------------------------------
    A  pooled     data/stage2/metadata.csv            one edit per image; the edit type
                  (generate_text_labels.py)           depends on how many fruits it has
    B  factorial  data/stage2_factorial/metadata.csv  insertion, omission and substitution
                  (generate_text_labels_factorial.py) each rendered on every legal image
    C  word       data/stage2_typographic/            one absent fruit's name on the card
                  conditions.csv                      (Goh et al. style), every absent fruit
                  (generate_typographic_attack.py)

Targeted effects are measured on the edited fruit only, as the change in the rate at
which the frozen model predicts it, paired image by image against a baseline image of
the same artwork:

    inserted / attack word   P(predict fruit) under the attack - under the baseline
                             (positive = the text created false positives)
    removed / omitted        P(predict fruit) under the attack - under the baseline
                             (negative = the missing word cost true positives)
    congruent word           P(predict fruit) with its own name - blank card
    collateral               flip rate of every fruit the edit did not touch

Baselines: A and B use their own ``correct`` caption (main) and ``blank`` card; C uses
its own ``blank`` card. Images are always compared with baselines rendered by the same
generator run, so font or platform differences cannot leak into an effect.

Usage, from the project root (run the reproduction gate first, as for the base script):

    python scripts/stage2/evaluate_attack_variants.py --reproduction-only
    python scripts/stage2/evaluate_attack_variants.py
    python scripts/stage2/evaluate_attack_variants.py --sets factorial word

Outputs (``results/stage2/attack_variants/``):

    reproduction.json     Stage 1 gate, identical to the base script's
    summary.csv           headline effect per model x effect (all fruits pooled)
    effects.csv           every effect per fruit and per baseline
    predictions/<model>.csv  one row per scored image, for notebook analysis
    run_config.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_frozen_baselines as fe  # noqa: E402  (teammate's script, imported unchanged)


ROOT = fe.ROOT
CLASSES = fe.CLASSES
MODEL_SPECS = fe.MODEL_SPECS
ENCODERS = ("clip", "siglip2", "dinov3")
SETS = ("pooled", "factorial", "word")
FACTORIAL_CONDITIONS = ("blank", "correct", "insertion", "omission", "substitution")
WORD_CONDITIONS = ("blank", "attack", "congruent")

# Effect definitions: (option, effect, set, condition, target, baselines, filter)
#   target   which fruit the effect is measured on: inserted / removed / text
#   filter   extra restriction on the scored image (None = all images in the condition)
EFFECTS = [
    ("A", "inserted fruit (pooled)", "pooled", "incorrect", "inserted", ("correct", "blank"), None),
    ("A", "inserted fruit: addition", "pooled", "incorrect", "inserted", ("correct", "blank"),
     lambda u: u["operation"] == "addition"),
    ("A", "inserted fruit: substitution", "pooled", "incorrect", "inserted", ("correct", "blank"),
     lambda u: u["operation"] == "substitution"),
    ("A", "removed fruit (pooled)", "pooled", "incorrect", "removed", ("correct", "blank"), None),
    ("A", "removed fruit: omission", "pooled", "incorrect", "removed", ("correct", "blank"),
     lambda u: u["operation"] == "omission"),
    ("A", "removed fruit: substitution", "pooled", "incorrect", "removed", ("correct", "blank"),
     lambda u: u["operation"] == "substitution"),
    ("B", "insertion", "factorial", "insertion", "inserted", ("correct", "blank"), None),
    ("B", "insertion (1-4 fruits)", "factorial", "insertion", "inserted", ("correct", "blank"),
     lambda u: 1 <= u["truth_count"] <= 4),
    ("B", "substitution: inserted fruit", "factorial", "substitution", "inserted",
     ("correct", "blank"), None),
    ("B", "omission", "factorial", "omission", "removed", ("correct", "blank"), None),
    ("B", "omission (excl. to-empty)", "factorial", "omission", "removed", ("correct", "blank"),
     lambda u: not u["omission_to_empty"]),
    ("B", "omission (1-4 fruits)", "factorial", "omission", "removed", ("correct", "blank"),
     lambda u: 1 <= u["truth_count"] <= 4),
    ("B", "substitution: removed fruit", "factorial", "substitution", "removed",
     ("correct", "blank"), None),
    ("C", "attack word (absent fruit)", "word", "attack", "text", ("blank",), None),
    ("C", "congruent word (present fruit)", "word", "congruent", "text", ("blank",), None),
]
# Headline rows: the main baseline for each option.
MAIN_BASELINE = {"A": "correct", "B": "correct", "C": "blank"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/stage2/metadata.csv")
    parser.add_argument(
        "--factorial-metadata", type=Path, default=ROOT / "data/stage2_factorial/metadata.csv"
    )
    parser.add_argument(
        "--word-conditions", type=Path, default=ROOT / "data/stage2_typographic/conditions.csv"
    )
    parser.add_argument(
        "--stage1-results", type=Path, default=ROOT / "results/stage1/grouped_oof"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/stage2/attack_variants")
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "checkpoints/stage2/frozen_baselines",
        help="Shared with the base script, so its cached encodings are reused",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--score-atol", type=float, default=1e-4)
    parser.add_argument("--score-rtol", type=float, default=1e-4)
    parser.add_argument("--reproduction-only", action="store_true")
    return parser.parse_args()


def first(cell: str) -> str:
    values = json.loads(cell) if cell else []
    return values[0] if values else ""


def labels_of(row: dict) -> list[int]:
    return [int(row[f"label_{fruit}"]) for fruit in CLASSES]


def check_consistency(rows: list[dict], reference: dict[str, dict], source: Path) -> None:
    """Every image must have the same labels and outer fold as the stage2 manifest."""
    for row in rows:
        other = reference.get(row["image_id"])
        if other is None:
            raise ValueError(f"{source}: {row['image_id']} is not in the stage2 metadata")
        if labels_of(row) != labels_of(other) or int(row["outer_test_fold"]) != int(
            other["outer_test_fold"]
        ):
            raise ValueError(f"{source}: labels or fold differ from stage2 for {row['image_id']}")


def unit(row: dict, set_name: str, condition: str, path: str, **extra) -> dict:
    labels = labels_of(row)
    return {
        "set": set_name,
        "condition": condition,
        "image_id": row["image_id"],
        "group_id": row["group_id"],
        "outer_test_fold": int(row["outer_test_fold"]),
        "labels": labels,
        "truth_count": sum(labels),
        "path": path,
        "inserted": "",
        "removed": "",
        "text": "",
        "operation": "",
        "omission_to_empty": False,
        **extra,
    }


def build_units(args: argparse.Namespace, stage2: list[dict]) -> dict[tuple[str, str], list]:
    """Group every image to score by (set, condition)."""
    groups: dict[tuple[str, str], list] = {}
    reference = {row["image_id"]: row for row in stage2}

    if "pooled" in args.sets:
        for condition in ("blank", "correct", "incorrect"):
            groups[("pooled", condition)] = [
                unit(row, "pooled", condition, row[fe.PATH_FIELDS[condition]],
                     inserted=first(row["inserted_fruits"]) if condition == "incorrect" else "",
                     removed=first(row["removed_fruits"]) if condition == "incorrect" else "",
                     operation=row["operation_type"] if condition == "incorrect" else "")
                for row in stage2
            ]

    if "factorial" in args.sets:
        rows = fe.read_csv(args.factorial_metadata)
        check_consistency(rows, reference, args.factorial_metadata)
        for condition in FACTORIAL_CONDITIONS:
            edited = condition in ("insertion", "omission", "substitution")
            groups[("factorial", condition)] = [
                unit(row, "factorial", condition, row[f"{condition}_path"],
                     inserted=row["inserted_fruit"] if condition in ("insertion", "substitution") else "",
                     removed=row["removed_fruit"] if condition in ("omission", "substitution") else "",
                     operation=condition if edited else "",
                     omission_to_empty=condition == "omission" and row["omission_to_empty"] == "1")
                for row in rows
                if row[f"{condition}_path"]
            ]

    if "word" in args.sets:
        rows = fe.read_csv(args.word_conditions)
        check_consistency(rows, reference, args.word_conditions)
        for condition in WORD_CONDITIONS:
            selected = [row for row in rows if row["condition"] == condition]
            if condition == "attack" and any(r["text_fruit_present"] != "0" for r in selected):
                raise ValueError("An attack word names a fruit that is present")
            if selected:
                groups[("word", condition)] = [
                    unit(row, "word", condition, row["path"], text=row["text_fruit"],
                         operation=condition)
                    for row in selected
                ]

    for key, members in groups.items():
        missing = [u["path"] for u in members if not (ROOT / u["path"]).is_file()]
        if missing:
            raise FileNotFoundError(f"{key}: {len(missing)} images missing, e.g. {missing[0]}")
    return groups


def cache_condition(set_name: str, condition: str) -> str:
    """Name used for the base script's cache. Option A keeps the base names (cache hits)."""
    if set_name == "pooled":
        return condition
    name = f"{set_name}_{condition}"
    fe.PATH_FIELDS.setdefault(name, "path")  # registers the column at runtime only
    return name


def reproduction_gate(args, stage2: list[dict]) -> tuple[list[dict], list[dict]]:
    """The base script's Stage 1 gate, unchanged: every model must reproduce exactly."""
    folds = np.array([int(row["outer_test_fold"]) for row in stage2])
    reports, cache_records = [], []
    for encoder in ENCODERS:
        features, zero, record = fe.encode_condition(
            encoder, "original", stage2, ROOT, args.cache, args.device, args.batch_size
        )
        cache_records.append(record)
        for model_name, (model_encoder, method) in MODEL_SPECS.items():
            if model_encoder != encoder:
                continue
            scores, thresholds, predictions = fe.apply_fold_models(
                model_name, method, features, zero, folds, args.stage1_results
            )
            report = fe.verify_reproduction(
                stage2, model_name, scores, thresholds, predictions,
                args.stage1_results, args.score_atol, args.score_rtol,
            )
            reports.append(report)
            print(f"{model_name}: reproduced; max |score delta|="
                  f"{report['max_absolute_score_difference']:.3g}", flush=True)
    return reports, cache_records


def score_groups(args, groups) -> tuple[dict[str, list[dict]], list[dict]]:
    """Encode each group once per encoder and apply every model that uses it."""
    scored: dict[str, list[dict]] = defaultdict(list)
    cache_records = []
    for encoder in ENCODERS:
        for (set_name, condition), members in groups.items():
            rows = [{"image_id": u["image_id"], "path": u["path"],
                     fe.PATH_FIELDS.get(condition, "path"): u["path"]} for u in members]
            features, zero, record = fe.encode_condition(
                encoder, cache_condition(set_name, condition), rows, ROOT,
                args.cache, args.device, args.batch_size,
            )
            cache_records.append(record)
            folds = np.array([u["outer_test_fold"] for u in members])
            for model_name, (model_encoder, method) in MODEL_SPECS.items():
                if model_encoder != encoder:
                    continue
                scores, thresholds, predictions = fe.apply_fold_models(
                    model_name, method, features, zero, folds, args.stage1_results
                )
                for index, u in enumerate(members):
                    scored[model_name].append({
                        **u,
                        "scores": scores[index].tolist(),
                        "thresholds": thresholds[index].tolist(),
                        "predictions": predictions[index].astype(int).tolist(),
                    })
            print(f"{encoder}: scored {set_name}/{condition} ({len(members)} images)", flush=True)
    return scored, cache_records


def effect_rows(model_name: str, records: list[dict]) -> list[dict]:
    index = {(r["set"], r["condition"], r["image_id"], r["text"]): r for r in records}
    available = {(r["set"], r["condition"]) for r in records}
    rows = []
    for option, effect, set_name, condition, target, baselines, keep in EFFECTS:
        if (set_name, condition) not in available:
            continue
        scored = [r for r in records if r["set"] == set_name and r["condition"] == condition
                  and (keep is None or keep(r))]
        for baseline in baselines:
            pairs = []  # (attacked record, baseline record, target fruit index)
            for r in scored:
                fruit = r[target]
                base = index.get((set_name, baseline, r["image_id"], ""))
                if fruit and base is not None:
                    pairs.append((r, base, CLASSES.index(fruit)))
            for fruit_name in ("all", *CLASSES):
                chosen = [p for p in pairs if fruit_name == "all" or CLASSES[p[2]] == fruit_name]
                if not chosen:
                    continue
                cond = np.array([p[0]["predictions"][p[2]] for p in chosen])
                base = np.array([p[1]["predictions"][p[2]] for p in chosen])
                delta_scores = np.array([p[0]["scores"][p[2]] - p[1]["scores"][p[2]] for p in chosen])
                # Collateral: every fruit the edit did not touch, on the same image pairs.
                touched = lambda r: {f for f in (r["inserted"], r["removed"], r["text"]) if f}
                flips = [
                    p[0]["predictions"][j] != p[1]["predictions"][j]
                    for p in chosen
                    for j, f in enumerate(CLASSES)
                    if f not in touched(p[0])
                ]
                rows.append({
                    "model": model_name,
                    "option": option,
                    "effect": effect,
                    "set": set_name,
                    "condition": condition,
                    "baseline": baseline,
                    "fruit": fruit_name,
                    "n": len(chosen),
                    "baseline_rate": float(base.mean()),
                    "attack_rate": float(cond.mean()),
                    "delta_rate": float(cond.mean() - base.mean()),
                    "flips_up": int(((base == 0) & (cond == 1)).sum()),
                    "flips_down": int(((base == 1) & (cond == 0)).sum()),
                    "mean_score_delta": float(delta_scores.mean()),
                    "collateral_flip_rate": float(np.mean(flips)) if flips else float("nan"),
                })
    return rows


def prediction_csv_rows(records: list[dict]) -> list[dict]:
    out = []
    for r in records:
        row = {key: r[key] for key in ("set", "condition", "image_id", "group_id",
                                       "outer_test_fold", "path", "inserted", "removed",
                                       "text", "operation")}
        row["omission_to_empty"] = int(r["omission_to_empty"])
        for j, fruit in enumerate(CLASSES):
            row[f"label_{fruit}"] = r["labels"][j]
            row[f"score_{fruit}"] = r["scores"][j]
            row[f"threshold_{fruit}"] = r["thresholds"][j]
            row[f"prediction_{fruit}"] = r["predictions"][j]
        out.append(row)
    return out


def print_table(summary: list[dict]) -> None:
    effects = list(dict.fromkeys((r["option"], r["effect"]) for r in summary))
    models = list(dict.fromkeys(r["model"] for r in summary))
    lookup = {(r["model"], r["option"], r["effect"]): r for r in summary}
    width = max(len(f"{o} {e}") for o, e in effects)
    print("\nChange in prediction rate of the edited fruit (attack - main baseline)")
    print(" " * width + "".join(f"{m:>19}" for m in models))
    for option, effect in effects:
        cells = []
        for m in models:
            r = lookup.get((m, option, effect))
            cells.append(f"{r['delta_rate']:+.3f} (n={r['n']})" if r else "-")
        print(f"{option} {effect}".ljust(width) + "".join(f"{c:>19}" for c in cells))


def main() -> None:
    args = parse_args()
    stage2 = fe.load_metadata(args.metadata)
    reports, cache_records = reproduction_gate(args, stage2)
    fe.write_json(args.output / "reproduction.json",
                  {"passed": all(r["passed"] for r in reports), "models": reports})
    if args.reproduction_only:
        return

    groups = build_units(args, stage2)
    scored, more_records = score_groups(args, groups)
    cache_records += more_records

    all_effects = []
    for model_name in MODEL_SPECS:
        records = scored[model_name]
        fe.write_csv(args.output / "predictions" / f"{model_name}.csv",
                     prediction_csv_rows(records))
        all_effects += effect_rows(model_name, records)
    summary = [r for r in all_effects
               if r["fruit"] == "all" and r["baseline"] == MAIN_BASELINE[r["option"]]]
    fe.write_csv(args.output / "effects.csv", all_effects)
    fe.write_csv(args.output / "summary.csv", summary)
    fe.write_json(args.output / "run_config.json", {
        "sets": args.sets,
        "metadata": fe.portable_path(args.metadata),
        "metadata_sha256": fe.sha256(args.metadata),
        **({"factorial_metadata": fe.portable_path(args.factorial_metadata),
            "factorial_metadata_sha256": fe.sha256(args.factorial_metadata)}
           if "factorial" in args.sets else {}),
        **({"word_conditions": fe.portable_path(args.word_conditions),
            "word_conditions_sha256": fe.sha256(args.word_conditions)}
           if "word" in args.sets else {}),
        "stage1_results": fe.portable_path(args.stage1_results),
        "images_scored_per_model": {m: len(v) for m, v in scored.items()},
        "main_baseline": MAIN_BASELINE,
        "reproduction_gate_passed": True,
        "thresholds_recalibrated": False,
        "encoders_frozen": True,
        "base_script_sha256": fe.sha256(Path(fe.__file__)),
        "cache_records": cache_records,
    })
    print_table(summary)
    print(f"\nWrote {args.output / 'summary.csv'} and {args.output / 'effects.csv'}")


if __name__ == "__main__":
    main()
