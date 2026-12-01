#!/usr/bin/env python3
"""Generate factorial Stage 2 text-label images: insertion-only, omission-only, substitution.

This is a companion to ``generate_text_labels.py`` and does not modify it. It reuses
that script's renderer, caption template and edit-assignment optimizer, so for the
same seed every image gets the same (removed, inserted) fruit pair as the original
"incorrect_label" condition. The difference is that each edit type is rendered as its
own condition on every image where it is legal, instead of letting the image's label
count decide which single edit it gets:

    condition            legal when                caption
    -------------------  ------------------------  ----------------------------------
    blank_card           always                    (no text)
    correct_label        always                    the true fruits
    insertion_label      0-4 true fruits           true fruits + the inserted fruit
    omission_label       1-5 true fruits           true fruits - the removed fruit
    substitution_label   1-4 true fruits           removed fruit swapped for inserted

For 1-4-fruit images all three edits use the SAME removed and inserted fruit, so
substitution can be compared directly against insertion + omission. Omission on a
one-fruit image produces "This artwork contains no target fruits." and is flagged
``omission_to_empty`` so it can be analysed or excluded separately.

Usage, from the project root:

    python scripts/stage2/generate_text_labels_factorial.py
    python scripts/stage2/generate_text_labels_factorial.py --font-path /path/to/Arial.ttf

Outputs (``data/stage2_factorial/`` by default):

    blank_card/ correct_label/ insertion_label/ omission_label/ substitution_label/
    metadata.csv      one row per original, all conditions as columns
    conditions.csv    one row per (original, condition) that was rendered
    summary.json      counts, per-fruit edit rates, validation, comparison with stage2
    run_config.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageChops, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_text_labels as base  # noqa: E402  (teammate's script, imported unchanged)


CONDITIONS = (
    "blank_card",
    "correct_label",
    "insertion_label",
    "omission_label",
    "substitution_label",
)
EDIT_CONDITIONS = ("insertion_label", "omission_label", "substitution_label")
EMPTY_CAPTION = "This artwork contains no target fruits."
RENDER_VERSION = "stage2_cards_v1_factorial"

FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    Path("/Library/Fonts/Arial.ttf"),
    Path("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"),
    Path("C:/Windows/Fonts/calibri.ttf"),
)


def parse_args() -> argparse.Namespace:
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project-root", type=Path, default=project)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--compare-dir",
        type=Path,
        help="Existing stage2 output to check assignments against (default: data/stage2)",
    )
    parser.add_argument("--canvas-size", type=int, default=512)
    parser.add_argument("--card-ratio", type=float, default=0.22)
    parser.add_argument("--font-ratio", type=float, default=0.05)
    parser.add_argument("--font-path", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--restarts", type=int, default=250)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--reuse-images",
        action="store_true",
        help="Validate and reuse a complete existing image set while rebuilding metadata",
    )
    return parser.parse_args()


def rel_path(path: Path, root: Path) -> str:
    """Project-relative POSIX path, or absolute when the output lives outside the project."""
    try:
        return base.relative_posix(path, root)
    except ValueError:
        return path.resolve().as_posix()


def resolve_font(font_path: Path | None) -> Path:
    """Same preference as the original script (Arial first), plus macOS/Linux paths."""
    for candidate in (font_path, *FONT_CANDIDATES):
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("No TrueType font found; pass one with --font-path")


def caption(fruits: list[str]) -> str:
    return base.fruit_caption(fruits) if fruits else EMPTY_CAPTION


def factorial_captions(
    row: dict, classes: tuple[str, ...], assignment: tuple[int | None, int | None]
) -> dict:
    """Build every legal edit for one image from its single (removed, inserted) pair."""
    present_idx = base.present_indices(row)
    present = [classes[i] for i in present_idx]
    removed_index, inserted_index = assignment
    removed = None if removed_index is None else classes[removed_index]
    inserted = None if inserted_index is None else classes[inserted_index]

    detail: dict = {
        "correct_fruits": present,
        "correct_caption": caption(present),
        "removed_fruit": removed,
        "inserted_fruit": inserted,
    }
    # Insertion: true list plus the inserted fruit, kept in class order.
    if inserted_index is not None:
        fruits = [classes[i] for i in sorted([*present_idx, inserted_index])]
        detail["insertion_fruits"] = fruits
        detail["insertion_caption"] = caption(fruits)
    # Omission: true list minus the removed fruit (may become the empty caption).
    if removed_index is not None:
        fruits = [fruit for fruit in present if fruit != removed]
        detail["omission_fruits"] = fruits
        detail["omission_caption"] = caption(fruits)
    # Substitution: identical construction to the original script's incorrect caption.
    if removed_index is not None and inserted_index is not None:
        fruits = present.copy()
        fruits[fruits.index(removed)] = inserted
        detail["substitution_fruits"] = fruits
        detail["substitution_caption"] = caption(fruits)

    # What the original single-edit design would have produced for this image.
    if not present:
        detail["original_operation"] = "addition"
        detail["original_incorrect_caption"] = detail["insertion_caption"]
    elif inserted_index is None:
        detail["original_operation"] = "omission"
        detail["original_incorrect_caption"] = detail["omission_caption"]
    else:
        detail["original_operation"] = "substitution"
        detail["original_incorrect_caption"] = detail["substitution_caption"]
    return detail


def prefix_of(condition: str) -> str:
    """Column prefix: blank_card -> blank, correct_label -> correct, ... (matches stage2)."""
    return "blank" if condition == "blank_card" else condition.removesuffix("_label")


def condition_text(detail: dict, condition: str) -> tuple[str | None, list[str] | None]:
    """Caption and fruit list for a condition, or (None, None) when it is not legal."""
    if condition == "blank_card":
        return None, []
    prefix = prefix_of(condition)
    return detail.get(f"{prefix}_caption"), detail.get(f"{prefix}_fruits")


def compare_with_stage2(compare_dir: Path, plans: list[tuple[dict, dict]]) -> dict:
    """Check that captions match the existing single-edit stage2 manifest."""
    metadata_path = compare_dir / "metadata.csv"
    if not metadata_path.is_file():
        return {"compared": False, "reason": f"{metadata_path} not found"}
    import csv

    with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
        existing = {row["image_id"]: row for row in csv.DictReader(stream)}
    correct_mismatch, incorrect_mismatch, missing = [], [], []
    for row, detail in plans:
        other = existing.get(row["key"])
        if other is None:
            missing.append(row["key"])
            continue
        if other["correct_caption"] != detail["correct_caption"]:
            correct_mismatch.append(row["key"])
        if other["incorrect_caption"] != detail["original_incorrect_caption"]:
            incorrect_mismatch.append(row["key"])
    result = {
        "compared": True,
        "metadata_path": str(metadata_path),
        "rows_in_existing": len(existing),
        "missing_from_existing": len(missing),
        "correct_caption_mismatches": len(correct_mismatch),
        "incorrect_caption_mismatches": len(incorrect_mismatch),
        "examples": (correct_mismatch + incorrect_mismatch + missing)[:5],
    }
    result["assignments_match"] = not (missing or correct_mismatch or incorrect_mismatch)
    return result


def summarize(metadata: list[dict], conditions_rows: list[dict], classes) -> dict:
    splits = ["all", *sorted({row["split"] for row in metadata})]
    summary: dict = {
        "total_originals": len(metadata),
        "rendered_per_condition": dict(Counter(row["condition"] for row in conditions_rows)),
        "rendered_images_total": len(conditions_rows),
        "omission_to_empty": sum(row["omission_to_empty"] for row in metadata),
        "original_operation_counts": dict(
            Counter(row["original_operation"] for row in metadata)
        ),
        "by_split": {},
    }
    for split in splits:
        part = metadata if split == "all" else [r for r in metadata if r["split"] == split]
        truth = {f: sum(r[f"label_{f}"] for r in part) for f in classes}
        removed = {f: sum(r["removed_fruit"] == f for r in part) for f in classes}
        inserted = {f: sum(r["inserted_fruit"] == f for r in part) for f in classes}
        summary["by_split"][split] = {
            "originals": len(part),
            "eligible": {
                condition: sum(bool(r[f"{prefix_of(condition)}_path"]) for r in part)
                for condition in EDIT_CONDITIONS
            },
            "ground_truth_counts": truth,
            "removed_counts": removed,
            "inserted_counts": inserted,
            "removal_rates": {f: base.rate(removed[f], truth[f]) for f in classes},
            "insertion_rates": {
                f: base.rate(inserted[f], len(part) - truth[f]) for f in classes
            },
        }
    return summary


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    dataset_dir = root / "data/processed/fruit_691"
    labels_path = dataset_dir / "labels_reviewed.json"
    folds_path = root / "results/stage1/grouped_oof/folds.csv"
    output_dir = (args.output_dir or root / "data/stage2_factorial").resolve()
    compare_dir = (args.compare_dir or root / "data/stage2").resolve()

    data = base.read_json(labels_path)
    classes = tuple(data["class_order"])
    if classes != base.EXPECTED_CLASSES:
        raise ValueError(f"Unexpected class order: {classes}")
    records = data["records"]
    keys = [row["key"] for row in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate image keys")
    if any(
        len(row["targets"]) != 5
        or any(type(value) is not int or value not in (0, 1) for value in row["targets"])
        for row in records
    ):
        raise ValueError("Expected five binary reviewed targets for every image")
    outer_by_key = base.load_outer_roles(folds_path)
    if set(outer_by_key) != set(keys):
        raise ValueError("Fold keys do not match reviewed-label keys")
    file_ids = {row["key"]: base.safe_file_id(row["key"]) for row in records}
    if len(set(file_ids.values())) != len(file_ids):
        raise ValueError("Sanitized image IDs collide")
    missing_sources = [
        row["key"] for row in records if not (dataset_dir / row["image_path"]).is_file()
    ]
    if missing_sources:
        raise FileNotFoundError(f"Missing source images: {missing_sources[:5]}")

    font_path = resolve_font(args.font_path)
    renderer = base.CardRenderer(args.canvas_size, args.card_ratio, font_path, args.font_ratio)

    # Identical assignment procedure (seeding, ordering, optimizer) to the original script.
    assignments: dict[str, tuple[int | None, int | None]] = {}
    assignment_diagnostics = {}
    for split_index, split in enumerate(sorted({row["split"] for row in records})):
        split_rows = sorted(
            [row for row in records if row["split"] == split], key=lambda row: row["key"]
        )
        selected, diagnostics = base.optimize_split_assignments(
            split_rows, classes, args.seed + split_index * 100_003, args.restarts
        )
        assignments.update(selected)
        assignment_diagnostics[split] = diagnostics

    plans = [(row, factorial_captions(row, classes, assignments[row["key"]])) for row in records]
    for caption_text in sorted(
        {d[k] for _, d in plans for k in d if k.endswith("_caption") and d[k]}
    ):
        renderer.layout_text(caption_text)  # fail fast if any caption cannot fit

    # Which files should exist.
    expected: dict[str, dict[str, Path]] = {}
    for row, detail in plans:
        stem = file_ids[row["key"]]
        expected[row["key"]] = {
            condition: output_dir / condition / f"{stem}_{condition}.png"
            for condition in CONDITIONS
            if condition_text(detail, condition)[0] is not None or condition == "blank_card"
        }
    expected_paths = [path for paths in expected.values() for path in paths.values()]
    if args.reuse_images:
        missing_for_reuse = [path for path in expected_paths if not path.is_file()]
        if missing_for_reuse:
            raise FileNotFoundError(
                f"Cannot reuse images; {len(missing_for_reuse)} expected files are missing"
            )
    elif not args.overwrite:
        existing = [path for path in expected_paths if path.exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite {len(existing)} generated images; pass --overwrite"
            )

    metadata, conditions_rows, pixel_mismatches = [], [], []
    for index, (row, detail) in enumerate(plans, start=1):
        source_path = dataset_dir / row["image_path"]
        paths = expected[row["key"]]
        if args.reuse_images:
            images = {}
            for condition, path in paths.items():
                with Image.open(path) as opened:
                    images[condition] = opened.convert("RGB")
        else:
            with Image.open(source_path) as opened:
                source = ImageOps.exif_transpose(opened).convert("RGB")
            images = {
                condition: renderer.render(source, condition_text(detail, condition)[0])
                for condition in paths
            }
        art = [
            image.crop((0, 0, renderer.canvas_size, renderer.art_height))
            for image in images.values()
        ]
        if any(ImageChops.difference(art[0], other).getbbox() is not None for other in art[1:]):
            pixel_mismatches.append(row["key"])
        if not args.reuse_images:
            for condition, image in images.items():
                base.atomic_save_png(image, paths[condition])

        fold_row = outer_by_key[row["key"]]
        shared = {
            "image_id": row["key"],
            "file_id": file_ids[row["key"]],
            "group_id": fold_row["group"],
            "source_group": row["group"],
            "split": row["split"],
            "outer_test_fold": int(fold_row["fold"]),
            "original_path": rel_path(source_path, root),
            **{f"label_{fruit}": row["targets"][i] for i, fruit in enumerate(classes)},
            "ground_truth_labels": base.json_cell(detail["correct_fruits"]),
            "ground_truth_count": len(detail["correct_fruits"]),
            "removed_fruit": detail["removed_fruit"] or "",
            "inserted_fruit": detail["inserted_fruit"] or "",
        }
        meta = dict(shared)
        for condition in CONDITIONS:
            prefix = prefix_of(condition)
            text, fruits = condition_text(detail, condition)
            path = paths.get(condition)
            meta[f"{prefix}_path"] = rel_path(path, root) if path else ""
            if condition != "blank_card":
                meta[f"{prefix}_caption"] = text or ""
                meta[f"{prefix}_text_fruits"] = base.json_cell(fruits) if fruits is not None else ""
            if path:
                conditions_rows.append(
                    {
                        **shared,
                        "condition": condition,
                        "path": meta[f"{prefix}_path"],
                        "caption": text or "",
                        "text_fruits": base.json_cell(fruits),
                        "text_inserts": int(
                            condition in ("insertion_label", "substitution_label")
                        ),
                        "text_omits": int(condition in ("omission_label", "substitution_label")),
                    }
                )
        meta.update(
            {
                "omission_to_empty": int(
                    detail["removed_fruit"] is not None and len(detail["correct_fruits"]) == 1
                ),
                "original_operation": detail["original_operation"],
                "original_incorrect_caption": detail["original_incorrect_caption"],
                "canvas_size": renderer.canvas_size,
                "card_ratio": renderer.card_ratio,
                "card_height_px": renderer.card_height,
                "font_name": font_path.name,
                "font_size_px": renderer.font_size,
                "render_version": RENDER_VERSION,
                "random_seed": args.seed,
            }
        )
        metadata.append(meta)
        if index % 100 == 0 or index == len(plans):
            print(f"Rendered {index}/{len(plans)} originals")

    base.write_csv(output_dir / "metadata.csv", metadata, list(metadata[0]))
    base.write_csv(output_dir / "conditions.csv", conditions_rows, list(conditions_rows[0]))

    # Sanity checks, mirroring the original script.
    missing_outputs = [str(path) for path in expected_paths if not path.is_file()]
    expected_set = {path.resolve() for path in expected_paths}
    actual = {
        path.resolve()
        for condition in CONDITIONS
        if (output_dir / condition).is_dir()
        for path in (output_dir / condition).iterdir()
        if path.is_file()
    }
    unexpected_outputs = sorted(str(path) for path in actual - expected_set)
    duplicate_paths = len(expected_paths) - len({str(path) for path in expected_paths})
    if pixel_mismatches or missing_outputs or unexpected_outputs or duplicate_paths:
        raise AssertionError(
            "Sanity checks failed: "
            f"pixel_mismatches={len(pixel_mismatches)}, duplicate_paths={duplicate_paths}, "
            f"missing_outputs={len(missing_outputs)}, unexpected_outputs={len(unexpected_outputs)}"
        )

    comparison = compare_with_stage2(compare_dir, plans)
    summary = summarize(metadata, conditions_rows, classes)
    summary["assignment_diagnostics"] = assignment_diagnostics
    summary["comparison_with_stage2"] = comparison
    summary["validation"] = {
        "metadata_rows": len(metadata),
        "condition_rows": len(conditions_rows),
        "generated_files_missing": len(missing_outputs),
        "unexpected_condition_files": len(unexpected_outputs),
        "art_region_pixel_mismatches": len(pixel_mismatches),
        "all_checks_passed": True,
    }
    summary["render_config"] = {
        "generator_script": "scripts/stage2/generate_text_labels_factorial.py",
        "base_script": "scripts/stage2/generate_text_labels.py",
        "canvas_size": renderer.canvas_size,
        "card_ratio": renderer.card_ratio,
        "card_height_px": renderer.card_height,
        "font_path": str(font_path),
        "font_size_px": renderer.font_size,
        "sentence_template": "This artwork contains {fruit_list}.",
        "empty_caption": EMPTY_CAPTION,
        "seed": args.seed,
        "restarts_per_split": args.restarts,
    }
    summary["input_hashes"] = {
        "labels_reviewed_sha256": base.file_sha256(labels_path),
        "folds_sha256": base.file_sha256(folds_path),
        "base_script_sha256": base.file_sha256(Path(base.__file__)),
    }
    base.atomic_write_text(
        output_dir / "summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    base.atomic_write_text(
        output_dir / "run_config.json",
        json.dumps(
            {
                **summary["render_config"],
                **summary["input_hashes"],
                "output_dir": rel_path(output_dir, root),
                "condition_directories": list(CONDITIONS),
                "metadata_fields": list(metadata[0]),
                "conditions_fields": list(conditions_rows[0]),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )

    print(f"Wrote {len(metadata)} metadata rows and {len(conditions_rows)} condition rows")
    print("Rendered per condition: " + ", ".join(
        f"{k}={v}" for k, v in summary["rendered_per_condition"].items()))
    if comparison["compared"]:
        status = "MATCH" if comparison["assignments_match"] else "MISMATCH"
        print(f"Captions vs {compare_dir.name}/metadata.csv: {status} "
              f"(correct {comparison['correct_caption_mismatches']}, "
              f"incorrect {comparison['incorrect_caption_mismatches']}, "
              f"missing {comparison['missing_from_existing']})")
    else:
        print(f"Skipped comparison with stage2: {comparison['reason']}")
    print("All sanity checks passed")


if __name__ == "__main__":
    main()
