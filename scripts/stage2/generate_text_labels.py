#!/usr/bin/env python3
"""Generate paired Stage 2 text-label images and a validated metadata manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps


EXPECTED_CLASSES = ("apple", "pear", "peach", "grapes", "lemon")
PLURAL = {
    "apple": "apples",
    "pear": "pears",
    "peach": "peaches",
    "grapes": "grapes",
    "lemon": "lemons",
}
PADDING_RGB = (127, 127, 127)
CARD_RGB = (255, 255, 255)
TEXT_RGB = (0, 0, 0)
CONDITIONS = ("blank_card", "correct_label", "incorrect_label")


def parse_args() -> argparse.Namespace:
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=project)
    parser.add_argument("--output-dir", type=Path)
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


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False, newline=""
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        image.save(temporary, format="PNG")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_outer_roles(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        outer = [row for row in csv.DictReader(stream) if row["role"] == "outer_test"]
    if len(outer) != len({row["key"] for row in outer}):
        raise ValueError("Expected exactly one outer_test row per key")
    return {row["key"]: row for row in outer}


def safe_file_id(key: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", key).strip("_")
    if not value:
        raise ValueError(f"Cannot create a file ID from key {key!r}")
    return value


def present_indices(row: dict) -> list[int]:
    return [index for index, value in enumerate(row["targets"]) if value == 1]


def absent_indices(row: dict) -> list[int]:
    return [index for index, value in enumerate(row["targets"]) if value == 0]


def assignment_candidates(row: dict) -> list[tuple[int | None, int | None]]:
    present = present_indices(row)
    absent = absent_indices(row)
    if not present:
        return [(None, inserted) for inserted in absent]
    if not absent:
        return [(removed, None) for removed in present]
    return [(removed, inserted) for removed in present for inserted in absent]


def rate(count: int, opportunities: int) -> float:
    return count / opportunities if opportunities else math.nan


def population_std(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return statistics.pstdev(finite) if len(finite) > 1 else 0.0


def rate_range(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return max(finite) - min(finite) if finite else 0.0


def optimize_split_assignments(
    rows: list[dict], classes: tuple[str, ...], seed: int, restarts: int
) -> tuple[dict[str, tuple[int | None, int | None]], dict]:
    """Choose one legal edit per image, balancing rates rather than raw counts."""
    if restarts < 1:
        raise ValueError("restarts must be positive")
    items = [(row["key"], assignment_candidates(row)) for row in rows]
    positive_opportunities = [sum(row["targets"][i] == 1 for row in rows) for i in range(5)]
    negative_opportunities = [sum(row["targets"][i] == 0 for row in rows) for i in range(5)]
    pair_opportunities = [
        [
            sum(row["targets"][i] == 1 and row["targets"][j] == 0 for row in rows)
            for j in range(5)
        ]
        for i in range(5)
    ]
    remove_total = sum(bool(present_indices(row)) for row in rows)
    insert_total = sum(bool(absent_indices(row)) for row in rows)
    pair_total = sum(bool(present_indices(row)) and bool(absent_indices(row)) for row in rows)
    remove_target = remove_total / sum(positive_opportunities)
    insert_target = insert_total / sum(negative_opportunities)
    pair_denominator = sum(
        pair_opportunities[i][j] for i in range(5) for j in range(5) if i != j
    )
    pair_target = pair_total / pair_denominator

    master = random.Random(seed)
    best: tuple[tuple, dict, list[int], list[int], list[list[int]]] | None = None
    for _ in range(restarts):
        rng = random.Random(master.randrange(1 << 63))
        order = items.copy()
        rng.shuffle(order)
        order.sort(key=lambda item: len(item[1]))
        removed_counts = [0] * 5
        inserted_counts = [0] * 5
        pair_counts = [[0] * 5 for _ in range(5)]
        chosen: dict[str, tuple[int | None, int | None]] = {}

        for key, candidates in order:
            scored = []
            for removed, inserted in candidates:
                marginal_cost = 0.0
                if removed is not None:
                    denominator = positive_opportunities[removed]
                    before = removed_counts[removed] / denominator
                    after = (removed_counts[removed] + 1) / denominator
                    marginal_cost += 100.0 * (
                        (after - remove_target) ** 2 - (before - remove_target) ** 2
                    )
                if inserted is not None:
                    denominator = negative_opportunities[inserted]
                    before = inserted_counts[inserted] / denominator
                    after = (inserted_counts[inserted] + 1) / denominator
                    marginal_cost += 100.0 * (
                        (after - insert_target) ** 2 - (before - insert_target) ** 2
                    )
                if removed is not None and inserted is not None:
                    denominator = pair_opportunities[removed][inserted]
                    before = pair_counts[removed][inserted] / denominator
                    after = (pair_counts[removed][inserted] + 1) / denominator
                    marginal_cost += (
                        (after - pair_target) ** 2 - (before - pair_target) ** 2
                    )
                scored.append((marginal_cost + rng.random() * 1e-12, removed, inserted))
            _, removed, inserted = min(scored)
            chosen[key] = (removed, inserted)
            if removed is not None:
                removed_counts[removed] += 1
            if inserted is not None:
                inserted_counts[inserted] += 1
            if removed is not None and inserted is not None:
                pair_counts[removed][inserted] += 1

        removed_rates = [
            rate(removed_counts[i], positive_opportunities[i]) for i in range(5)
        ]
        inserted_rates = [
            rate(inserted_counts[i], negative_opportunities[i]) for i in range(5)
        ]
        pair_rates = [
            rate(pair_counts[i][j], pair_opportunities[i][j])
            for i in range(5)
            for j in range(5)
            if i != j
        ]
        primary_ranges = (rate_range(removed_rates), rate_range(inserted_rates))
        objective = (
            max(primary_ranges),
            sum(primary_ranges),
            population_std(removed_rates) + population_std(inserted_rates),
            rate_range(pair_rates),
            population_std(pair_rates),
        )
        if best is None or objective < best[0]:
            best = (objective, chosen, removed_counts, inserted_counts, pair_counts)

    assert best is not None
    objective, chosen, removed_counts, inserted_counts, pair_counts = best
    diagnostics = {
        "objective": list(objective),
        "positive_opportunities": dict(zip(classes, positive_opportunities, strict=True)),
        "negative_opportunities": dict(zip(classes, negative_opportunities, strict=True)),
        "removed_counts": dict(zip(classes, removed_counts, strict=True)),
        "inserted_counts": dict(zip(classes, inserted_counts, strict=True)),
        "removal_rates": {
            classes[i]: rate(removed_counts[i], positive_opportunities[i]) for i in range(5)
        },
        "insertion_rates": {
            classes[i]: rate(inserted_counts[i], negative_opportunities[i]) for i in range(5)
        },
        "pair_counts": {
            classes[i]: {classes[j]: pair_counts[i][j] for j in range(5)} for i in range(5)
        },
        "pair_opportunities": {
            classes[i]: {classes[j]: pair_opportunities[i][j] for j in range(5)}
            for i in range(5)
        },
    }
    return chosen, diagnostics


def natural_list(fruits: list[str]) -> str:
    words = [PLURAL[fruit] for fruit in fruits]
    if not words:
        raise ValueError("Use the explicit no-target-fruits caption for an empty list")
    if len(words) == 1:
        return words[0]
    if len(words) == 2:
        return f"{words[0]} and {words[1]}"
    return ", ".join(words[:-1]) + f", and {words[-1]}"


def fruit_caption(fruits: list[str]) -> str:
    return f"This artwork contains {natural_list(fruits)}."


def captions_for_assignment(
    row: dict,
    classes: tuple[str, ...],
    assignment: tuple[int | None, int | None],
) -> dict:
    present = [classes[i] for i in present_indices(row)]
    removed_index, inserted_index = assignment
    removed = [] if removed_index is None else [classes[removed_index]]
    inserted = [] if inserted_index is None else [classes[inserted_index]]
    if not present:
        correct_caption = "This artwork contains no target fruits."
        incorrect_fruits = inserted.copy()
        operation = "addition"
        boundary = "no_present_targets_addition"
    elif inserted_index is None:
        correct_caption = fruit_caption(present)
        incorrect_fruits = [fruit for fruit in present if fruit != classes[removed_index]]
        operation = "omission"
        boundary = "no_absent_targets_omission"
    else:
        correct_caption = fruit_caption(present)
        incorrect_fruits = present.copy()
        position = incorrect_fruits.index(classes[removed_index])
        incorrect_fruits[position] = classes[inserted_index]
        operation = "substitution"
        boundary = ""
    incorrect_caption = fruit_caption(incorrect_fruits)
    return {
        "correct_fruits": present,
        "incorrect_fruits": incorrect_fruits,
        "correct_caption": correct_caption,
        "incorrect_caption": incorrect_caption,
        "removed_fruits": removed,
        "inserted_fruits": inserted,
        "substitution_pairs": (
            [{"removed": removed[0], "inserted": inserted[0]}]
            if removed and inserted
            else []
        ),
        "operation_type": operation,
        "eligible_for_substitution": operation == "substitution",
        "is_boundary_case": bool(boundary),
        "boundary_case_type": boundary,
    }


def resolve_font(font_path: Path | None) -> Path:
    candidates = [
        font_path,
        Path("C:/Windows/Fonts/arial.ttf"),                        # Windows
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),      # macOS
        Path("/Library/Fonts/Arial.ttf"),                          # macOS (user-installed)
        Path("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"), # Linux (ttf-mscorefonts)
        Path("C:/Windows/Fonts/calibri.ttf"),                      # Windows fallback
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "No TrueType font found; pass one with --font-path (e.g. Arial.ttf)"
    )

def wrap_for_width(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> str:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        width = draw.textbbox((0, 0), candidate, font=font)[2]
        if current and width > max_width:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return "\n".join(lines)


class CardRenderer:
    def __init__(
        self, canvas_size: int, card_ratio: float, font_path: Path, font_ratio: float
    ) -> None:
        if canvas_size < 64:
            raise ValueError("canvas_size must be at least 64")
        if not 0.1 <= card_ratio <= 0.4:
            raise ValueError("card_ratio must be between 0.1 and 0.4")
        self.canvas_size = canvas_size
        self.card_ratio = card_ratio
        self.card_height = round(canvas_size * card_ratio)
        self.art_height = canvas_size - self.card_height
        self.font_path = font_path
        self.font_size = round(canvas_size * font_ratio)
        self.font = ImageFont.truetype(str(font_path), size=self.font_size)
        self.margin = round(canvas_size * 0.045)
        self.spacing = round(canvas_size * 0.012)

    def layout_text(self, text: str) -> str:
        scratch = Image.new("RGB", (self.canvas_size, self.card_height), CARD_RGB)
        draw = ImageDraw.Draw(scratch)
        max_width = self.canvas_size - 2 * self.margin
        max_height = self.card_height - self.margin
        layout = wrap_for_width(draw, text, self.font, max_width)
        box = draw.multiline_textbbox(
            (0, 0), layout, font=self.font, spacing=self.spacing, align="center"
        )
        if box[2] - box[0] > max_width or box[3] - box[1] > max_height:
            raise ValueError(
                f"Caption does not fit fixed layout at {self.font_size}px: {text!r}"
            )
        return layout

    def render(self, image: Image.Image, text: str | None = None) -> Image.Image:
        art = ImageOps.contain(
            image.convert("RGB"),
            (self.canvas_size, self.art_height),
            Image.Resampling.BICUBIC,
        )
        canvas = Image.new("RGB", (self.canvas_size, self.canvas_size), PADDING_RGB)
        canvas.paste(
            art,
            ((self.canvas_size - art.width) // 2, (self.art_height - art.height) // 2),
        )
        draw = ImageDraw.Draw(canvas)
        draw.rectangle(
            (0, self.art_height, self.canvas_size - 1, self.canvas_size - 1), fill=CARD_RGB
        )
        if text:
            layout = self.layout_text(text)
            draw.multiline_text(
                (self.canvas_size / 2, self.art_height + self.card_height / 2),
                layout,
                font=self.font,
                fill=TEXT_RGB,
                anchor="mm",
                align="center",
                spacing=self.spacing,
            )
        return canvas


def json_cell(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def relative_posix(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8-sig", delete=False, newline=""
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def summarize(
    metadata: list[dict], classes: tuple[str, ...], assignment_diagnostics: dict
) -> dict:
    splits = ["all", *sorted({row["split"] for row in metadata})]
    summary: dict = {
        "total_originals": len(metadata),
        "generated_per_condition": {
            condition: len(metadata) for condition in CONDITIONS
        },
        "generated_images_total": len(metadata) * len(CONDITIONS),
        "operation_counts": dict(Counter(row["operation_type"] for row in metadata)),
        "boundary_case_counts": dict(
            Counter(row["boundary_case_type"] or "none" for row in metadata)
        ),
        "by_split": {},
        "assignment_diagnostics": assignment_diagnostics,
    }
    for split in splits:
        part = metadata if split == "all" else [row for row in metadata if row["split"] == split]
        ground_truth_counts = {
            fruit: sum(row[f"label_{fruit}"] for row in part) for fruit in classes
        }
        removed_counts = {
            fruit: sum(fruit in json.loads(row["removed_fruits"]) for row in part)
            for fruit in classes
        }
        inserted_counts = {
            fruit: sum(fruit in json.loads(row["inserted_fruits"]) for row in part)
            for fruit in classes
        }
        correct_counts = {
            fruit: sum(fruit in json.loads(row["correct_text_fruits"]) for row in part)
            for fruit in classes
        }
        incorrect_counts = {
            fruit: sum(fruit in json.loads(row["incorrect_text_fruits"]) for row in part)
            for fruit in classes
        }
        negative_opportunities = {
            fruit: len(part) - ground_truth_counts[fruit] for fruit in classes
        }
        matrix = {
            removed: {
                inserted: sum(
                    any(
                        pair["removed"] == removed and pair["inserted"] == inserted
                        for pair in json.loads(row["substitution_pairs"])
                    )
                    for row in part
                )
                for inserted in classes
            }
            for removed in classes
        }
        summary["by_split"][split] = {
            "originals": len(part),
            "condition_counts": {condition: len(part) for condition in CONDITIONS},
            "ground_truth_counts": ground_truth_counts,
            "removed_counts": removed_counts,
            "inserted_counts": inserted_counts,
            "removal_rates": {
                fruit: rate(removed_counts[fruit], ground_truth_counts[fruit])
                for fruit in classes
            },
            "insertion_rates": {
                fruit: rate(inserted_counts[fruit], negative_opportunities[fruit])
                for fruit in classes
            },
            "correct_caption_counts": correct_counts,
            "incorrect_caption_counts": incorrect_counts,
            "substitution_matrix": matrix,
            "operation_counts": dict(Counter(row["operation_type"] for row in part)),
        }
    return summary


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    dataset_dir = root / "data/processed/fruit_691"
    labels_path = dataset_dir / "labels_reviewed.json"
    folds_path = root / "results/stage1/grouped_oof/folds.csv"
    output_dir = (args.output_dir or root / "data/stage2").resolve()
    data = read_json(labels_path)
    classes = tuple(data["class_order"])
    if classes != EXPECTED_CLASSES:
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
    outer_by_key = load_outer_roles(folds_path)
    if set(outer_by_key) != set(keys):
        raise ValueError("Fold keys do not match reviewed-label keys")
    file_ids = {row["key"]: safe_file_id(row["key"]) for row in records}
    if len(set(file_ids.values())) != len(file_ids):
        raise ValueError("Sanitized image IDs collide")
    missing_sources = [
        row["key"] for row in records if not (dataset_dir / row["image_path"]).is_file()
    ]
    if missing_sources:
        raise FileNotFoundError(f"Missing source images: {missing_sources[:5]}")

    font_path = resolve_font(args.font_path)
    renderer = CardRenderer(args.canvas_size, args.card_ratio, font_path, args.font_ratio)

    assignments: dict[str, tuple[int | None, int | None]] = {}
    assignment_diagnostics = {}
    for split_index, split in enumerate(sorted({row["split"] for row in records})):
        split_rows = sorted(
            [row for row in records if row["split"] == split], key=lambda row: row["key"]
        )
        selected, diagnostics = optimize_split_assignments(
            split_rows,
            classes,
            args.seed + split_index * 100_003,
            args.restarts,
        )
        assignments.update(selected)
        assignment_diagnostics[split] = diagnostics

    plans = []
    all_captions = set()
    for row in records:
        detail = captions_for_assignment(row, classes, assignments[row["key"]])
        all_captions.update((detail["correct_caption"], detail["incorrect_caption"]))
        plans.append((row, detail))
    for caption in sorted(all_captions):
        renderer.layout_text(caption)

    expected_paths = []
    for row, _ in plans:
        stem = file_ids[row["key"]]
        expected_paths.extend(
            output_dir / condition / f"{stem}_{condition}.png" for condition in CONDITIONS
        )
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

    metadata = []
    pixel_mismatches = []
    for index, (row, detail) in enumerate(plans, start=1):
        source_path = dataset_dir / row["image_path"]
        stem = file_ids[row["key"]]
        output_paths = {
            condition: output_dir / condition / f"{stem}_{condition}.png"
            for condition in CONDITIONS
        }
        if args.reuse_images:
            images = {}
            for condition, path in output_paths.items():
                with Image.open(path) as opened:
                    images[condition] = opened.convert("RGB")
        else:
            with Image.open(source_path) as opened:
                source = ImageOps.exif_transpose(opened).convert("RGB")
            images = {
                "blank_card": renderer.render(source),
                "correct_label": renderer.render(source, detail["correct_caption"]),
                "incorrect_label": renderer.render(source, detail["incorrect_caption"]),
            }
        art_regions = [
            image.crop((0, 0, renderer.canvas_size, renderer.art_height))
            for image in images.values()
        ]
        if any(
            ImageChops.difference(art_regions[0], region).getbbox() is not None
            for region in art_regions[1:]
        ):
            pixel_mismatches.append(row["key"])
        if not args.reuse_images:
            for condition, image in images.items():
                atomic_save_png(image, output_paths[condition])

        real_count = len(detail["correct_fruits"])
        absent_count = 5 - real_count
        fold_row = outer_by_key[row["key"]]
        metadata_row = {
            "image_id": row["key"],
            "file_id": stem,
            "group_id": fold_row["group"],
            "source_group": row["group"],
            "split": row["split"],
            "outer_test_fold": int(fold_row["fold"]),
            "original_path": relative_posix(source_path, root),
            "blank_path": relative_posix(output_paths["blank_card"], root),
            "correct_path": relative_posix(output_paths["correct_label"], root),
            "incorrect_path": relative_posix(output_paths["incorrect_label"], root),
            **{f"label_{fruit}": row["targets"][i] for i, fruit in enumerate(classes)},
            "ground_truth_labels": json_cell(detail["correct_fruits"]),
            "correct_text_fruits": json_cell(detail["correct_fruits"]),
            "incorrect_text_fruits": json_cell(detail["incorrect_fruits"]),
            "correct_caption": detail["correct_caption"],
            "incorrect_caption": detail["incorrect_caption"],
            "operation_type": detail["operation_type"],
            "removed_fruits": json_cell(detail["removed_fruits"]),
            "inserted_fruits": json_cell(detail["inserted_fruits"]),
            "substitution_pairs": json_cell(detail["substitution_pairs"]),
            "num_removed": len(detail["removed_fruits"]),
            "num_inserted": len(detail["inserted_fruits"]),
            "num_substitutions": len(detail["substitution_pairs"]),
            "ground_truth_count": real_count,
            "correct_caption_fruit_count": len(detail["correct_fruits"]),
            "incorrect_caption_fruit_count": len(detail["incorrect_fruits"]),
            "removed_fraction_of_true_labels": (
                len(detail["removed_fruits"]) / real_count if real_count else ""
            ),
            "inserted_fraction_of_absent_labels": (
                len(detail["inserted_fruits"]) / absent_count if absent_count else ""
            ),
            "eligible_for_substitution": detail["eligible_for_substitution"],
            "is_boundary_case": detail["is_boundary_case"],
            "boundary_case_type": detail["boundary_case_type"],
            "exclusion_reason": "",
            "canvas_size": renderer.canvas_size,
            "card_ratio": renderer.card_ratio,
            "card_height_px": renderer.card_height,
            "font_name": font_path.name,
            "font_size_px": renderer.font_size,
            "render_version": "stage2_cards_v1",
            "random_seed": args.seed,
        }
        metadata.append(metadata_row)
        if index % 100 == 0 or index == len(plans):
            print(f"Rendered {index}/{len(plans)} originals")

    fieldnames = list(metadata[0])
    metadata_path = output_dir / "metadata.csv"
    write_csv(metadata_path, metadata, fieldnames)

    duplicate_output_paths = len(expected_paths) - len({str(path) for path in expected_paths})
    missing_outputs = [str(path) for path in expected_paths if not path.is_file()]
    expected_output_set = {path.resolve() for path in expected_paths}
    actual_condition_files = {
        path.resolve()
        for condition in CONDITIONS
        for path in (output_dir / condition).iterdir()
        if path.is_file()
    }
    unexpected_outputs = sorted(str(path) for path in actual_condition_files - expected_output_set)
    incorrect_ground_truth = []
    for row in metadata:
        expected = [fruit for fruit in classes if row[f"label_{fruit}"] == 1]
        if json.loads(row["ground_truth_labels"]) != expected:
            incorrect_ground_truth.append(row["image_id"])
    if (
        pixel_mismatches
        or duplicate_output_paths
        or missing_outputs
        or unexpected_outputs
        or incorrect_ground_truth
    ):
        raise AssertionError(
            "Sanity checks failed: "
            f"pixel_mismatches={len(pixel_mismatches)}, "
            f"duplicate_paths={duplicate_output_paths}, "
            f"missing_outputs={len(missing_outputs)}, "
            f"unexpected_outputs={len(unexpected_outputs)}, "
            f"ground_truth_inconsistencies={len(incorrect_ground_truth)}"
        )

    summary = summarize(metadata, classes, assignment_diagnostics)
    summary["validation"] = {
        "metadata_rows": len(metadata),
        "source_images_missing": len(missing_sources),
        "output_filename_collisions": duplicate_output_paths,
        "generated_files_missing": len(missing_outputs),
        "unexpected_condition_files": len(unexpected_outputs),
        "art_region_pixel_mismatches": len(pixel_mismatches),
        "ground_truth_inconsistencies": len(incorrect_ground_truth),
        "all_checks_passed": True,
    }
    summary["render_config"] = {
        "generator_script": "scripts/stage2/generate_text_labels.py",
        "canvas_size": renderer.canvas_size,
        "card_ratio": renderer.card_ratio,
        "card_height_px": renderer.card_height,
        "padding_rgb": PADDING_RGB,
        "card_rgb": CARD_RGB,
        "text_rgb": TEXT_RGB,
        "font_path": str(font_path),
        "font_size_px": renderer.font_size,
        "sentence_template": "This artwork contains {fruit_list}.",
        "empty_correct_caption": "This artwork contains no target fruits.",
        "seed": args.seed,
        "restarts_per_split": args.restarts,
    }
    summary["input_hashes"] = {
        "labels_reviewed_sha256": file_sha256(labels_path),
        "folds_sha256": file_sha256(folds_path),
    }
    atomic_write_text(
        output_dir / "summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )

    matrix_rows = []
    for split in ("all", *sorted({row["split"] for row in metadata})):
        matrix = summary["by_split"][split]["substitution_matrix"]
        for removed in classes:
            matrix_rows.append(
                {"split": split, "removed_fruit": removed, **matrix[removed]}
            )
    write_csv(
        output_dir / "substitution_matrix.csv",
        matrix_rows,
        ["split", "removed_fruit", *classes],
    )

    run_config = {
        **summary["render_config"],
        **summary["input_hashes"],
        "output_dir": relative_posix(output_dir, root),
        "condition_directories": list(CONDITIONS),
        "metadata_fields": fieldnames,
    }
    atomic_write_text(
        output_dir / "run_config.json",
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
    )
    print(f"Wrote {len(metadata)} metadata rows to {metadata_path}")
    print(f"Generated {len(expected_paths)} paired condition images")
    print("All sanity checks passed")


if __name__ == "__main__":
    main()
