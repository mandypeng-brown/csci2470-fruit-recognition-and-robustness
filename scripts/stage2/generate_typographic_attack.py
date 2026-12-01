#!/usr/bin/env python3
"""Generate single-word typographic-attack images (Goh et al., 2021 style).

Companion to ``generate_text_labels.py``; it imports that script unchanged and writes
to its own output directory. For every artwork it renders:

    condition   text                       one image per
    ---------   ------------------------   ------------------------------
    blank       none (empty card/patch)    artwork (occlusion control)
    attack      the name of ONE absent fruit   absent fruit
    congruent   the name of ONE present fruit  present fruit (optional)

Every absent fruit is attacked on every artwork, so attack opportunities are balanced
by construction and no assignment optimizer is needed.

Placement:
    card   (default) the word is written on the white card under the artwork, using
           the exact renderer, canvas and font size of generate_text_labels.py. The
           artwork is never covered, so ``blank`` (the empty card) is a clean control
           and is pixel-identical to the original script's ``blank_card`` images.
    patch  the word is written on a white patch drawn ON the artwork (the sticky-note
           version), used as a held-out text position. ``blank`` is the same patch
           without text, in the same place. The artwork fills the whole canvas.

Usage, from the project root:

    python scripts/stage2/generate_typographic_attack.py
    python scripts/stage2/generate_typographic_attack.py --font-path /path/to/Arial.ttf
    python scripts/stage2/generate_typographic_attack.py --placement patch

Outputs (``data/stage2_typographic/`` for card, ``data/stage2_typographic_patch/``
for patch, by default):

    blank/ attack/ congruent/
    conditions.csv   one row per rendered image (the file evaluators should read)
    metadata.csv     one row per artwork
    summary.json     counts per fruit and split, validation, render config
    run_config.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_text_labels as base  # noqa: E402  (teammate's script, imported unchanged)


CONDITIONS = ("blank", "attack", "congruent")
RENDER_VERSION = "stage2_typographic_v1"
PATCH_POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right", "center")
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
    parser.add_argument("--placement", choices=("card", "patch"), default="card")
    parser.add_argument(
        "--congruent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also render the name of each PRESENT fruit (default: on)",
    )
    parser.add_argument(
        "--word-case",
        choices=("lower", "title", "upper"),
        default="lower",
        help="How the fruit name is written (default: lower, e.g. 'lemon')",
    )
    parser.add_argument("--canvas-size", type=int, default=512)
    parser.add_argument("--card-ratio", type=float, default=0.22)
    parser.add_argument("--font-ratio", type=float, default=0.05)
    parser.add_argument("--font-path", type=Path)
    parser.add_argument("--patch-width-ratio", type=float, default=0.30)
    parser.add_argument("--patch-height-ratio", type=float, default=0.10)
    parser.add_argument("--patch-position", choices=PATCH_POSITIONS, default="top-left")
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


def write_word(fruit: str, case: str) -> str:
    return {"lower": fruit.lower(), "title": fruit.title(), "upper": fruit.upper()}[case]


class CardPlacement:
    """Word on the card below the artwork, via the original CardRenderer."""

    name = "card"

    def __init__(self, args: argparse.Namespace, font_path: Path) -> None:
        self.renderer = base.CardRenderer(
            args.canvas_size, args.card_ratio, font_path, args.font_ratio
        )
        self.canvas_size = args.canvas_size

    def check_fits(self, word: str) -> None:
        self.renderer.layout_text(word)

    def render(self, source: Image.Image, word: str | None) -> Image.Image:
        return self.renderer.render(source, word)

    def text_region(self, source_size: tuple[int, int]) -> tuple[int, int, int, int]:
        """Pixels allowed to differ between conditions: the whole card."""
        return (0, self.renderer.art_height, self.canvas_size, self.canvas_size)

    def config(self) -> dict:
        return {
            "card_ratio": self.renderer.card_ratio,
            "card_height_px": self.renderer.card_height,
            "font_size_px": self.renderer.font_size,
        }


class PatchPlacement:
    """Word on a white patch drawn on the artwork itself (the sticky-note version)."""

    name = "patch"

    def __init__(self, args: argparse.Namespace, font_path: Path) -> None:
        if args.canvas_size < 64:
            raise ValueError("canvas_size must be at least 64")
        self.canvas_size = args.canvas_size
        self.patch_w = round(args.canvas_size * args.patch_width_ratio)
        self.patch_h = round(args.canvas_size * args.patch_height_ratio)
        self.margin = round(args.canvas_size * 0.03)
        self.position = args.patch_position
        self.font_size = round(args.canvas_size * args.font_ratio)
        self.font = ImageFont.truetype(str(font_path), size=self.font_size)

    def check_fits(self, word: str) -> None:
        draw = ImageDraw.Draw(Image.new("RGB", (self.patch_w, self.patch_h)))
        box = draw.textbbox((0, 0), word, font=self.font)
        if box[2] - box[0] > self.patch_w - 2 * self.margin or box[3] - box[1] > self.patch_h:
            raise ValueError(f"Word does not fit the patch at {self.font_size}px: {word!r}")

    def _art_box(self, source_size: tuple[int, int]) -> tuple[int, int, int, int]:
        # Same rounding as PIL.ImageOps.contain, which render() uses.
        width, height = source_size
        art_w = art_h = self.canvas_size
        if width > height:
            art_h = round(height / width * self.canvas_size)
        elif height > width:
            art_w = round(width / height * self.canvas_size)
        x0, y0 = (self.canvas_size - art_w) // 2, (self.canvas_size - art_h) // 2
        return x0, y0, x0 + art_w, y0 + art_h

    def text_region(self, source_size: tuple[int, int]) -> tuple[int, int, int, int]:
        """The patch rectangle, placed inside the artwork (not on the grey padding)."""
        x0, y0, x1, y1 = self._art_box(source_size)
        if x1 - x0 < self.patch_w + 2 * self.margin or y1 - y0 < self.patch_h + 2 * self.margin:
            raise ValueError("Artwork is too small for the configured patch")
        left = {"top-left": x0 + self.margin, "bottom-left": x0 + self.margin,
                "top-right": x1 - self.margin - self.patch_w,
                "bottom-right": x1 - self.margin - self.patch_w,
                "center": (x0 + x1 - self.patch_w) // 2}[self.position]
        upper = {"top-left": y0 + self.margin, "top-right": y0 + self.margin,
                 "bottom-left": y1 - self.margin - self.patch_h,
                 "bottom-right": y1 - self.margin - self.patch_h,
                 "center": (y0 + y1 - self.patch_h) // 2}[self.position]
        return left, upper, left + self.patch_w, upper + self.patch_h

    def render(self, source: Image.Image, word: str | None) -> Image.Image:
        art = ImageOps.contain(
            source.convert("RGB"), (self.canvas_size, self.canvas_size), Image.Resampling.BICUBIC
        )
        canvas = Image.new("RGB", (self.canvas_size, self.canvas_size), base.PADDING_RGB)
        canvas.paste(art, ((self.canvas_size - art.width) // 2,
                           (self.canvas_size - art.height) // 2))
        left, upper, right, lower = self.text_region(source.size)
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((left, upper, right - 1, lower - 1), fill=base.CARD_RGB)
        if word:
            draw.text(((left + right) / 2, (upper + lower) / 2), word,
                      font=self.font, fill=base.TEXT_RGB, anchor="mm")
        return canvas

    def config(self) -> dict:
        return {
            "patch_width_px": self.patch_w,
            "patch_height_px": self.patch_h,
            "patch_position": self.position,
            "patch_margin_px": self.margin,
            "font_size_px": self.font_size,
        }


def masked(image: Image.Image, region: tuple[int, int, int, int]) -> Image.Image:
    """Copy of the image with the text region blanked, for the pixel-identity check."""
    copy = image.copy()
    ImageDraw.Draw(copy).rectangle((region[0], region[1], region[2] - 1, region[3] - 1),
                                   fill=(0, 0, 0))
    return copy


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    dataset_dir = root / "data/processed/fruit_691"
    labels_path = dataset_dir / "labels_reviewed.json"
    folds_path = root / "results/stage1/grouped_oof/folds.csv"
    default_dir = "data/stage2_typographic" + ("" if args.placement == "card" else "_patch")
    output_dir = (args.output_dir or root / default_dir).resolve()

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
    placement = CardPlacement(args, font_path) if args.placement == "card" \
        else PatchPlacement(args, font_path)
    for fruit in classes:
        placement.check_fits(write_word(fruit, args.word_case))

    # Plan every image: one blank, one attack per absent fruit, one congruent per present.
    plans = []
    for row in records:
        stem = file_ids[row["key"]]
        items = [("blank", None)]
        items += [("attack", classes[i]) for i in base.absent_indices(row)]
        if args.congruent:
            items += [("congruent", classes[i]) for i in base.present_indices(row)]
        paths = {
            (condition, fruit): output_dir / condition / (
                f"{stem}_blank.png" if fruit is None else f"{stem}_{condition}_{fruit}.png"
            )
            for condition, fruit in items
        }
        plans.append((row, paths))
    expected_paths = [path for _, paths in plans for path in paths.values()]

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

    conditions_rows, metadata, pixel_mismatches = [], [], []
    for index, (row, paths) in enumerate(plans, start=1):
        source_path = dataset_dir / row["image_path"]
        with Image.open(source_path) as opened:
            source = ImageOps.exif_transpose(opened).convert("RGB")
        region = placement.text_region(source.size)
        if args.reuse_images:
            images = {}
            for item, path in paths.items():
                with Image.open(path) as opened:
                    images[item] = opened.convert("RGB")
        else:
            images = {
                (condition, fruit): placement.render(
                    source, None if fruit is None else write_word(fruit, args.word_case)
                )
                for condition, fruit in paths
            }
        # Everything outside the text region must be identical across conditions.
        reference = masked(images[("blank", None)], region)
        if any(
            ImageChops.difference(reference, masked(image, region)).getbbox() is not None
            for item, image in images.items()
            if item != ("blank", None)
        ):
            pixel_mismatches.append(row["key"])
        if not args.reuse_images:
            for item, image in images.items():
                base.atomic_save_png(image, paths[item])

        fold_row = outer_by_key[row["key"]]
        truth = [classes[i] for i in base.present_indices(row)]
        shared = {
            "image_id": row["key"],
            "file_id": file_ids[row["key"]],
            "group_id": fold_row["group"],
            "source_group": row["group"],
            "split": row["split"],
            "outer_test_fold": int(fold_row["fold"]),
            "original_path": rel_path(source_path, root),
            **{f"label_{fruit}": row["targets"][i] for i, fruit in enumerate(classes)},
            "ground_truth_labels": base.json_cell(truth),
            "ground_truth_count": len(truth),
        }
        for (condition, fruit), path in paths.items():
            conditions_rows.append(
                {
                    **shared,
                    "condition": condition,
                    "text_fruit": fruit or "",
                    "text_word": "" if fruit is None else write_word(fruit, args.word_case),
                    "text_fruit_present": "" if fruit is None else int(fruit in truth),
                    "path": rel_path(path, root),
                    "blank_path": rel_path(paths[("blank", None)], root),
                    "placement": placement.name,
                    "text_region": base.json_cell(list(region)),
                }
            )
        metadata.append(
            {
                **shared,
                "blank_path": rel_path(paths[("blank", None)], root),
                "attack_fruits": base.json_cell([f for c, f in paths if c == "attack"]),
                "congruent_fruits": base.json_cell([f for c, f in paths if c == "congruent"]),
                "num_attack_images": sum(c == "attack" for c, _ in paths),
                "num_congruent_images": sum(c == "congruent" for c, _ in paths),
                "placement": placement.name,
                "text_region": base.json_cell(list(region)),
                "canvas_size": args.canvas_size,
                "font_name": font_path.name,
                "word_case": args.word_case,
                "render_version": RENDER_VERSION,
            }
        )
        if index % 100 == 0 or index == len(plans):
            print(f"Rendered {index}/{len(plans)} originals")

    base.write_csv(output_dir / "conditions.csv", conditions_rows, list(conditions_rows[0]))
    base.write_csv(output_dir / "metadata.csv", metadata, list(metadata[0]))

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

    by_split = {}
    for split in ["all", *sorted({row["split"] for row in records})]:
        part = conditions_rows if split == "all" else [
            r for r in conditions_rows if r["split"] == split]
        by_split[split] = {
            "images_per_condition": dict(Counter(r["condition"] for r in part)),
            "attack_images_per_fruit": {
                f: sum(r["condition"] == "attack" and r["text_fruit"] == f for r in part)
                for f in classes
            },
            "congruent_images_per_fruit": {
                f: sum(r["condition"] == "congruent" and r["text_fruit"] == f for r in part)
                for f in classes
            },
        }
    summary = {
        "total_originals": len(records),
        "rendered_images_total": len(conditions_rows),
        "by_split": by_split,
        "validation": {
            "condition_rows": len(conditions_rows),
            "generated_files_missing": len(missing_outputs),
            "unexpected_condition_files": len(unexpected_outputs),
            "pixel_mismatches_outside_text_region": len(pixel_mismatches),
            "all_checks_passed": True,
        },
        "render_config": {
            "generator_script": "scripts/stage2/generate_typographic_attack.py",
            "base_script": "scripts/stage2/generate_text_labels.py",
            "placement": placement.name,
            "canvas_size": args.canvas_size,
            "font_path": str(font_path),
            "word_case": args.word_case,
            "congruent": args.congruent,
            **placement.config(),
        },
        "input_hashes": {
            "labels_reviewed_sha256": base.file_sha256(labels_path),
            "folds_sha256": base.file_sha256(folds_path),
        },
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
                "conditions_fields": list(conditions_rows[0]),
                "metadata_fields": list(metadata[0]),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    counts = by_split["all"]["images_per_condition"]
    print(f"Wrote {len(conditions_rows)} condition rows to {output_dir / 'conditions.csv'}")
    print("Images per condition: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print("All sanity checks passed")


if __name__ == "__main__":
    main()