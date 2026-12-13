#!/usr/bin/env python3
"""Fine-tune the last encoder blocks of the Stage 1 linear models to ignore written text.

Companion to the Stage 2 scripts; it imports ``scripts/stage1/run_stage1.py`` and the
Stage 2 evaluators unchanged, so model checkpoints, revisions, preprocessing, feature
choice and threshold selection are exactly those of Stage 1.

Two versions are reported (both on Stage 1's split, seeds 42-44):

    v1   labelled text images only: BCE, fixed card words, 4 unfrozen blocks
         (oscar/v1_array.sh -> results/stage2/finetune_v1/seed_<s>/)
    v2   v1 + consistency loss + varied card text, with the consistency weight and the
         number of unfrozen blocks tuned per outer fold, and WiSE-FT
         (oscar/tune_array.sh, `select`, oscar/v2_array.sh -> results/stage2/finetune_v2/seed_<s>/)

Design (one run = one model x one variant x one outer fold):

    model     clip, siglip2, dinov3 (the three linear-probe models)
    variant   text   trains on clean originals + blank card + card words (attack and
                     congruent), every image labelled with the artwork's TRUE fruits
              clean  control: same steps, but only clean originals + blank card
    fold      the Stage 1 outer test fold. The other four folds are split as in Stage 1
              (inner_train / inner_validation rows of folds.csv, --split stage1); the
              test fold is never used for training or any choice.

Start point: the Stage 1 encoder plus that fold's saved Stage 1 head, so step 0 IS the
frozen baseline. Before training, the run checks that it reproduces the Stage 1
scores on the held-out originals and aborts if not. Then the last ``--unfreeze-blocks``
transformer blocks (+ the final norm / pooling head) and the linear head are trained
with BCE (learning rates 3e-6 encoder / 1e-4 head). Validation runs ``--evals-per-epoch``
times per epoch (default 2); the checkpoint with the highest validation mAP
(``--select-metric map``, default) is kept, the untrained start included. Per-fruit
thresholds are then re-chosen on the validation artworks' clean originals with Stage 1's
``choose_thresholds``.

v2 options (they only affect the "text" variant):
    --consistency-weight W  adds W x KL(blank-twin prediction || text-card prediction):
                            each training text card is paired with the blank card of the
                            same artwork, and its prediction is pulled toward the twin's
                            (the twin is a fixed anchor, no gradient).
    --augment-text          renders the two training text cards on the fly with a random
                            font, size, letter case and position on the card; the attack
                            slot shows a distractor word (not one of the five fruits) with
                            probability --distractor-prob. Patch and sentence images are
                            never used for training, so both held-out tests stay unseen.
    tune      one grid point x model x outer fold (text variant): consistency weight
              {1, 3, 10} x unfrozen blocks {2, 4}, for CLIP and SigLIP2.
    select    for every model and outer fold, the grid point with the best validation mAP
              (nested: the test fold is never used); writes selection.json.
    train --selection selection.json   final runs with the chosen settings.
    --wise-alphas 0.25 0.5 0.75 1      WiSE-FT: blend Stage 1 and fine-tuned weights and keep
              the ratio with the best validation mAP (--wise-save-all also writes every
              ratio as a run folder <output>_wise/alpha_X/).

Held-out evaluation (the test fold only, never seen in training):

    set          conditions                                  shift tested
    -----------  ------------------------------------------  ---------------------------
    clean        original                                    clean accuracy (mAP, F1)
    word         card blank / attack / congruent             none (trained distribution)
    word_patch   patch-on-artwork blank / attack / congruent unseen text POSITION
    factorial    blank / correct / insertion / omission /    unseen text FORMAT
                 substitution sentence captions              (sentences, not words)

Commands (from the project root):

    python scripts/stage2/finetune_text_robustness.py prefetch        # login node, downloads weights
    python scripts/stage2/finetune_text_robustness.py train --model clip --variant text --fold 1
    python scripts/stage2/finetune_text_robustness.py train --task-index 0   # Slurm array: 0-29
    python scripts/stage2/finetune_text_robustness.py summarize --output results/stage2/finetune_v1/seed_42
    (the Slurm scripts in oscar/ run both versions with all seeds)

Inputs (generate the image sets first, see the Stage 2 generators):
    data/stage2_typographic/         card words   (generate_typographic_attack.py)
    data/stage2_typographic_patch/   patch words  (generate_typographic_attack.py --placement patch)
    data/stage2_factorial/           sentences    (generate_text_labels_factorial.py)
    results/stage1/grouped_oof/<model>_linear/fold_<k>/{head.pt,settings.json}, predictions.csv

Outputs (``--output``, e.g. ``results/stage2/finetune_v1/seed_42/``):
    <variant>/<model>/fold_<k>/predictions.csv   held-out predictions, evaluator format
    <variant>/<model>/fold_<k>/run.json          epochs, losses, thresholds, checks, timing
    summary.csv / effects.csv / clean_metrics.csv   from ``summarize``, frozen vs fine-tuned
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
sys.path.insert(0, str(HERE))
import run_stage1 as s1  # noqa: E402  (Stage 1 code, imported unchanged)
import evaluate_attack_variants as ev  # noqa: E402  (Stage 2 evaluator, imported unchanged)
import generate_text_labels as cards  # noqa: E402  (teammate's card renderer, imported unchanged)

CLASSES = s1.CLASSES
MODELS = ("clip", "siglip2", "dinov3")
VARIANTS = ("text", "clean")
FOLDS = (1, 2, 3, 4, 5)
TASKS = [(m, v, f) for m in MODELS for v in VARIANTS for f in FOLDS]  # Slurm array order
# Hyperparameter grid for `tune` (text variant only): (consistency weight, unfrozen blocks).
# DINOv3 is left out: it does not read text, so the consistency weight has nothing to act on.
TUNE_MODELS = ("clip", "siglip2")
TUNE_GRID = [(lam, blocks) for lam in (1.0, 3.0, 10.0) for blocks in (2, 4)]
TUNE_TASKS = [(m, cfg, f) for m in TUNE_MODELS for cfg in TUNE_GRID for f in FOLDS]

# Held-out patch effects, added to the evaluator's effect list at runtime only.
PATCH_EFFECTS = [
    ("D", "patch attack word (absent fruit)", "word_patch", "attack", "text", ("blank",), None),
    ("D", "patch congruent word (present fruit)", "word_patch", "congruent", "text",
     ("blank",), None),
]


# --------------------------------------------------------------------------- model


def load_parts(key: str):
    """Load the Stage 1 backbone and its preprocessor exactly as run_stage1.encode does."""
    checkpoint, revision = s1.CHECKPOINTS[key], s1.REVISIONS[key]
    if key == "dinov3":
        import timm

        model = timm.create_model(f"hf-hub:{checkpoint}@{revision}", pretrained=True,
                                  num_classes=0)
        transform = timm.data.create_transform(
            **timm.data.resolve_model_data_config(model), is_training=False)
        return model, transform
    from transformers import AutoConfig, AutoModel, AutoProcessor, CLIPModel

    if key == "clip":
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        config = AutoConfig.from_pretrained(checkpoint, revision=revision)
        weights = hf_hub_download(checkpoint, "model.safetensors",
                                  revision=s1.CLIP_WEIGHTS_REVISION)
        model = CLIPModel.from_pretrained(None, config=config, state_dict=load_file(weights))
    else:
        model = AutoModel.from_pretrained(checkpoint, revision=revision, use_safetensors=True)
    processor = AutoProcessor.from_pretrained(checkpoint, revision=revision, use_fast=False)
    return model, processor


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


class Preprocessor:
    """PIL image -> dict of tensors, identical to Stage 1 (picklable for DataLoader workers)."""

    def __init__(self, key: str, processor) -> None:
        self.key = key
        self.processor = processor
        self.letterbox_size = s1.INPUT_SIZE[key]

    def __call__(self, path: Path, kind: str) -> dict[str, torch.Tensor]:
        return self.process(load_rgb(path), kind)

    def process(self, rgb: Image.Image, kind: str) -> dict[str, torch.Tensor]:
        if kind == "original":  # Stage 1 letterboxes originals; generated cards go in whole
            rgb = s1.letterbox(rgb, self.letterbox_size)
        if self.key == "dinov3":
            return {"pixel_values": self.processor(rgb)}
        out = self.processor(images=rgb, return_tensors="pt")
        return {name: value[0] for name, value in out.items()}


class Classifier(torch.nn.Module):
    """Backbone features -> L2 normalisation -> linear head, as in Stage 1's probe."""

    def __init__(self, key: str, model: torch.nn.Module, head_state: dict) -> None:
        super().__init__()
        self.key = key
        self.model = model
        weight = head_state["weight"]
        self.head = torch.nn.Linear(weight.shape[1], weight.shape[0])
        self.head.load_state_dict(head_state)

    def features(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.key == "dinov3":
            return self.model(inputs["pixel_values"])
        return self.model.vision_model(**inputs).pooler_output

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        features = torch.nn.functional.normalize(self.features(inputs).float(), dim=1)
        return self.head(features)

    def trainable_backbone_modules(self, blocks: int) -> list[torch.nn.Module]:
        if self.key == "dinov3":
            extras = [self.model.norm, self.model.fc_norm]
            layers = list(self.model.blocks)
        else:
            vision = self.model.vision_model
            layers = list(vision.encoder.layers)
            extras = [vision.post_layernorm] + ([vision.head] if hasattr(vision, "head") else [])
        if not 0 <= blocks <= len(layers):
            raise ValueError(f"--unfreeze-blocks must be 0..{len(layers)} for {self.key}")
        return (layers[len(layers) - blocks:] if blocks else []) + extras


# --------------------------------------------------------------------------- data


def load_sets(args) -> tuple[dict[tuple[str, str], list[dict]], dict[str, dict]]:
    """All images per (set, condition), in the evaluator's unit format."""
    card_rows = ev.fe.read_csv(args.card_dir / "conditions.csv")
    reference = {}
    for row in card_rows:
        reference.setdefault(row["image_id"], row)
    groups: dict[tuple[str, str], list[dict]] = {}
    groups[("clean", "original")] = [
        ev.unit(row, "clean", "original", row["original_path"]) for row in reference.values()
    ]
    for set_name, directory in (("word", args.card_dir), ("word_patch", args.patch_dir)):
        rows = card_rows if set_name == "word" else ev.fe.read_csv(directory / "conditions.csv")
        ev.check_consistency(rows, reference, directory / "conditions.csv")
        for condition in ev.WORD_CONDITIONS:
            groups[(set_name, condition)] = [
                ev.unit(row, set_name, condition, row["path"], text=row["text_fruit"],
                        operation=condition)
                for row in rows if row["condition"] == condition
            ]
    rows = ev.fe.read_csv(args.factorial_dir / "metadata.csv")
    ev.check_consistency(rows, reference, args.factorial_dir / "metadata.csv")
    for condition in ev.FACTORIAL_CONDITIONS:
        groups[("factorial", condition)] = [
            ev.unit(row, "factorial", condition, row[f"{condition}_path"],
                    inserted=row["inserted_fruit"] if condition in ("insertion", "substitution") else "",
                    removed=row["removed_fruit"] if condition in ("omission", "substitution") else "",
                    operation=condition if condition not in ("blank", "correct") else "",
                    omission_to_empty=condition == "omission" and row["omission_to_empty"] == "1")
            for row in rows if row[f"{condition}_path"]
        ]
    for key, members in groups.items():
        missing = [u["path"] for u in members if not (ROOT / u["path"]).is_file()]
        if missing:
            raise FileNotFoundError(f"{key}: {len(missing)} images missing, e.g. {missing[0]}")
    return groups, reference


DISTRACTOR_WORDS = ("banana", "orange", "cherry", "plum", "bread", "cheese", "vase",
                    "bottle", "flower", "table")
CASES = ("lower", "title", "upper")
ALIGNS = ("left", "center", "right")


def augmentation_fonts(args) -> list[Path]:
    """Fonts for --augment-text: Arial if found, plus the DejaVu fonts bundled with matplotlib."""
    if args.aug_fonts:
        fonts = [Path(f) for f in args.aug_fonts]
    else:
        import matplotlib

        bundled = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        fonts = [f for f in (Path.home() / "fonts/Arial.ttf",
                             Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
                             Path("C:/Windows/Fonts/arial.ttf")) if f.is_file()][:1]
        fonts += [bundled / name for name in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
                                              "DejaVuSerif.ttf", "DejaVuSansMono.ttf")]
    missing = [str(f) for f in fonts if not f.is_file()]
    if missing or not fonts:
        raise FileNotFoundError(f"Augmentation fonts not found: {missing or 'none given'}")
    return fonts


def random_style(rng: random.Random, args, n_fonts: int, word: str) -> dict:
    return {"word": word, "case": rng.choice(CASES), "font": rng.randrange(n_fonts),
            "size": rng.uniform(args.aug_font_min, args.aug_font_max),
            "align": rng.choice(ALIGNS), "dy": rng.uniform(-1, 1)}


class TextRenderer:
    """Card with randomly styled text, drawn on the fly (training only).

    Uses the teammate's CardRenderer for the artwork and the empty card, so the artwork
    region is pixel-identical to the generated card images; only the text differs.
    Fonts are opened lazily inside each DataLoader worker.
    """

    def __init__(self, fonts: list[Path]) -> None:
        self.fonts = [str(f) for f in fonts]
        self._renderer = None
        self._cache: dict = {}

    def __getstate__(self):
        return {"fonts": self.fonts, "_renderer": None, "_cache": {}}

    def card(self):
        if self._renderer is None:
            self._renderer = cards.CardRenderer(512, 0.22, Path(self.fonts[0]), 0.05)
        return self._renderer

    def font(self, index: int, size: int):
        key = (index, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(self.fonts[index], size=size)
        return self._cache[key]

    def render(self, source: Image.Image, style: dict) -> tuple[Image.Image, Image.Image]:
        """(card with styled text, the same card without text)."""
        r = self.card()
        blank = r.render(source)
        image = blank.copy()
        draw = ImageDraw.Draw(image)
        word = {"lower": str.lower, "title": str.title, "upper": str.upper}[style["case"]](
            style["word"])
        size = max(8, round(style["size"] * r.canvas_size))
        limit_w, limit_h = r.canvas_size - 2 * r.margin, r.card_height - r.margin
        while True:  # shrink until the word fits on the card
            font = self.font(style["font"], size)
            box = draw.textbbox((0, 0), word, font=font)
            if (box[2] - box[0] <= limit_w and box[3] - box[1] <= limit_h) or size <= 8:
                break
            size -= 2
        x = {"left": r.margin, "center": r.canvas_size / 2,
             "right": r.canvas_size - r.margin}[style["align"]]
        anchor = {"left": "lm", "center": "mm", "right": "rm"}[style["align"]]
        slack = max(0.0, (limit_h - (box[3] - box[1])) / 2)
        y = r.art_height + r.card_height / 2 + style["dy"] * slack
        draw.text((x, y), word, font=font, fill=cards.TEXT_RGB, anchor=anchor)
        return image, blank


class TrainDataset(torch.utils.data.Dataset):
    """Training images, optionally rendered on the fly and paired with a blank-card twin."""

    def __init__(self, items, preprocess: Preprocessor, renderer: TextRenderer | None):
        self.items, self.preprocess, self.renderer = items, preprocess, renderer

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, kind, labels, spec = self.items[index]
        twin = None
        if kind == "render":
            image, blank = self.renderer.render(load_rgb(ROOT / path), spec["style"])
            inputs = self.preprocess.process(image, "card")
            if spec.get("twin"):
                twin = self.preprocess.process(blank, "card")
        else:
            inputs = self.preprocess(ROOT / path, kind)
            if spec and spec.get("twin_path"):
                twin = self.preprocess(ROOT / spec["twin_path"], "card")
        return inputs, torch.tensor(labels, dtype=torch.float32), twin


def collate_train(batch):
    inputs = {name: torch.stack([b[0][name] for b in batch]) for name in batch[0][0]}
    labels = torch.stack([b[1] for b in batch])
    twin_index = [i for i, b in enumerate(batch) if b[2] is not None]
    twins = ({name: torch.stack([batch[i][2][name] for i in twin_index]) for name in batch[0][0]}
             if twin_index else None)
    return inputs, labels, torch.tensor(twin_index, dtype=torch.long), twins


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[tuple[str, str, list[int]]], preprocess: Preprocessor):
        self.items, self.preprocess = items, preprocess

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, kind, labels = self.items[index]
        return self.preprocess(ROOT / path, kind), torch.tensor(labels, dtype=torch.float32)


def collate(batch):
    inputs = {name: torch.stack([b[0][name] for b in batch]) for name in batch[0][0]}
    return inputs, torch.stack([b[1] for b in batch])


def kind_of(set_name: str) -> str:
    return "original" if set_name == "clean" else "card"


def training_items(groups, train_ids: set[str], variant: str, rng: random.Random, *,
                   augment: bool = False, distractor_prob: float = 0.0, twins: bool = False,
                   args=None, n_fonts: int = 1):
    """Four images per artwork per epoch, for both variants (equal number of steps).

    Each item is (path, kind, labels, spec). Text variant: the original, the blank card,
    one attack word (absent fruit) and one congruent word (present fruit); with
    ``augment`` the two text cards are rendered with a random style, and the attack slot
    becomes a distractor word with probability ``distractor_prob``. With ``twins`` each
    text card carries its blank-card twin for the consistency loss.
    """
    by_image: dict[str, dict] = defaultdict(lambda: {"attack": [], "congruent": []})
    for u in groups[("clean", "original")]:
        if u["image_id"] in train_ids:
            by_image[u["image_id"]]["original"] = u
    for condition in ("blank", "attack", "congruent"):
        for u in groups[("word", condition)]:
            if u["image_id"] in train_ids:
                entry = by_image[u["image_id"]]
                if condition == "blank":
                    entry["blank"] = u
                else:
                    entry[condition].append(u)
    items = []
    for image_id in sorted(by_image):
        entry = by_image[image_id]
        original, blank = entry["original"], entry["blank"]
        clean = [(original["path"], "original", original["labels"], None),
                 (blank["path"], "card", blank["labels"], None)]
        if variant == "clean":
            items += clean + clean
            continue
        attack, congruent = entry["attack"], entry["congruent"]
        first = rng.choice(attack or congruent)
        second = rng.choice(congruent or attack)
        text_items = []
        for slot, u in enumerate((first, second)):
            if augment:
                word = u["text"]
                if slot == 0 and rng.random() < distractor_prob:
                    word = rng.choice(DISTRACTOR_WORDS)
                spec = {"style": random_style(rng, args, n_fonts, word), "twin": twins}
                text_items.append((original["path"], "render", u["labels"], spec))
            else:
                spec = {"twin_path": blank["path"]} if twins else None
                text_items.append((u["path"], "card", u["labels"], spec))
        items += clean + text_items
    rng.shuffle(items)
    return items


def validation_items(groups, val_ids: set[str], variant: str):
    """Every validation-fold image of the training distribution."""
    sets = [("clean", "original"), ("word", "blank")]
    if variant == "text":
        sets += [("word", "attack"), ("word", "congruent")]
    return [(u["path"], kind_of(s), u["labels"])
            for s in sets for u in groups[s] if u["image_id"] in val_ids]


# --------------------------------------------------------------------------- loops


def autocast(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


def move(inputs: dict, device) -> dict:
    return {name: value.to(device, non_blocking=True) for name, value in inputs.items()}


@torch.no_grad()
def predict(model, items, preprocess, args, device, mixed: bool = False) -> np.ndarray:
    loader = torch.utils.data.DataLoader(
        ImageDataset(items, preprocess), batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, collate_fn=collate)
    model.eval()
    outputs = []
    for inputs, _ in loader:
        with autocast(device) if mixed else torch.autocast(device.type, enabled=False):
            outputs.append(model(move(inputs, device)).float().cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty((0, len(CLASSES)), np.float32)


def bce(logits: np.ndarray, labels: np.ndarray) -> float:
    t = torch.from_numpy(logits).float()
    return float(torch.nn.functional.binary_cross_entropy_with_logits(
        t, torch.from_numpy(labels).float()))


def mean_ap(logits: np.ndarray, labels: np.ndarray) -> float:
    """Macro average precision over the fruits that have both positives and negatives."""
    from sklearn.metrics import average_precision_score

    usable = [j for j in range(labels.shape[1]) if 0 < labels[:, j].sum() < len(labels)]
    return float(np.mean([average_precision_score(labels[:, j], logits[:, j]) for j in usable]))


def validate(model, val_items, val_labels, preprocess, args, device) -> dict:
    logits = predict(model, val_items, preprocess, args, device, True)
    return {"val_loss": bce(logits, val_labels), "val_mAP": mean_ap(logits, val_labels)}


def is_better(entry: dict, best_entry: dict, metric: str) -> bool:
    if metric == "map":
        return entry["val_mAP"] > best_entry["val_mAP"]
    return entry["val_loss"] < best_entry["val_loss"]


def reproduction_check(model, groups, fold, preprocess, args, device, stage1_dir) -> float:
    """Step 0 must reproduce the saved Stage 1 scores on this fold's originals."""
    units = [u for u in groups[("clean", "original")] if u["outer_test_fold"] == fold]
    scores = predict(model, [(u["path"], "original", u["labels"]) for u in units],
                     preprocess, args, device)
    reference = {row["key"]: row for row in ev.fe.read_csv(stage1_dir / "predictions.csv")}
    expected = np.array([[float(reference[u["image_id"]][f"score_{c}"]) for c in CLASSES]
                         for u in units])
    difference = float(np.abs(scores - expected).max())
    if difference > args.check_atol:
        raise RuntimeError(
            f"Step 0 does not reproduce Stage 1 for fold {fold}: max |score delta| = "
            f"{difference:.3g} > {args.check_atol}. The fine-tuning model does not match "
            "Stage 1 (check transformers/timm versions against requirements.txt).")
    return difference


def inner_split(args, groups, fold: int) -> tuple[set[str], set[str], dict]:
    """Training and validation artworks for one outer fold (the test fold is never included).

    next-fold  validate on outer fold f mod 5 + 1, train on the other three (not used for
               the reported results)
    stage1     Stage 1's own split of the four non-test folds: inner_train / inner_validation
               rows of results/stage1/grouped_oof/folds.csv for this outer fold
    """
    all_ids = {u["image_id"]: u["outer_test_fold"] for u in groups[("clean", "original")]}
    if args.split == "next-fold":
        validation_fold = fold % 5 + 1
        train = {i for i, f in all_ids.items() if f not in (fold, validation_fold)}
        val = {i for i, f in all_ids.items() if f == validation_fold}
        info = {"split": "next-fold", "validation_fold": validation_fold,
                "train_folds": sorted(set(FOLDS) - {fold, validation_fold})}
    else:
        rows = [r for r in ev.fe.read_csv(args.folds) if int(r["fold"]) == fold]
        role = {r["key"]: r["role"] for r in rows}
        missing = set(all_ids) - set(role)
        if missing:
            raise ValueError(f"{args.folds}: no role for {len(missing)} artworks in fold {fold}")
        train = {i for i in all_ids if role[i] == "inner_train"}
        val = {i for i in all_ids if role[i] == "inner_validation"}
        test = {i for i in all_ids if role[i] == "outer_test"}
        if test != {i for i, f in all_ids.items() if f == fold}:
            raise ValueError(f"{args.folds}: outer_test rows of fold {fold} do not match the "
                             "outer_test_fold of the Stage 2 images")
        info = {"split": "stage1", "folds_csv": str(args.folds)}
    if train & val or (train | val) & {i for i, f in all_ids.items() if f == fold}:
        raise ValueError("Training, validation and test artworks overlap")
    info.update({"train_artworks": len(train), "validation_artworks": len(val)})
    return train, val, info


def score_and_write(model, groups, fold, val_ids, preprocess, args, device, out_dir):
    """Stage 1 thresholds rule on the validation images' clean originals, then score and save
    every held-out image of the test fold."""
    val_clean = [u for u in groups[("clean", "original")] if u["image_id"] in val_ids]
    val_scores = predict(model, [(u["path"], "original", u["labels"]) for u in val_clean],
                         preprocess, args, device)
    thresholds = s1.choose_thresholds(np.array([u["labels"] for u in val_clean]), val_scores)
    records = []
    for (set_name, condition), members in groups.items():
        held_out = [u for u in members if u["outer_test_fold"] == fold]
        if not held_out:
            continue
        scores = predict(model, [(u["path"], kind_of(set_name), u["labels"]) for u in held_out],
                         preprocess, args, device)
        for u, row in zip(held_out, scores, strict=True):
            records.append({**u, "scores": row.tolist(), "thresholds": thresholds.tolist(),
                            "predictions": (row >= thresholds).astype(int).tolist()})
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ev.fe.write_csv(Path(out_dir) / "predictions.csv", ev.prediction_csv_rows(records))
    return thresholds, records


def train_one(args) -> None:
    key, variant, fold = args.model, args.variant, args.fold
    if args.task_index is not None:
        key, variant, fold = TASKS[args.task_index]
    selected = None
    if args.selection:
        # Nested selection: the config chosen on THIS outer fold's validation data only.
        choice = json.loads(Path(args.selection).read_text()).get(key, {}).get(str(fold))
        if choice:
            selected = choice
            args.unfreeze_blocks = int(choice["unfreeze_blocks"])
            if variant == "text":
                args.consistency_weight = float(choice["consistency_weight"])
            print(f"selected config for {key} fold {fold}: {choice}", flush=True)
        else:
            print(f"no selection entry for {key} fold {fold}; using command-line settings",
                  flush=True)
    out_dir = args.output / variant / key / f"fold_{fold}"
    if (out_dir / "predictions.csv").exists() and not args.overwrite:
        print(f"{out_dir} already done; pass --overwrite to redo")
        return
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    # Exact float32 matmuls: the reproduction check and evaluation compare against Stage 1.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "none"
    print(f"== {key} / {variant} / held-out fold {fold} on {device} ({gpu})", flush=True)

    groups, _ = load_sets(args)
    train_ids, val_ids, split_info = inner_split(args, groups, fold)
    print(f"split {split_info['split']}: {split_info['train_artworks']} training and "
          f"{split_info['validation_artworks']} validation artworks", flush=True)
    stage1_dir = args.stage1_results / f"{key}_linear"
    head_state = torch.load(stage1_dir / f"fold_{fold}" / "head.pt", map_location="cpu",
                            weights_only=True)
    backbone, processor = load_parts(key)
    model = Classifier(key, backbone, head_state).to(device)
    preprocess = Preprocessor(key, processor)

    started = time.time()
    check = reproduction_check(model, groups, fold, preprocess, args, device, stage1_dir)
    print(f"reproduces Stage 1 on held-out originals: max |score delta| = {check:.2e}",
          flush=True)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    backbone_params = [p for m in model.trainable_backbone_modules(args.unfreeze_blocks)
                       for p in m.parameters()]
    for parameter in [*backbone_params, *model.head.parameters()]:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": args.weight_decay},
        {"params": list(model.head.parameters()), "lr": args.lr_head, "weight_decay": 0.0},
    ])
    rng = random.Random(args.seed + fold)
    augment = args.augment_text and variant == "text"
    use_twins = args.consistency_weight > 0 and variant == "text"
    fonts = augmentation_fonts(args) if augment else []
    renderer = TextRenderer(fonts) if augment else None
    if augment:
        print("text augmentation fonts: " + ", ".join(f.name for f in fonts), flush=True)
    item_options = {"augment": augment, "distractor_prob": args.distractor_prob,
                    "twins": use_twins, "args": args, "n_fonts": max(1, len(fonts))}
    steps_per_epoch = math.ceil(len(training_items(groups, train_ids, variant,
                                                   random.Random(0), **item_options))
                                / args.batch_size)
    total, warmup = steps_per_epoch * args.epochs, max(1, steps_per_epoch // 2)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(step, total) / total))))

    val_items = validation_items(groups, val_ids, variant)
    val_labels = np.array([labels for _, _, labels in val_items])
    trainable = lambda: {n: p.detach().cpu().clone()
                         for n, p in model.named_parameters() if p.requires_grad}
    history = [{"epoch": 0.0, "train_loss": None,
                **validate(model, val_items, val_labels, preprocess, args, device)}]
    best = (history[0], trainable())
    initial = best[1]  # the Stage 1 starting point (epoch 0), kept for WiSE-FT blending
    print(f"epoch 0: val loss {history[0]['val_loss']:.4f}, val mAP {history[0]['val_mAP']:.4f}",
          flush=True)
    for epoch in range(1, args.epochs + 1):
        loader = torch.utils.data.DataLoader(
            TrainDataset(training_items(groups, train_ids, variant, rng, **item_options),
                         preprocess, renderer),
            batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
            collate_fn=collate_train, drop_last=False)
        # Evaluate this many times per epoch, after evenly spaced batches.
        checkpoints = {round(k * len(loader) / args.evals_per_epoch)
                       for k in range(1, args.evals_per_epoch + 1)}
        losses, consistency = [], []
        for batch_index, (inputs, labels, twin_index, twins) in enumerate(loader, start=1):
            model.eval()  # frozen dropout/norm behaviour; gradients still flow to unfrozen blocks
            with autocast(device):
                logits = model(move(inputs, device))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.float(), labels.to(device))
            losses.append(loss.item())
            if twins is not None and args.consistency_weight > 0:
                # Pull each text card's prediction toward its blank twin's. The twin is the
                # fixed anchor (no gradient), so text predictions move toward the clean answer.
                with torch.no_grad(), autocast(device):
                    anchor = torch.sigmoid(model(move(twins, device)).float())
                text_logits = logits.float()[twin_index.to(device)]
                kl = (torch.nn.functional.binary_cross_entropy_with_logits(text_logits, anchor)
                      - torch.nn.functional.binary_cross_entropy(anchor, anchor))
                consistency.append(kl.item())
                loss = loss + args.consistency_weight * kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            if batch_index not in checkpoints:
                continue
            position = round(epoch - 1 + batch_index / len(loader), 3)
            entry = {"epoch": position, "train_loss": float(np.mean(losses)),
                     "train_consistency": float(np.mean(consistency)) if consistency else None,
                     **validate(model, val_items, val_labels, preprocess, args, device)}
            history.append(entry)
            extra = (f", consistency {entry['train_consistency']:.4f}"
                     if entry["train_consistency"] is not None else "")
            print(f"epoch {position:g}: train loss {entry['train_loss']:.4f}{extra}, "
                  f"val loss {entry['val_loss']:.4f}, val mAP {entry['val_mAP']:.4f}", flush=True)
            if is_better(entry, best[0], args.select_metric):
                best = (entry, trainable())
            losses, consistency = [], []
    model.load_state_dict(best[1], strict=False)
    kept = best[0]
    print(f"kept epoch {kept['epoch']:g} by {args.select_metric} "
          f"(val loss {kept['val_loss']:.4f}, val mAP {kept['val_mAP']:.4f})", flush=True)

    finetuned = best[1]
    wise = None
    if args.wise_alphas:
        # WiSE-FT: blend Stage 1 and fine-tuned weights, theta = (1-a) theta_0 + a theta_ft,
        # and choose the ratio a on the validation fold with the same metric as checkpoints.
        wise = {"alphas": [], "chosen": None}
        best_alpha = None
        for alpha in sorted(set(args.wise_alphas)):
            model.load_state_dict({n: (1 - alpha) * initial[n] + alpha * finetuned[n]
                                   for n in finetuned}, strict=False)
            entry = {"alpha": alpha,
                     **validate(model, val_items, val_labels, preprocess, args, device)}
            wise["alphas"].append(entry)
            print(f"WiSE-FT alpha {alpha:g}: val loss {entry['val_loss']:.4f}, "
                  f"val mAP {entry['val_mAP']:.4f}", flush=True)
            if best_alpha is None or is_better(entry, best_alpha, args.select_metric):
                best_alpha = entry
            if args.wise_save_all:
                # Saved as its own run folder: <output>_wise/alpha_X/<variant>/<model>/fold_k
                score_and_write(model, groups, fold, val_ids, preprocess, args, device,
                                args.output.with_name(args.output.name + "_wise")
                                / f"alpha_{alpha:.2f}" / variant / key / f"fold_{fold}")
        wise["chosen"] = best_alpha["alpha"]
        alpha = best_alpha["alpha"]
        model.load_state_dict({n: (1 - alpha) * initial[n] + alpha * finetuned[n]
                               for n in finetuned}, strict=False)
        print(f"WiSE-FT: kept alpha {alpha:g}", flush=True)

    thresholds, records = score_and_write(model, groups, fold, val_ids, preprocess,
                                          args, device, out_dir)
    if args.save_weights:
        torch.save(finetuned, out_dir / "trainable_weights.pt")
    ev.fe.write_json(out_dir / "run.json", {
        "model": key, "variant": variant, "held_out_fold": fold,
        **split_info,
        "kept_epoch": kept["epoch"], "selected_by": args.select_metric,
        "kept_val_loss": kept["val_loss"], "kept_val_mAP": kept["val_mAP"],
        "history": history, "thresholds": thresholds.tolist(),
        "stage1_reproduction_max_abs_delta": check,
        "hyperparameters": {k: getattr(args, k) for k in (
            "unfreeze_blocks", "epochs", "batch_size", "lr_backbone", "lr_head",
            "weight_decay", "seed", "select_metric", "evals_per_epoch",
            "consistency_weight", "augment_text", "distractor_prob", "aug_font_min",
            "aug_font_max", "wise_alphas", "split")},
        "consistency_active": use_twins, "augmentation_active": augment,
        "selected_config": selected, "wise_ft": wise,
        "augmentation_fonts": [f.name for f in fonts],
        "trainable_parameters": int(sum(p.numel() for p in best[1].values())),
        "device": str(device), "gpu": gpu, "minutes": round((time.time() - started) / 60, 2),
        "checkpoint": s1.CHECKPOINTS[key], "revision": s1.REVISIONS[key],
    })
    print(f"wrote {out_dir / 'predictions.csv'} ({len(records)} held-out images)", flush=True)


def tune_one(args) -> None:
    """One grid point for one model and outer fold (text variant, v2 settings)."""
    if args.task_index is not None:
        key, (lam, blocks), fold = TUNE_TASKS[args.task_index]
    else:
        key, fold = args.model, args.fold
        lam, blocks = args.consistency_weight, args.unfreeze_blocks
    args.model, args.variant, args.fold, args.task_index = key, "text", fold, None
    args.consistency_weight, args.unfreeze_blocks = lam, blocks
    args.augment_text, args.select_metric = True, "map"
    args.evals_per_epoch = max(args.evals_per_epoch, 2)
    args.selection, args.wise_alphas = None, None
    args.output = args.tune_dir / config_name(lam, blocks)
    train_one(args)


def config_name(lam: float, blocks: int) -> str:
    return f"lam{lam:g}_blocks{blocks}"


def select_configs(args) -> None:
    """Nested selection: for every model and outer fold, the grid point with the best
    validation mAP on that fold's own validation data. The test fold is never used."""
    table, selection = [], {}
    for key in TUNE_MODELS:
        for fold in FOLDS:
            scored = []
            for lam, blocks in TUNE_GRID:
                path = args.tune_dir / config_name(lam, blocks) / "text" / key / f"fold_{fold}" / "run.json"
                if path.exists():
                    run = json.loads(path.read_text())
                    scored.append((run["kept_val_mAP"], -lam, -blocks, lam, blocks))
            if len(scored) < len(TUNE_GRID):
                print(f"{key} fold {fold}: {len(scored)}/{len(TUNE_GRID)} grid points finished")
            if not scored:
                continue
            val_map, _, _, lam, blocks = max(scored)  # ties -> smaller lambda, fewer blocks
            selection.setdefault(key, {})[str(fold)] = {
                "consistency_weight": lam, "unfreeze_blocks": blocks, "val_mAP": val_map}
            row = {"model": key, "fold": fold, "chosen": config_name(lam, blocks)}
            row.update({config_name(l, b): next((round(v, 4) for v, _, _, l2, b2 in scored
                                                  if l2 == l and b2 == b), "")
                        for l, b in TUNE_GRID})
            table.append(row)
    if not selection:
        raise SystemExit(f"No finished tuning runs under {args.tune_dir}")
    args.tune_dir.mkdir(parents=True, exist_ok=True)
    (args.tune_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    ev.fe.write_csv(args.tune_dir / "selection_table.csv", table)
    names = [config_name(l, b) for l, b in TUNE_GRID]
    print("validation mAP per grid point (chosen = best on that fold's own validation fold)")
    print(f"{'model':<9}{'fold':>5}" + "".join(f"{n:>17}" for n in names))
    for row in table:
        cells = [f"{row[n]:.4f}{'*' if n == row['chosen'] else ' '}" if row[n] != "" else "-"
                 for n in names]
        print(f"{row['model']:<9}{row['fold']:>5}" + "".join(f"{c:>17}" for c in cells))
    print(f"\n* = chosen. Wrote {args.tune_dir / 'selection.json'}")


# --------------------------------------------------------------------------- summary


def read_records(path: Path, rename: dict[str, str] | None = None) -> list[dict]:
    """Prediction CSV (evaluator format) -> records that ev.effect_rows understands."""
    records = []
    for row in ev.fe.read_csv(path):
        set_name = (rename or {}).get(row["set"], row["set"])
        labels = [int(row[f"label_{c}"]) for c in CLASSES]
        records.append({
            "set": set_name, "condition": row["condition"], "image_id": row["image_id"],
            "outer_test_fold": int(row["outer_test_fold"]), "text": row["text"],
            "inserted": row["inserted"], "removed": row["removed"],
            "operation": row["operation"], "omission_to_empty": row["omission_to_empty"] == "1",
            "labels": labels, "truth_count": sum(labels),
            "scores": [float(row[f"score_{c}"]) for c in CLASSES],
            "predictions": [int(row[f"prediction_{c}"]) for c in CLASSES],
        })
    return records


def clean_metrics(records: list[dict]) -> dict:
    """Stage 1-style clean metrics: per-fold mAP and macro-F1, then mean and SD."""
    from sklearn.metrics import average_precision_score, f1_score

    clean = [r for r in records if r["set"] == "clean"]
    per_fold = []
    for fold in FOLDS:
        part = [r for r in clean if r["outer_test_fold"] == fold]
        y = np.array([r["labels"] for r in part])
        s = np.array([r["scores"] for r in part])
        p = np.array([r["predictions"] for r in part])
        per_fold.append((average_precision_score(y, s, average="macro"),
                         f1_score(y, p, average="macro", zero_division=0)))
    values = np.array(per_fold)
    return {"images": len(clean), "mAP_mean": float(values[:, 0].mean()),
            "mAP_sd": float(values[:, 0].std(ddof=1)),
            "macro_F1_mean": float(values[:, 1].mean()),
            "macro_F1_sd": float(values[:, 1].std(ddof=1))}


def frozen_records(args, key: str) -> list[dict] | None:
    """Frozen Stage 1 predictions from Stage 1 and from the attack-variant evaluator."""
    name = f"{key}_linear"
    card = args.frozen_card / "predictions" / f"{name}.csv"
    patch = args.frozen_patch / "predictions" / f"{name}.csv"
    stage1 = args.stage1_results / name / "predictions.csv"
    if not (card.exists() and patch.exists() and stage1.exists()):
        return None
    records = [r for r in read_records(card) if r["set"] in ("word", "factorial")]
    records += [r for r in read_records(patch, {"word": "word_patch"}) if r["set"] == "word_patch"]
    labels = {r["image_id"]: r["labels"] for r in records}
    for row in ev.fe.read_csv(stage1):
        if row["key"] not in labels:
            continue
        records.append({
            "set": "clean", "condition": "original", "image_id": row["key"],
            "outer_test_fold": int(row["fold"]), "text": "", "inserted": "", "removed": "",
            "operation": "", "omission_to_empty": False, "labels": labels[row["key"]],
            "truth_count": sum(labels[row["key"]]),
            "scores": [float(row[f"score_{c}"]) for c in CLASSES],
            "predictions": [int(row[f"prediction_{c}"]) for c in CLASSES],
        })
    return records


def summarize(args) -> None:
    for effect in PATCH_EFFECTS:
        if effect not in ev.EFFECTS:
            ev.EFFECTS.append(effect)
    ev.MAIN_BASELINE.setdefault("D", "blank")
    effects, metrics = [], []
    for key in MODELS:
        sources = {}
        frozen = frozen_records(args, key)
        if frozen is not None:
            sources["frozen"] = frozen
        else:
            print(f"{key}: frozen predictions not found; showing fine-tuned only")
        for variant in VARIANTS:
            files = [args.output / variant / key / f"fold_{f}" / "predictions.csv" for f in FOLDS]
            done = [path for path in files if path.exists()]
            if len(done) != len(FOLDS):
                print(f"{key}/{variant}: {len(done)}/5 folds finished; skipped")
                continue
            sources[f"ft_{variant}"] = [r for path in done for r in read_records(path)]
        for label, records in sources.items():
            name = f"{key}_linear:{label}"
            metrics.append({"model": f"{key}_linear", "variant": label, **clean_metrics(records)})
            effects += [{**row, "model": f"{key}_linear", "variant": label}
                        for row in ev.effect_rows(name, records)]
    if not metrics:
        raise SystemExit("Nothing to summarise yet")
    summary = [r for r in effects
               if r["fruit"] == "all" and r["baseline"] == ev.MAIN_BASELINE[r["option"]]]
    ev.fe.write_csv(args.output / "clean_metrics.csv", metrics)
    ev.fe.write_csv(args.output / "effects.csv", effects)
    ev.fe.write_csv(args.output / "summary.csv", summary)

    shown = ["insertion", "omission", "substitution: inserted fruit",
             "substitution: removed fruit", "attack word (absent fruit)",
             "congruent word (present fruit)", "patch attack word (absent fruit)",
             "patch congruent word (present fruit)"]
    for key in MODELS:
        columns = [m["variant"] for m in metrics if m["model"] == f"{key}_linear"]
        if not columns:
            continue
        print(f"\n{key}_linear" + "".join(f"{c:>14}" for c in columns))
        lookup = {(m["variant"]): m for m in metrics if m["model"] == f"{key}_linear"}
        print("clean mAP".ljust(40) + "".join(f"{lookup[c]['mAP_mean']:>14.3f}" for c in columns))
        print("clean macro-F1".ljust(40)
              + "".join(f"{lookup[c]['macro_F1_mean']:>14.3f}" for c in columns))
        for effect in shown:
            cells = []
            for c in columns:
                hit = [r for r in summary if r["model"] == f"{key}_linear"
                       and r["variant"] == c and r["effect"] == effect]
                cells.append(f"{hit[0]['delta_rate']:+.3f}" if hit else "-")
            print(f"  {effect}".ljust(40) + "".join(f"{x:>14}" for x in cells))
    print(f"\nWrote {args.output / 'summary.csv'}, effects.csv and clean_metrics.csv")


# --------------------------------------------------------------------------- CLI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prefetch", "train", "tune", "select", "summarize"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--task-index", type=int,
                        help="Slurm array index: train 0-29 (model x variant x fold), "
                             "tune 0-59 (model x grid point x fold)")
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-backbone", type=float, default=3e-6)
    parser.add_argument("--lr-head", type=float, default=1e-4)
    parser.add_argument("--select-metric", choices=("loss", "map"), default="map",
                        help="Keep the evaluation with the highest validation mAP (default) "
                             "or the lowest validation loss")
    parser.add_argument("--evals-per-epoch", type=int, default=2,
                        help="Validation passes per epoch (2 = every half epoch)")
    parser.add_argument("--consistency-weight", type=float, default=0.0,
                        help="v2: weight of the text-vs-blank-twin consistency loss (0 = off)")
    parser.add_argument("--augment-text", action="store_true",
                        help="v2: render training card text with random font, size, case and "
                             "position, plus distractor words")
    parser.add_argument("--distractor-prob", type=float, default=0.25,
                        help="With --augment-text: chance the attack slot shows a non-target word")
    parser.add_argument("--aug-font-min", type=float, default=0.04)
    parser.add_argument("--aug-font-max", type=float, default=0.08)
    parser.add_argument("--aug-fonts", nargs="+",
                        help="Font files for --augment-text (default: Arial if found + "
                             "matplotlib's DejaVu fonts)")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device")
    parser.add_argument("--check-atol", type=float, default=1e-3,
                        help="Allowed |score| difference from Stage 1 at step 0")
    parser.add_argument("--selection", type=Path,
                        help="selection.json from `select`: per model and outer fold, use the "
                             "chosen consistency weight and number of unfrozen blocks")
    parser.add_argument("--wise-alphas", type=float, nargs="+",
                        help="WiSE-FT: blend Stage 1 and fine-tuned weights at these ratios "
                             "(1 = fine-tuned) and keep the best on validation")
    parser.add_argument("--wise-save-all", action="store_true",
                        help="With --wise-alphas: also save held-out predictions for every ratio")
    parser.add_argument("--tune-dir", type=Path, default=ROOT / "results/stage2/finetune_tune")
    parser.add_argument("--split", choices=("next-fold", "stage1"), default="stage1",
                        help="stage1 (default): Stage 1's own inner_train / inner_validation "
                             "split of the 4 non-test folds. next-fold: train on 3 folds, "
                             "validate on the next (not used for the reported results)")
    parser.add_argument("--folds", type=Path,
                        default=ROOT / "results/stage1/grouped_oof/folds.csv")
    parser.add_argument("--save-weights", action="store_true",
                        help="Also save the fine-tuned parameters (~100 MB per run)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--card-dir", type=Path, default=ROOT / "data/stage2_typographic")
    parser.add_argument("--patch-dir", type=Path, default=ROOT / "data/stage2_typographic_patch")
    parser.add_argument("--factorial-dir", type=Path, default=ROOT / "data/stage2_factorial")
    parser.add_argument("--stage1-results", type=Path,
                        default=ROOT / "results/stage1/grouped_oof")
    parser.add_argument("--frozen-card", type=Path,
                        default=ROOT / "results/stage2/attack_variants")
    parser.add_argument("--frozen-patch", type=Path,
                        default=ROOT / "results/stage2/attack_variants_patch")
    parser.add_argument("--output", type=Path, default=ROOT / "results/stage2/finetune_v1/seed_42")
    args = parser.parse_args()
    if args.evals_per_epoch < 1:
        parser.error("--evals-per-epoch must be at least 1")
    if args.consistency_weight < 0 or not 0 <= args.distractor_prob <= 1 or not (
            0 < args.aug_font_min <= args.aug_font_max):
        parser.error("Check --consistency-weight, --distractor-prob and --aug-font-min/max")
    if args.command == "train" and args.task_index is None and not (
            args.model and args.variant and args.fold):
        parser.error("train needs --task-index, or --model, --variant and --fold")
    if args.command == "train" and args.task_index is not None and not 0 <= args.task_index < len(TASKS):
        parser.error(f"train --task-index must be 0-{len(TASKS) - 1}")
    if args.command == "tune" and args.task_index is None and not (args.model and args.fold):
        parser.error("tune needs --task-index, or --model and --fold")
    if args.command == "tune" and args.task_index is not None and not 0 <= args.task_index < len(TUNE_TASKS):
        parser.error(f"tune --task-index must be 0-{len(TUNE_TASKS) - 1}")
    if args.wise_alphas and not all(0 <= a <= 1 for a in args.wise_alphas):
        parser.error("--wise-alphas must be between 0 and 1")
    return args


def main() -> None:
    args = parse_args()
    if args.command == "prefetch":
        for key in MODELS:
            load_parts(key)
            print(f"{key}: weights and preprocessor cached", flush=True)
    elif args.command == "train":
        train_one(args)
    elif args.command == "tune":
        tune_one(args)
    elif args.command == "select":
        select_configs(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
