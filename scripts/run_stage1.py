#!/usr/bin/env python3
"""Evaluate clean-image zero-shot and frozen-encoder fruit baselines."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, f1_score
from transformers import AutoConfig, AutoModel, AutoProcessor, CLIPModel

CHECKPOINTS = {
    "clip": "openai/clip-vit-base-patch32",
    "siglip2": "google/siglip2-base-patch16-224",
    "dinov3": "timm/vit_small_patch16_dinov3.lvd1689m",
}
REVISIONS = {
    "clip": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    "siglip2": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
    "dinov3": "3bf4720a82ec2066db88137180ff1f83a675cef0",
}
CLIP_WEIGHTS_REVISION = "c237dc49a33fc61debc9276459120b7eac67e7ef"
INPUT_SIZE = {"clip": 224, "siglip2": 224, "dinov3": 256}
PADDING_RGB = (127, 127, 127)
CLASSES = ("apple", "pear", "peach", "grapes", "lemon")
PROMPTS = tuple(f"this is a painting containing {fruit}." for fruit in (
    "apples", "pears", "peaches", "grapes", "lemons"
))
SEED = 42


def load_split(dataset):
    path = dataset / "stage1/splits.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["key", "image_path", "split", *CLASSES]:
            raise ValueError("Unexpected split CSV schema")
        rows = list(reader)
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Repeated image ID in split CSV")
    if {row["split"] for row in rows} != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation and test")
    labels = np.array([[int(row[c]) for c in CLASSES] for row in rows])
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary labels")
    return rows, labels, hashlib.sha256(path.read_bytes()).hexdigest()


def letterbox(image, size):
    resized = ImageOps.contain(image, (size, size), method=Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), PADDING_RGB)
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


@torch.inference_mode()
def encode(args, rows, device):
    checkpoint = CHECKPOINTS[args.model]
    revision = REVISIONS[args.model]
    if args.model == "dinov3":
        import timm
        model = timm.create_model(f"hf-hub:{checkpoint}@{revision}", pretrained=True, num_classes=0).to(device).eval()
        processor = timm.data.create_transform(**timm.data.resolve_model_data_config(model), is_training=False)
    else:
        if args.model == "clip":
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            config = AutoConfig.from_pretrained(checkpoint, revision=revision)
            weights = hf_hub_download(checkpoint, "model.safetensors", revision=CLIP_WEIGHTS_REVISION)
            model = CLIPModel.from_pretrained(None, config=config, state_dict=load_file(weights))
        else:
            model = AutoModel.from_pretrained(checkpoint, revision=revision, use_safetensors=True)
        model = model.to(device).eval()
        processor = AutoProcessor.from_pretrained(checkpoint, revision=revision, use_fast=False)
    score_batches, feature_batches = [], []
    want_scores = args.method in ("zero-shot", "both")
    want_features = args.method in ("linear", "both")
    text = None
    if want_scores:
        padding = {"padding": "max_length", "max_length": 64} if args.model == "siglip2" else {"padding": True}
        text = processor(text=list(PROMPTS), truncation=True, return_tensors="pt", **padding).to(device)
    for i in range(0, len(rows), args.batch_size):
        images = []
        for row in rows[i:i + args.batch_size]:
            with Image.open(args.dataset / row["image_path"]) as source:
                rgb = ImageOps.exif_transpose(source).convert("RGB")
                if getattr(args, "preprocessing", "default") == "letterbox":
                    rgb = letterbox(rgb, getattr(args, "resolution", None) or INPUT_SIZE[args.model])
                images.append(rgb)
        if args.model == "dinov3":
            inputs = torch.stack([processor(img) for img in images]).to(device)
            feature_batches.append(model(inputs).float().cpu().numpy())
        else:
            if getattr(args, "resolution", None):
                size = args.resolution
                pixels = processor.image_processor(images, do_resize=False, return_tensors="pt").to(device)
                assert pixels.pixel_values.shape[-2:] == (size, size)
                pixels["interpolate_pos_encoding"] = True
            else:
                pixels = processor(images=images, return_tensors="pt").to(device)
        if want_scores:
            result = model(**pixels, **text)
            score_batches.append(result.logits_per_image.float().cpu().numpy())
        if want_features and args.model != "dinov3":
            vision = result.vision_model_output if want_scores else model.vision_model(**pixels)
            if getattr(args, "resolution", None):
                tokens = vision.last_hidden_state.shape[1]
                assert tokens == (args.resolution // model.config.vision_config.patch_size) ** 2
                if i == 0:
                    print(f"Verified input {tuple(pixels.pixel_values.shape)}, {tokens} patch tokens", flush=True)
            features = vision.pooler_output
            feature_batches.append(features.float().cpu().numpy())
        if i == 0 or i + args.batch_size >= len(rows) or i // args.batch_size % 10 == 0:
            print(f"{args.model}: encoded {min(i+args.batch_size, len(rows))}/{len(rows)}", flush=True)
    return (
        np.concatenate(score_batches) if want_scores else None,
        np.concatenate(feature_batches) if want_features else None,
        revision,
    )


def train_probe(features, labels, train, validation):
    features = torch.from_numpy(features).float()
    features = torch.nn.functional.normalize(features, dim=1)
    targets = torch.from_numpy(labels).float()
    train_x, train_y = features[train], targets[train]
    best = None
    for decay in (0.0, 0.01, 0.1):
        torch.manual_seed(SEED)
        head = torch.nn.Linear(features.shape[1], len(CLASSES))
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=decay)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        for epoch in range(1, 201):
            optimizer.zero_grad()
            loss = loss_fn(head(train_x), train_y)
            loss.backward()
            optimizer.step()
            if epoch not in (50, 100, 200):
                continue
            with torch.no_grad():
                val_scores = head(features[validation]).numpy()
                ap = average_precision_score(labels[validation], val_scores, average="macro")
                if best is None or ap > best[0]:
                    best = (ap, decay, epoch, {k: v.detach().clone() for k, v in head.state_dict().items()})
    score, decay, epoch, state = best
    head.load_state_dict(state)
    with torch.no_grad():
        return head(features).numpy(), {"weight_decay": decay, "epochs": epoch, "learning_rate": 0.01,
                                        "validation_mAP": score}, state


def choose_thresholds(labels, scores):
    thresholds = []
    for y, s in zip(labels.T, scores.T, strict=True):
        if set(y) != {0, 1}:
            raise ValueError("Each fruit needs positive and negative validation labels")
        candidates = np.unique(s)
        best = max(candidates, key=lambda t: (f1_score(y, s >= t, zero_division=0), t))
        thresholds.append(float(best))
    return np.array(thresholds)


def report(output, rows, labels, scores, thresholds, validation, test, config):
    output.mkdir(parents=True, exist_ok=True)
    pred = scores >= thresholds
    aps = average_precision_score(labels[test], scores[test], average=None)
    f1 = f1_score(labels[test], pred[test], average=None, zero_division=0)
    metrics = {
        **config,
        "validation_images": int(validation.sum()),
        "test_images": int(test.sum()),
        "mAP": float(aps.mean()),
        "macro_f1": float(f1.mean()),
        "classes": {c: {"ap": float(a), "f1": float(f), "threshold": float(t), "test_positives": int(n)}
                    for c, a, f, t, n in zip(CLASSES, aps, f1, thresholds, labels[test].sum(0), strict=True)},
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, mask in (("validation", validation), ("test", test)):
        with (output / f"{name}_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["key", *[f"{kind}_{c}" for kind in ("label", "score", "prediction") for c in CLASSES]])
            for i in np.flatnonzero(mask):
                writer.writerow([rows[i]["key"], *labels[i], *scores[i], *pred[i].astype(int)])
    print(f"{output.name}: mAP={metrics['mAP']:.4f}, macro-F1={metrics['macro_f1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/fruit_691"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=CHECKPOINTS, required=True)
    parser.add_argument("--method", choices=("zero-shot", "linear", "both"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--preprocessing", choices=("default", "letterbox"), default="default")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--resolution", type=int)
    args = parser.parse_args()
    if args.resolution is not None and (args.model != "siglip2" or args.method != "linear"
            or args.preprocessing != "letterbox" or args.resolution <= 0 or args.resolution % 16):
        parser.error("--resolution requires SigLIP2 linear letterbox and a positive multiple of 16")
    if args.batch_size <= 0 or (args.model == "dinov3" and args.method != "linear"):
        parser.error("Use a positive batch size and --method linear for DINOv3")
    torch.set_num_threads(4)
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    rows, labels, split_hash = load_split(args.dataset)
    if args.method == "zero-shot":
        keep = np.array([row["split"] != "train" for row in rows])
        rows = [row for row, included in zip(rows, keep, strict=True) if included]
        labels = labels[keep]
    train, validation, test = (np.array([r["split"] == split for r in rows]) for split in ("train", "validation", "test"))
    zero_scores, features, revision = encode(args, rows, device)
    config = {"checkpoint": CHECKPOINTS[args.model], "checkpoint_revision": revision,
              "split_sha256": split_hash, "seed": SEED, "device": device,
              "preprocessing": args.preprocessing, "input_size": args.resolution or INPUT_SIZE[args.model]}
    if args.resolution:
        config["interpolate_pos_encoding"] = True
    if args.preprocessing == "letterbox":
        config["padding_rgb"] = PADDING_RGB
    if args.model == "clip":
        config["weights_revision"] = CLIP_WEIGHTS_REVISION
    if zero_scores is not None:
        report(args.output_dir / f"{args.model}_zero_shot", rows, labels, zero_scores,
               choose_thresholds(labels[validation], zero_scores[validation]), validation, test,
               {**config, "method": "zero_shot", "prompts": PROMPTS, "score_type": "image_text_logits"})
    if features is not None:
        scores, params, state = train_probe(features, labels, train, validation)
        out = args.output_dir / f"{args.model}_linear"
        report(out, rows, labels, scores, choose_thresholds(labels[validation], scores[validation]),
               validation, test, {**config, "method": "linear_probe", "train_images": int(train.sum()),
                                  "feature_normalization": "L2", "hyperparameters": params})
        torch.save(state, out / "head.pt")


if __name__ == "__main__":
    main()
