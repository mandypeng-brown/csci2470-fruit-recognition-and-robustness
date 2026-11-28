#!/usr/bin/env python3
"""Fine-tune only SigLIP 2's last vision block and its fruit classifier."""

import argparse
import copy
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score
from transformers import AutoModel, AutoProcessor

from run_stage1 import CHECKPOINTS, CLASSES, REVISIONS, SEED, choose_thresholds, load_split, report


@torch.no_grad()
def cache_inputs(vision, processor, rows, dataset, device, batch_size):
    """Cache the exact input to the last block while its prefix is frozen."""
    chunks = []

    def capture(_module, args):
        chunks.append(args[0].detach().cpu())

    hook = vision.encoder.layers[-1].register_forward_pre_hook(capture)
    try:
        for start in range(0, len(rows), batch_size):
            images = []
            for row in rows[start:start + batch_size]:
                with Image.open(dataset / row["image_path"]) as source:
                    images.append(ImageOps.exif_transpose(source).convert("RGB"))
            pixels = processor(images=images, return_tensors="pt").to(device)
            vision(**pixels)
            end = min(start + batch_size, len(rows))
            if start == 0 or end == len(rows) or start // batch_size % 10 == 0:
                print(f"Cached image tokens {end}/{len(rows)}", flush=True)
    finally:
        hook.remove()
    return torch.cat(chunks)


def logits(vision, head, inputs):
    hidden = vision.encoder.layers[-1](inputs, attention_mask=None)
    pooled = vision.head(vision.post_layernorm(hidden))
    return head(torch.nn.functional.normalize(pooled, dim=1))


@torch.no_grad()
def predict(vision, head, inputs, device, batch_size):
    return torch.cat([logits(vision, head, chunk.to(device)).cpu() for chunk in inputs.split(batch_size)]).numpy()


def verify_frozen_predictions(baseline_dir, rows, scores):
    with (baseline_dir / "validation_predictions.csv").open(newline="", encoding="utf-8") as stream:
        baseline = list(csv.DictReader(stream))
    if [row["key"] for row in rows] != [row["key"] for row in baseline]:
        raise ValueError("Frozen baseline uses a different validation split")
    expected = np.array([[float(row[f"score_{c}"]) for c in CLASSES] for row in baseline])
    np.testing.assert_allclose(scores, expected, atol=0.003, rtol=0.002)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/fruit_691"))
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint, revision = CHECKPOINTS["siglip2"], REVISIONS["siglip2"]
    rows, labels, split_hash = load_split(args.dataset)
    frozen_metrics = json.loads((args.baseline_dir / "metrics.json").read_text())
    if any(frozen_metrics.get(k) != v for k, v in {
        "checkpoint": checkpoint, "checkpoint_revision": revision, "split_sha256": split_hash,
    }.items()):
        raise ValueError("Frozen baseline checkpoint or split differs")
    train, val, test = (np.array([r["split"] == split for r in rows]) for split in ("train", "validation", "test"))
    train_rows, val_rows, test_rows = ([r for r in rows if r["split"] == split] for split in ("train", "validation", "test"))
    model = AutoModel.from_pretrained(checkpoint, revision=revision, use_safetensors=True)
    vision = model.vision_model.to(device).eval().requires_grad_(False)
    del model
    processor = AutoProcessor.from_pretrained(checkpoint, revision=revision, use_fast=False)
    batch_size = 16
    train_inputs = cache_inputs(vision, processor, train_rows, args.dataset, device, batch_size)
    val_inputs = cache_inputs(vision, processor, val_rows, args.dataset, device, batch_size)
    block = vision.encoder.layers[-1]
    head = torch.nn.Linear(vision.config.hidden_size, len(CLASSES)).to(device)
    head.load_state_dict(torch.load(args.baseline_dir / "head.pt", map_location="cpu", weights_only=True))
    frozen_val = predict(vision, head, val_inputs, device, batch_size)
    verify_frozen_predictions(args.baseline_dir, val_rows, frozen_val)
    frozen_val_map = float(average_precision_score(labels[val], frozen_val, average="macro"))
    print(f"Verified frozen validation logits, mAP={frozen_val_map:.4f}", flush=True)
    block.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": block.parameters(), "lr": 1e-5},
        {"params": head.parameters(), "lr": 1e-4},
    ], weight_decay=0.01)
    rng = torch.Generator().manual_seed(SEED)
    targets = torch.from_numpy(labels[train]).float()
    criterion = torch.nn.BCEWithLogitsLoss()
    best_map, best_epoch, best_state = -1.0, 0, None
    history = []
    max_epochs, patience = 8, 3
    for epoch in range(1, max_epochs + 1):
        block.train()
        for selection in torch.randperm(len(targets), generator=rng).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            prediction = logits(vision, head, train_inputs[selection].to(device))
            loss = criterion(prediction, targets[selection].to(device))
            loss.backward()
            optimizer.step()
        block.eval()
        validation_scores = predict(vision, head, val_inputs, device, batch_size)
        val_map = float(average_precision_score(labels[val], validation_scores, average="macro"))
        pear_ap = float(average_precision_score(labels[val, 1], validation_scores[:, 1]))
        history.append({"epoch": epoch, "validation_mAP": val_map, "validation_pear_AP": pear_ap})
        print(f"Epoch {epoch}: validation mAP={val_map:.4f}, pear AP={pear_ap:.4f}", flush=True)
        if val_map > best_map:
            best_map, best_epoch = val_map, epoch
            best_state = {"last_block": copy.deepcopy(block.state_dict()), "head": copy.deepcopy(head.state_dict())}
        if epoch - best_epoch >= patience:
            break

    block.load_state_dict(best_state["last_block"])
    head.load_state_dict(best_state["head"])
    validation_scores = predict(vision, head, val_inputs, device, batch_size)
    thresholds = choose_thresholds(labels[val], validation_scores)
    test_inputs = cache_inputs(vision, processor, test_rows, args.dataset, device, batch_size)
    scores = np.zeros(labels.shape, dtype=np.float32)
    scores[val] = validation_scores
    scores[test] = predict(vision, head, test_inputs, device, batch_size)
    report(args.output_dir, rows, labels, scores, thresholds, val, test, {
        "checkpoint": checkpoint, "checkpoint_revision": revision, "split_sha256": split_hash,
        "method": "fine_tune_last_vision_block", "seed": SEED, "device": device,
        "train_images": int(train.sum()), "best_epoch": best_epoch, "validation_mAP": best_map,
        "frozen_validation_mAP": frozen_val_map,
        "hyperparameters": {"encoder_lr": 1e-5, "head_lr": 1e-4, "weight_decay": 0.01,
                            "max_epochs": max_epochs, "patience": patience, "batch_size": batch_size},
        "validation_history": history,
    })
    torch.save({name: {k: v.cpu() for k, v in state.items()} for name, state in best_state.items()},
               args.output_dir / "last_block_and_head.pt")


if __name__ == "__main__":
    main()
