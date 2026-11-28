#!/usr/bin/env python3
"""Tune clean-image frozen baselines using only the validation partition."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from run_stage1 import CHECKPOINTS, CLASSES, PROMPTS, REVISIONS, SEED, choose_thresholds, encode, load_split, report

PLURALS = ("apples", "pears", "peaches", "grapes", "lemons")
TEMPLATES = {
    "painting_containing": PROMPTS,
    "painting_of": tuple(f"a painting of {f}." for f in PLURALS),
    "artwork_featuring": tuple(f"an artwork featuring {f}." for f in PLURALS),
    "fruit_name": PLURALS,
}
ZERO_NAMES = (*TEMPLATES, "template_rank_average")
C_VALUES = (0.01, 0.1, 1, 10, 100, 1000)


@torch.inference_mode()
def encode_multi(args, rows, device):
    """Compute pooled image features and all prompt logits in one image pass."""
    from transformers import AutoConfig, AutoModel, AutoProcessor, CLIPModel

    model_name, revision = CHECKPOINTS[args.model], REVISIONS[args.model]
    if args.model == "clip":
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from run_stage1 import CLIP_WEIGHTS_REVISION

        config = AutoConfig.from_pretrained(model_name, revision=revision)
        weights = hf_hub_download(model_name, "model.safetensors", revision=CLIP_WEIGHTS_REVISION)
        model = CLIPModel.from_pretrained(None, config=config, state_dict=load_file(weights))
    else:
        model = AutoModel.from_pretrained(model_name, revision=revision, use_safetensors=True)
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(model_name, revision=revision, use_fast=False)
    padding = {"padding": "max_length", "max_length": 64} if args.model == "siglip2" else {"padding": True}
    prompts = [prompt for templates in TEMPLATES.values() for prompt in templates]
    words = processor(text=prompts, truncation=True, return_tensors="pt", **padding).to(device)
    all_features, all_scores = [], []
    for start in range(0, len(rows), args.batch_size):
        images = []
        for row in rows[start:start + args.batch_size]:
            with Image.open(args.dataset / row["image_path"]) as im:
                images.append(ImageOps.exif_transpose(im).convert("RGB"))
        pixels = processor(images=images, return_tensors="pt").to(device)
        result = model(**pixels, **words)
        all_features.append(result.vision_model_output.pooler_output.float().cpu().numpy())
        all_scores.append(result.logits_per_image.float().cpu().numpy())
        if start == 0 or start + args.batch_size >= len(rows) or start // args.batch_size % 10 == 0:
            print(f"{args.model}: {min(start + args.batch_size, len(rows))}/{len(rows)}", flush=True)
    scores = np.concatenate(all_scores).reshape(len(rows), len(TEMPLATES), len(CLASSES))
    return np.concatenate(all_features), scores


def search_table(path, columns, data):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(data)


def original_predictions(baseline, rows, val, expected):
    with (baseline / "validation_predictions.csv").open(newline="", encoding="utf-8") as stream:
        data = list(csv.DictReader(stream))
    if [r["key"] for r in rows[val]] != [r["key"] for r in data]:
        raise ValueError("Baseline IDs differ")
    scores = np.array([[float(r[f"score_{c}"]) for c in CLASSES] for r in data], dtype=np.float32)
    np.testing.assert_allclose(expected, scores, atol=0.004, rtol=0.002)


def run(args):
    from scipy.stats import rankdata

    torch.set_num_threads(4)
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    rows, labels, sha = load_split(args.dataset)
    rows = np.array(rows, dtype=object)
    train, val, test = (np.array([r["split"] == s for r in rows]) for s in ("train", "validation", "test"))

    if args.model == "dinov3":
        args.method = "linear"
        _, features, _ = encode(args, rows, device)
        prompt_scores = None
    else:
        features, prompt_scores = encode_multi(args, rows, device)
    x = torch.nn.functional.normalize(torch.from_numpy(features), dim=1).numpy()
    config = {"checkpoint": CHECKPOINTS[args.model], "checkpoint_revision": REVISIONS[args.model],
              "split_sha256": sha, "seed": SEED, "device": device}
    if args.model == "clip":
        from run_stage1 import CLIP_WEIGHTS_REVISION

        config["weights_revision"] = CLIP_WEIGHTS_REVISION

    def ap(scores):
        return float(average_precision_score(labels[val], scores[val], average="macro"))

    linear_dir = args.baseline_dir / f"{args.model}_linear"
    state = torch.load(linear_dir / "head.pt", map_location="cpu", weights_only=True)
    w, b = state["weight"].numpy(), state["bias"].numpy()
    orig_scores = x @ w.T + b
    original_predictions(linear_dir, rows, val, orig_scores[val])
    best = (ap(orig_scores), "existing", None, None, w, b)
    trials = [[*best[:4]]]
    for weight in (None, "balanced"):
        for c in C_VALUES:
            heads = [LogisticRegression(C=c, class_weight=weight, max_iter=2000, tol=1e-8)
                     .fit(x[train], labels[train, i]) for i in range(len(CLASSES))]
            w = np.concatenate([h.coef_ for h in heads])
            b = np.concatenate([h.intercept_ for h in heads])
            score = ap(x @ w.T + b)
            trials.append([score, "logistic", c, weight])
            if score > best[0]:
                best = (score, "logistic", c, weight, w, b)
    best_ap, variant, c, weight, w, b = best
    scores = x @ w.T + b
    linear_out = args.output_dir / f"{args.model}_linear"
    report(linear_out, rows, labels, scores, choose_thresholds(labels[val], scores[val]), val, test, {
        **config, "method": "linear_probe", "selected": variant, "train_images": int(train.sum()),
        "C": c, "class_weight": weight, "validation_mAP": best_ap, "baseline_validation_mAP": trials[0][0],
    })
    torch.save({"weight": torch.from_numpy(w), "bias": torch.from_numpy(b)}, linear_out / "head.pt")
    search_table(linear_out / "validation_search.csv", ["validation_mAP", "candidate", "C", "class_weight"], trials)

    if prompt_scores is not None:
        original_predictions(args.baseline_dir / f"{args.model}_zero_shot", rows, val, prompt_scores[val, 0])
        # Fit each prompt's empirical score distribution on Validation only.
        ref = np.sort(prompt_scores[val], axis=0)
        percentiles = np.stack([
            np.column_stack([np.interp(prompt_scores[:, i, j], ref[:, i, j],
                                      rankdata(ref[:, i, j], method="average") / len(ref))
                             for j in range(len(CLASSES))])
            for i in range(len(TEMPLATES))
        ], axis=1)
        candidate_scores = [prompt_scores[:, i] for i in range(len(TEMPLATES))] + [percentiles.mean(axis=1)]
        trials = [(name, ap(scores)) for name, scores in zip(ZERO_NAMES, candidate_scores, strict=True)]
        index = max(range(len(trials)), key=lambda i: trials[i][1])
        scores = candidate_scores[index]
        selected = ZERO_NAMES[index]
        zero_out = args.output_dir / f"{args.model}_zero_shot"
        report(zero_out, rows, labels, scores, choose_thresholds(labels[val], scores[val]), val, test, {
            **config, "method": "zero_shot", "selected": selected, "validation_mAP": trials[index][1],
            "baseline_validation_mAP": trials[0][1], "prompts": TEMPLATES.get(selected, TEMPLATES),
            "score_type": "validation_percentile_mean" if index == len(TEMPLATES) else "image_text_logits",
        })
        if index == len(TEMPLATES):
            np.save(zero_out / "validation_prompt_score_reference.npy", ref)
        search_table(zero_out / "validation_search.csv", ["candidate", "validation_mAP"], trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/fruit_691"))
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=CHECKPOINTS, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--batch-size", type=int, default=16)
    run(parser.parse_args())
