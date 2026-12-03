#!/usr/bin/env python3
"""Grouped bootstrap confidence intervals for the Stage 2 text-attack results.

Reads prediction CSVs that already exist; nothing is encoded or trained, so this runs
on a laptop. It imports ``evaluate_attack_variants.py`` (unchanged) for the effect
definitions, so every point estimate here equals the number in that script's tables.

Resampling unit: the artwork group (``group_id``), the same unit Stage 1 kept together
across folds. Each replicate draws groups with replacement and recomputes, on that one
resample:
    * every attack effect (change in prediction rate of the edited fruit), and
    * clean mAP and macro-F1 on the original images (pooled over folds).
Differences between models (fine-tuned - frozen, text - clean control) are computed
on the same resample for both sides, i.e. a paired bootstrap. Intervals are percentile
intervals (default 95%, 2000 replicates).

Sources, per model:
    frozen       results/stage2/attack_variants/predictions/<model>.csv        (card, sentences)
                 results/stage2/attack_variants_patch/predictions/<model>.csv  (patch)
                 results/stage1/grouped_oof/<model>/predictions.csv            (clean)
    <run>:text   <run dir>/text/<encoder>/fold_*/predictions.csv     (fine-tuned, linear models)
    <run>:clean  <run dir>/clean/<encoder>/fold_*/predictions.csv

Usage, from the project root:

    python scripts/stage2/bootstrap_effects.py
    python scripts/stage2/bootstrap_effects.py --runs v1=results/stage2/finetune v2=results/stage2/finetune_v2
    python scripts/stage2/bootstrap_effects.py --replicates 5000 --models siglip2_linear

Outputs (``results/stage2/bootstrap/``):
    effects_ci.csv       estimate and CI for every model x source x effect
    differences_ci.csv   paired differences: <run>:text - frozen, <run>:clean - frozen,
                         <run>:text - <run>:clean; "excludes_zero" marks CIs that do not cross 0
    clean_ci.csv         clean mAP / macro-F1 with CIs, and their paired differences
    run_config.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_attack_variants as ev  # noqa: E402  (unchanged; effect definitions)

ROOT = ev.ROOT
CLASSES = ev.CLASSES
ALL_MODELS = tuple(ev.MODEL_SPECS)
PATCH_EFFECTS = [
    ("D", "patch attack word (absent fruit)", "word_patch", "attack", "text", ("blank",), None),
    ("D", "patch congruent word (present fruit)", "word_patch", "congruent", "text",
     ("blank",), None),
]
MAIN_BASELINE = {**ev.MAIN_BASELINE, "D": "blank"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    parser.add_argument(
        "--runs", nargs="*", metavar="NAME=DIR",
        default=["v1=results/stage2/finetune", "v2=results/stage2/finetune_v2",
                 "v3=results/stage2/finetune_v3"],
        help="Fine-tuning output folders to include (missing ones are skipped)")
    parser.add_argument("--frozen-card", type=Path, default=ROOT / "results/stage2/attack_variants")
    parser.add_argument("--frozen-patch", type=Path,
                        default=ROOT / "results/stage2/attack_variants_patch")
    parser.add_argument("--stage1-results", type=Path,
                        default=ROOT / "results/stage1/grouped_oof")
    parser.add_argument("--card-conditions", type=Path,
                        default=ROOT / "data/stage2_typographic/conditions.csv",
                        help="Source of each artwork's group_id and labels")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--output", type=Path, default=ROOT / "results/stage2/bootstrap")
    return parser.parse_args()


# --------------------------------------------------------------------------- loading


def load_rows(path: Path, rename: dict[str, str] | None = None, keep=None) -> list[dict]:
    """Prediction CSV in the evaluator's format -> compact records."""
    records = []
    for row in ev.fe.read_csv(path):
        set_name = (rename or {}).get(row["set"], row["set"])
        if keep is not None and set_name not in keep:
            continue
        records.append({
            "set": set_name, "condition": row["condition"], "image_id": row["image_id"],
            "text": row["text"], "inserted": row["inserted"], "removed": row["removed"],
            "operation": row["operation"], "omission_to_empty": row["omission_to_empty"] == "1",
            "truth_count": sum(int(row[f"label_{c}"]) for c in CLASSES),
            "scores": [float(row[f"score_{c}"]) for c in CLASSES],
            "predictions": [int(row[f"prediction_{c}"]) for c in CLASSES],
        })
    return records


def stage1_clean(path: Path, truth: dict[str, list[int]]) -> list[dict]:
    return [{
        "set": "clean", "condition": "original", "image_id": row["key"], "text": "",
        "inserted": "", "removed": "", "operation": "", "omission_to_empty": False,
        "truth_count": sum(truth[row["key"]]),
        "scores": [float(row[f"score_{c}"]) for c in CLASSES],
        "predictions": [int(row[f"prediction_{c}"]) for c in CLASSES],
    } for row in ev.fe.read_csv(path) if row["key"] in truth]


def load_sources(args, model: str, truth) -> dict[str, list[dict]]:
    sources = {}
    card = args.frozen_card / "predictions" / f"{model}.csv"
    patch = args.frozen_patch / "predictions" / f"{model}.csv"
    stage1 = args.stage1_results / model / "predictions.csv"
    frozen = []
    if card.exists():
        frozen += load_rows(card)
    if patch.exists():
        frozen += load_rows(patch, {"word": "word_patch"}, keep={"word_patch"})
    if stage1.exists():
        frozen += stage1_clean(stage1, truth)
    if frozen:
        sources["frozen"] = frozen
    encoder, method = ev.MODEL_SPECS[model]
    if method != "linear":
        return sources
    for spec in args.runs:
        name, directory = spec.split("=", 1)
        for variant in ("text", "clean"):
            files = [ROOT / directory / variant / encoder / f"fold_{f}" / "predictions.csv"
                     for f in range(1, 6)]
            if all(path.exists() for path in files):
                sources[f"{name}:{variant}"] = [r for path in files for r in load_rows(path)]
            elif any(path.exists() for path in files):
                print(f"{model} {name}:{variant}: only some folds finished; skipped")
    return sources


# --------------------------------------------------------------------------- statistics


def effect_pairs(records, effect, group_index, n_groups: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-group sums for one effect: (pairs per group, sum of attacked - baseline)."""
    _, _, set_name, condition, target, baselines, keep = effect
    baseline = MAIN_BASELINE[effect[0]]
    if baseline not in baselines:
        baseline = baselines[0]
    index = {(r["set"], r["condition"], r["image_id"], r["text"]): r for r in records}
    counts = np.zeros(n_groups)
    sums = np.zeros(n_groups)
    for r in records:
        if r["set"] != set_name or r["condition"] != condition or (keep and not keep(r)):
            continue
        fruit = r[target]
        base = index.get((set_name, baseline, r["image_id"], ""))
        if not fruit or base is None:
            continue
        j = CLASSES.index(fruit)
        g = group_index[r["image_id"]]
        counts[g] += 1
        sums[g] += r["predictions"][j] - base["predictions"][j]
    return (counts, sums) if counts.sum() else None


def clean_arrays(records, group_index):
    clean = [r for r in records if r["set"] == "clean"]
    if not clean:
        return None
    return {
        "image_ids": [r["image_id"] for r in clean],
        "groups": np.array([group_index[r["image_id"]] for r in clean]),
        "scores": np.array([r["scores"] for r in clean]),
        "predictions": np.array([r["predictions"] for r in clean]),
    }


def weighted_ap(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    """Average precision with sample weights; same definition as sklearn's (ties grouped)."""
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    tps, fps = np.cumsum(y * w), np.cumsum((1 - y) * w)
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last index of each distinct score
    tps, fps = tps[last], fps[last]
    precision = np.divide(tps, tps + fps, out=np.zeros_like(tps), where=(tps + fps) > 0)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def clean_scores(arrays, truth, weights=None) -> tuple[float, float]:
    """Pooled macro mAP and macro-F1 on the originals, with per-group bootstrap weights."""
    labels = arrays.get("labels")
    if labels is None:
        labels = arrays["labels"] = np.array([truth[i] for i in arrays["image_ids"]], float)
    w = np.ones(len(labels)) if weights is None else weights[arrays["groups"]]
    scores, preds = arrays["scores"], arrays["predictions"]
    aps, f1s = [], []
    for j in range(len(CLASSES)):
        y = labels[:, j]
        positives = float((w * y).sum())
        if 0 < positives < w.sum():
            aps.append(weighted_ap(y, scores[:, j], w))
        tp = float((w * y * preds[:, j]).sum())
        fp = float((w * (1 - y) * preds[:, j]).sum())
        fn = float((w * y * (1 - preds[:, j])).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return float(np.mean(aps)), float(np.mean(f1s))


def interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(values[np.isfinite(values)], [tail, 100 - tail])
    return float(low), float(high)


def main() -> None:
    args = parse_args()
    effects = [*ev.EFFECTS, *[e for e in PATCH_EFFECTS if e not in ev.EFFECTS]]
    card_rows = ev.fe.read_csv(args.card_conditions)
    group_of, truth = {}, {}
    for row in card_rows:
        group_of[row["image_id"]] = row["group_id"]
        truth[row["image_id"]] = [int(row[f"label_{c}"]) for c in CLASSES]
    groups = sorted(set(group_of.values()))
    group_index = {image: groups.index(g) for image, g in group_of.items()}
    rng = np.random.default_rng(args.seed)
    # One shared set of resamples: every model, source and difference uses the same draws.
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)),
                              size=args.replicates).astype(float)
    print(f"{len(group_of)} artworks in {len(groups)} groups; {args.replicates} replicates")

    effect_rows, difference_rows, clean_rows = [], [], []
    for model in args.models:
        sources = load_sources(args, model, truth)
        if not sources:
            print(f"{model}: no predictions found; skipped")
            continue
        print(f"{model}: {', '.join(sources)}", flush=True)
        replicate_values: dict[tuple[str, str], np.ndarray] = {}
        estimates: dict[tuple[str, str], float] = {}
        for label, records in sources.items():
            for effect in effects:
                pair = effect_pairs(records, effect, group_index, len(groups))
                if pair is None:
                    continue
                counts, sums = pair
                estimate = sums.sum() / counts.sum()
                with np.errstate(invalid="ignore", divide="ignore"):
                    boot = (weights @ sums) / (weights @ counts)
                low, high = interval(boot, args.confidence)
                key = (label, effect[1])
                replicate_values[key], estimates[key] = boot, estimate
                effect_rows.append({
                    "model": model, "source": label, "option": effect[0], "effect": effect[1],
                    "baseline": MAIN_BASELINE[effect[0]] if MAIN_BASELINE[effect[0]] in effect[5]
                    else effect[5][0],
                    "pairs": int(counts.sum()), "groups": int((counts > 0).sum()),
                    "estimate": float(estimate), "ci_low": low, "ci_high": high,
                })
            arrays = clean_arrays(records, group_index)
            if arrays is not None:
                ap, f1 = clean_scores(arrays, truth)
                boot = np.array([clean_scores(arrays, truth, w) for w in weights])
                for j, metric in enumerate(("clean_mAP_pooled", "clean_macro_F1_pooled")):
                    key = (label, metric)
                    replicate_values[key], estimates[key] = boot[:, j], (ap, f1)[j]
                    low, high = interval(boot[:, j], args.confidence)
                    clean_rows.append({"model": model, "source": label, "metric": metric,
                                       "comparison": "", "estimate": estimates[key],
                                       "ci_low": low, "ci_high": high})

        runs = sorted({label.split(":")[0] for label in sources if ":" in label})
        comparisons = []
        for run in runs:
            comparisons += [(f"{run}:text", "frozen"), (f"{run}:clean", "frozen"),
                            (f"{run}:text", f"{run}:clean")]
        for left, right in comparisons:
            for (label, name), boot in list(replicate_values.items()):
                if label != left or (right, name) not in replicate_values:
                    continue
                diff = boot - replicate_values[(right, name)]
                estimate = estimates[(left, name)] - estimates[(right, name)]
                low, high = interval(diff, args.confidence)
                row = {"model": model, "comparison": f"{left} - {right}",
                       "estimate": float(estimate), "ci_low": low, "ci_high": high,
                       "excludes_zero": bool(low > 0 or high < 0)}
                if name.startswith("clean_"):
                    clean_rows.append({"model": model, "source": "", "metric": name,
                                       **{k: row[k] for k in ("comparison", "estimate",
                                                              "ci_low", "ci_high")}})
                else:
                    difference_rows.append({**row, "effect": name})

    args.output.mkdir(parents=True, exist_ok=True)
    ev.fe.write_csv(args.output / "effects_ci.csv", effect_rows)
    if difference_rows:
        ev.fe.write_csv(args.output / "differences_ci.csv", difference_rows)
    if clean_rows:
        ev.fe.write_csv(args.output / "clean_ci.csv", clean_rows)
    ev.fe.write_json(args.output / "run_config.json", {
        "replicates": args.replicates, "confidence": args.confidence, "seed": args.seed,
        "resampling_unit": "group_id", "groups": len(groups), "artworks": len(group_of),
        "interval": "percentile", "paired_differences": True, "runs": args.runs,
        "clean_metrics": "pooled over folds (point estimates can differ slightly from "
                         "the per-fold means reported by finetune_text_robustness summarize)",
    })

    # Console summary: headline effects and the fine-tuned - frozen differences.
    shown = ["attack word (absent fruit)", "patch attack word (absent fruit)", "insertion",
             "omission", "substitution: inserted fruit", "substitution: removed fruit"]
    pct = int(round(args.confidence * 100))
    for model in args.models:
        rows = [r for r in effect_rows if r["model"] == model and r["effect"] in shown]
        if not rows:
            continue
        print(f"\n{model}   effect [{pct}% CI]")
        sources = list(dict.fromkeys(r["source"] for r in rows))
        for effect in shown:
            cells = [f"{r['estimate']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
                     for s in sources for r in rows if r["source"] == s and r["effect"] == effect]
            if cells:
                print(f"  {effect:<34}" + "   ".join(f"{s}: {c}" for s, c in zip(sources, cells)))
        diffs = [r for r in difference_rows if r["model"] == model and r["effect"] in shown
                 and r["comparison"].endswith(" - frozen") and ":text" in r["comparison"]]
        for r in diffs:
            flag = "*" if r["excludes_zero"] else " "
            print(f"  {flag} {r['comparison']:<18} {r['effect']:<34} {r['estimate']:+.3f} "
                  f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")
    print(f"\n* = {pct}% CI excludes 0.   Wrote {args.output}/effects_ci.csv, "
          "differences_ci.csv, clean_ci.csv")


if __name__ == "__main__":
    main()