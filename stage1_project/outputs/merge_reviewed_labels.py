#!/usr/bin/env python3
"""Merge the four fruit reviews and apply the team's duplicate-label decisions."""

import argparse
import json
import os
import tempfile
from pathlib import Path

REVIEW_FILES = {
    "Ruoyu": "Ruoyu_labels_resolved.json",
    "Xinxin": "Xinxin_uncertain_replaced.json",
    "Yitong": "Yitong.json",
    "Yumeng": "review.json",
}
CONFIRMED_PEAR_IDS = {"test:392", "test:18", "test:339", "test:324", "test:319"}
DUPLICATE_DECISIONS = {
    ("test:1", "train:2689"): {"apple"},
    ("train:19", "train:2619"): {"lemon"},
    ("train:693", "train:759"): {"apple", "lemon"},
    ("test:325", "train:2679"): set(),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def merge_labels(project):
    source = read_json(project / "data/processed/fruit_691/labels.json")
    classes = source["class_order"]
    originals = {row["key"]: row["targets"] for row in source["records"]}
    if len(originals) != len(source["records"]):
        raise ValueError("Duplicate image IDs in original labels")
    reviews = {}
    for reviewer, filename in REVIEW_FILES.items():
        review = read_json(project / "stage1_project/docs/reviews" / filename)
        if review["class_order"] != classes:
            raise ValueError(f"Incompatible class order: {filename}")
        if reviewer != "Ruoyu" and review.get("reviewer") != reviewer:
            raise ValueError(f"Unexpected reviewer: {filename}")
        for row in review["records"]:
            key = row["key"]
            if reviewer == "Ruoyu" and row.get("reviewed_by") != reviewer:
                continue
            if key not in originals or key in reviews:
                raise ValueError(f"Unknown or repeated review key: {key}")
            values = row["targets"] if reviewer == "Ruoyu" else [
                row["reviewed_labels"][fruit] for fruit in classes
            ]
            if len(values) != len(classes) or any(type(v) is not int or v not in (0, 1) for v in values):
                raise ValueError(f"Expected binary review labels for {key}")
            reviews[key] = (reviewer, values)
    if originals.keys() != reviews.keys():
        raise ValueError(f"Missing reviews: {sorted(originals.keys() - reviews.keys())}")

    if not CONFIRMED_PEAR_IDS <= originals.keys():
        raise ValueError("Missing image from the confirmed pear corrections")

    decisions = {}
    for keys, positives in DUPLICATE_DECISIONS.items():
        if not positives <= set(classes):
            raise ValueError(f"Unknown fruit in decision: {positives}")
        for key in keys:
            if key not in originals or key in decisions:
                raise ValueError(f"Unknown or repeated decision key: {key}")
            decisions[key] = [int(fruit in positives) for fruit in classes]

    records = []
    for row in source["records"]:
        key = row["key"]
        reviewer, reviewed = reviews[key]
        if key in CONFIRMED_PEAR_IDS:
            reviewed = reviewed.copy()
            reviewed[classes.index("pear")] = 1
        final = decisions.get(key, reviewed)
        records.append({
            **row,
            "original_targets": row["targets"],
            "reviewed_by": reviewer,
            "reviewed_labels": dict(zip(classes, reviewed, strict=True)),
            "labels": [fruit for fruit, value in zip(classes, final, strict=True) if value],
            "targets": final,
        })
    return {**source, "records": records}, len(set(decisions) | CONFIRMED_PEAR_IDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve()
    dataset = project / "data/processed/fruit_691"
    output = (args.output or dataset / "labels_reviewed.json").resolve()
    inputs = [dataset / "labels.json", *(project / "stage1_project/docs/reviews" / f for f in REVIEW_FILES.values())]
    if output in {path.resolve() for path in inputs}:
        parser.error("Output must be separate from the source and review JSON files")
    data, override_count = merge_labels(project)
    with tempfile.NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Wrote {len(data['records'])} records with {override_count} team decisions to {output}")


if __name__ == "__main__":
    main()
