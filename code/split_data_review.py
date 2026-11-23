import json
import random
import shutil
from pathlib import Path

MY_NAME = "Xinxin"

root = Path(__file__).resolve().parents[1]
data_dir = root / "data/processed/fruit_691"
output_dir = root / "data/review_by_person" / MY_NAME

reviewers = ["Ruoyu", "Yitong", "Yumeng", "Xinxin"]
quotas = {
    "main": [147, 147, 146, 146],
    "generic_fruit": [14, 14, 14, 13],
    "other_fruit": [7, 7, 8, 8],
    "similar_scene": [5, 5, 5, 5],
}

assert MY_NAME in reviewers, f"Name must be one of: {reviewers}"

data = json.loads((data_dir / "labels.json").read_text(encoding="utf-8"))
records = data["records"]
classes = data["class_order"]

assert len(records) == 691
assert len({record["key"] for record in records}) == 691
assert {record["group"] for record in records} == set(quotas)

rng = random.Random(42)
assignments = {name: [] for name in reviewers}

for group, counts in quotas.items():
    pool = sorted(
        [record for record in records if record["group"] == group],
        key=lambda record: record["key"],
    )

    assert len(pool) == sum(counts)
    rng.shuffle(pool)

    start = 0
    for name, count in zip(reviewers, counts):
        assignments[name].extend(pool[start:start + count])
        start += count

assigned_keys = [
    record["key"]
    for tasks in assignments.values()
    for record in tasks
]

assert len(assigned_keys) == len(set(assigned_keys)) == 691
assert set(assigned_keys) == {record["key"] for record in records}

tasks = assignments[MY_NAME]

if output_dir.exists():
    raise FileExistsError(f"Output folder already exists: {output_dir}")

for record in tasks:
    source = data_dir / record["image_path"]
    if not source.is_file():
        raise FileNotFoundError(source)

image_dir = output_dir / "images"
image_dir.mkdir(parents=True)

review_records = []

for record in tasks:
    source = data_dir / record["image_path"]
    filename = record["key"].replace(":", "_") + source.suffix

    shutil.copy2(source, image_dir / filename)

    review_records.append({
        "key": record["key"],
        "group": record["group"],
        "image_path": f"images/{filename}",
        "original_image_path": record["image_path"],
        "reviewed_labels": {fruit: None for fruit in classes},
        "review_status": "pending",
        "notes": "",
    })

(output_dir / "review.json").write_text(
    json.dumps(
        {
            "reviewer": MY_NAME,
            "class_order": classes,
            "records": review_records,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print(f"{MY_NAME}: copied {len(tasks)} images")
print(f"Output folder: {output_dir}")