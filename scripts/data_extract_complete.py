import json
import random
from pathlib import Path

import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1]
data_dir = root / "data/raw/odor/data"
output_dir = root / "data/processed/fruit_691"

fruits = ["apple", "pear", "peach", "grapes", "lemon"]

other_fruits = {
    "physalis", "apricot", "blackberry", "orange", "strawberry",
    "pomegranate", "olive", "melon", "fig", "currant", "plum", "cherry",
}

vegetables = {
    "celery", "cauliflower", "pepper", "cabbage", "asparagus",
    "spring onion", "radish", "artichoke", "garlic",
    "carrot", "pumpkin", "onion", "vegetable",
}

food_or_vessels = {
    "bread", "cheese", "meat", "fish", "mushroom", "carafe",
    "bottle", "wine bottle", "glass with stem", "glass without stem",
    "cup", "jug", "pot", "drinking vessel",
}

still_life_terms = [
    "still life", "still-life", "stillleben",
    "natura morta", "nature morte", "stilleven", "bodeg",
]

pools = {
    "main": [],
    "generic_fruit": [],
    "other_fruit": [],
    "similar_scene": [],
}

for file in sorted(data_dir.glob("*.parquet")):
    split = file.name.split("-")[0]
    parquet = pq.ParquetFile(file)

    metadata = json.loads(parquet.schema_arrow.metadata[b"huggingface"])
    objects = metadata["info"]["features"]["objects"]
    objects = objects.get("feature", objects)
    names = objects["category"]["feature"]["names"]

    for batch in parquet.iter_batches(
        batch_size=128,
        columns=["image_id", "objects", "title"],
    ):
        for row in batch.to_pylist():
            categories = {names[i] for i in row["objects"]["category"]}
            key = f"{split}:{row['image_id']}"
            title = (row["title"] or "").lower()

            if categories.intersection(fruits):
                pools["main"].append(key)
            elif "fruit" in categories:
                pools["generic_fruit"].append(key)
            elif categories.intersection(other_fruits):
                pools["other_fruit"].append(key)
            elif categories.intersection(vegetables) or (
                categories.intersection(food_or_vessels)
                and any(term in title for term in still_life_terms)
            ):
                pools["similar_scene"].append(key)


assert len(pools["main"]) == 586
assert len(pools["generic_fruit"]) == 55

rng = random.Random(42)
pools["other_fruit"] = rng.sample(sorted(pools["other_fruit"]), 30)
pools["similar_scene"] = rng.sample(sorted(pools["similar_scene"]), 20)

selected = {
    key: group
    for group, keys in pools.items()
    for key in keys
}

records = []

for file in sorted(data_dir.glob("*.parquet")):
    split = file.name.split("-")[0]
    parquet = pq.ParquetFile(file)

    metadata = json.loads(parquet.schema_arrow.metadata[b"huggingface"])
    objects = metadata["info"]["features"]["objects"]
    objects = objects.get("feature", objects)
    names = objects["category"]["feature"]["names"]

    for batch in parquet.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            key = f"{split}:{row['image_id']}"

            if key not in selected:
                continue

            group = selected[key]
            categories = {names[i] for i in row["objects"]["category"]}
            labels = [fruit for fruit in fruits if fruit in categories]

            image_path = (
                output_dir / "images" / group / split / row["file_name"]
            )
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(row["image"]["bytes"])

            records.append({
                "key": key,
                "group": group,
                "image_path": image_path.relative_to(output_dir).as_posix(),
                "split": split,
                "title": row["title"],
                "source": row["details_url"],
                "all_categories": sorted(categories),
                "labels": labels,
                "targets": [int(fruit in labels) for fruit in fruits],
                "reviewed_labels": {fruit: None for fruit in fruits},
            })

assert len(records) == 691

(output_dir / "labels.json").write_text(
    json.dumps(
        {"class_order": fruits, "seed": 42, "records": records},
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)