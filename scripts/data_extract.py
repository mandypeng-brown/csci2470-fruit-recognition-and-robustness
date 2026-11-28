import json
from pathlib import Path

import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1]
data_dir = root / "data/raw/odor/data"
output_dir = root / "data/processed/fruit_586"
fruits = ["apple", "pear", "peach", "grapes", "lemon"]
records = []

for file in sorted(data_dir.glob("*.parquet")):
    split = file.name.split("-")[0]
    parquet = pq.ParquetFile(file)

    metadata = json.loads(parquet.schema_arrow.metadata[b"huggingface"])
    objects = metadata["info"]["features"]["objects"]
    objects = objects.get("feature", objects)
    names = objects["category"]["feature"]["names"]

    image_dir = output_dir / "images" / split
    image_dir.mkdir(parents=True, exist_ok=True)

    for batch in parquet.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            categories = [names[i] for i in row["objects"]["category"]]
            labels = [fruit for fruit in fruits if fruit in categories]

            if not labels:
                continue

            image_path = image_dir / row["file_name"]
            image_path.write_bytes(row["image"]["bytes"])

            records.append({
                "key": f"{split}:{row['image_id']}",
                "image_path": image_path.relative_to(output_dir).as_posix(),
                "split": split,
                "labels": labels,
                "targets": [int(fruit in labels) for fruit in fruits],
            })

manifest = {"class_order": fruits, "records": records}
(output_dir / "labels.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8",
)