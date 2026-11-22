from pathlib import Path
from huggingface_hub import snapshot_download

data_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "odor"

snapshot_download(
    repo_id="biglam/odor-olfactory-artwork-detection",
    repo_type="dataset",
    local_dir=str(data_dir),
    allow_patterns=["README.md", "data/*.parquet"],
)
