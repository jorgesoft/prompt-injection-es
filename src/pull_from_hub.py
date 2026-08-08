"""Download the dataset and classifier from the private Hugging Face Hub repos, for reproducing on another machine."""
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()

HF_TOKEN = os.environ["HF_TOKEN"]
HF_USERNAME = os.environ["HF_USERNAME"]

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

DATASET_REPO = f"{HF_USERNAME}/prompt-injection-es"
MODEL_REPO = f"{HF_USERNAME}/prompt-injection-es-classifier"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train.jsonl", "val.jsonl", "test.jsonl"):
        path = hf_hub_download(
            repo_id=DATASET_REPO, filename=split, repo_type="dataset", token=HF_TOKEN
        )
        (DATA_DIR / split).write_bytes(Path(path).read_bytes())
        print(f"Downloaded {split}")

    model_path = hf_hub_download(
        repo_id=MODEL_REPO, filename="classifier_es.joblib", repo_type="model", token=HF_TOKEN
    )
    (MODELS_DIR / "classifier_es.joblib").write_bytes(Path(model_path).read_bytes())
    print("Downloaded classifier_es.joblib")


if __name__ == "__main__":
    main()
