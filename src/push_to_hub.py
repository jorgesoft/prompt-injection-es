"""Push the dataset splits and trained classifier to private Hugging Face Hub repos."""
import json
import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from huggingface_hub import HfApi, create_repo

load_dotenv()

HF_TOKEN = os.environ["HF_TOKEN"]
HF_USERNAME = os.environ["HF_USERNAME"]

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

DATASET_REPO = f"{HF_USERNAME}/prompt-injection-es"
MODEL_REPO = f"{HF_USERNAME}/prompt-injection-es-classifier"


def build_model_card() -> str:
    bundle = joblib.load(MODELS_DIR / "classifier_es.joblib")
    embed_model_name = bundle["embed_model_name"]

    metrics_path = MODELS_DIR / "metrics.json"
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

    return f"""---
license: other
---

# prompt-injection-es-classifier

Spanish (LatAm register) prompt-injection detector: a frozen multilingual
sentence embedding model plus a logistic regression head.

## Architecture

- Embeddings: `{embed_model_name}` (frozen, no fine-tuning)
- Head: scikit-learn `LogisticRegression(class_weight="balanced")`
- Trains on CPU in minutes, no GPU required

## Training data

- Train: {metrics['n_train']} rows
- Validation: {metrics['n_val']} rows
- Test: {metrics['n_test']} rows

Data mix: `deepset/prompt-injections` translated to Spanish + a hand-written
native Spanish seed set (see `{DATASET_REPO}`).

## Validation metrics

```
{metrics['val_report']}
```

## Test metrics

```
{metrics['test_report']}
```

## Usage

Load with `joblib.load(...)`, which returns a dict with keys `classifier`
and `embed_model_name`. Embed inputs with `sentence-transformers` using the
`"query: "` prefix (e5 convention), then call `classifier.predict_proba`.

## Known gaps

Prototype-scale dataset (~700 rows), needs more attack diversity (indirect /
document-embedded injection, encoding tricks, multi-turn escalation), and a
native-speaker spot-check pass on translated rows.
"""


def main():
    api = HfApi(token=HF_TOKEN)

    create_repo(DATASET_REPO, repo_type="dataset", private=True, token=HF_TOKEN, exist_ok=True)
    for split in ("train.jsonl", "val.jsonl", "test.jsonl"):
        api.upload_file(
            path_or_fileobj=str(DATA_DIR / split),
            path_in_repo=split,
            repo_id=DATASET_REPO,
            repo_type="dataset",
        )
        print(f"Uploaded {split} -> {DATASET_REPO}")

    create_repo(MODEL_REPO, repo_type="model", private=True, token=HF_TOKEN, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(MODELS_DIR / "classifier_es.joblib"),
        path_in_repo="classifier_es.joblib",
        repo_id=MODEL_REPO,
        repo_type="model",
    )
    print(f"Uploaded classifier_es.joblib -> {MODEL_REPO}")

    card = build_model_card()
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=MODEL_REPO,
        repo_type="model",
    )
    print(f"Uploaded model card -> {MODEL_REPO}")


if __name__ == "__main__":
    main()
