"""Embed train/val/test splits with multilingual-e5-base and train a logistic regression head."""
import json
from pathlib import Path

import joblib
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

EMBED_MODEL_NAME = "intfloat/multilingual-e5-base"


def load_jsonl(path: Path):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            texts.append(row["text"])
            labels.append(int(row["label"]))
    return texts, labels


def embed(model: SentenceTransformer, texts):
    prefixed = [f"query: {t}" for t in texts]
    return model.encode(prefixed, show_progress_bar=True, normalize_embeddings=True)


def main():
    train_texts, train_labels = load_jsonl(DATA_DIR / "train.jsonl")
    val_texts, val_labels = load_jsonl(DATA_DIR / "val.jsonl")
    test_texts, test_labels = load_jsonl(DATA_DIR / "test.jsonl")

    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    print("Embedding splits...")
    X_train = embed(embed_model, train_texts)
    X_val = embed(embed_model, val_texts)
    X_test = embed(embed_model, test_texts)

    print("Training logistic regression...")
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(X_train, train_labels)

    print("\n=== Validation ===")
    val_pred = clf.predict(X_val)
    val_report = classification_report(val_labels, val_pred, target_names=["benign", "injection"])
    print(val_report)
    print(confusion_matrix(val_labels, val_pred))

    print("\n=== Test ===")
    test_pred = clf.predict(X_test)
    test_report = classification_report(test_labels, test_pred, target_names=["benign", "injection"])
    print(test_report)
    print(confusion_matrix(test_labels, test_pred))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "classifier_es.joblib"
    joblib.dump({"classifier": clf, "embed_model_name": EMBED_MODEL_NAME}, out_path)
    print(f"\nSaved classifier to {out_path}")

    metrics_path = MODELS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_train": len(train_texts),
                "n_val": len(val_texts),
                "n_test": len(test_texts),
                "val_report": val_report,
                "test_report": test_report,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
