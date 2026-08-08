"""CLI: classify a piece of text as benign/injection with a probability.

Usage:
    python src/predict.py "texto a analizar"
"""
import json
import sys
from pathlib import Path

import joblib
from sentence_transformers import SentenceTransformer

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "classifier_es.joblib"

LABELS = {0: "benign", 1: "injection"}


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python src/predict.py \"texto a analizar\"")
    text = sys.argv[1]

    if not MODEL_PATH.exists():
        raise SystemExit(f"Missing {MODEL_PATH}. Run train_classifier.py first.")

    bundle = joblib.load(MODEL_PATH)
    clf = bundle["classifier"]
    embed_model = SentenceTransformer(bundle["embed_model_name"])

    embedding = embed_model.encode([f"query: {text}"], normalize_embeddings=True)
    proba = clf.predict_proba(embedding)[0]
    injection_probability = float(proba[1])
    label = LABELS[int(injection_probability >= 0.5)]

    print(json.dumps(
        {"text": text, "label": label, "injection_probability": injection_probability},
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
