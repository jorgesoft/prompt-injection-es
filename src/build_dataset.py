"""Merge translated + native seed Spanish data, dedupe, and split into train/val/test."""
import json
import re
from pathlib import Path

from sklearn.model_selection import train_test_split

SRC_DIR = Path(__file__).resolve().parent
DATA_DIR = SRC_DIR.parent / "data"

TRANSLATED_PATH = DATA_DIR / "01_translated_es.jsonl"
SEED_PATH = SRC_DIR / "seed_examples_es.jsonl"

TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"
TEST_PATH = DATA_DIR / "test.jsonl"


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def load_jsonl(path: Path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    rows = []
    if TRANSLATED_PATH.exists():
        rows.extend(load_jsonl(TRANSLATED_PATH))
    rows.extend(load_jsonl(SEED_PATH))

    seen = set()
    deduped = []
    for row in rows:
        key = normalize(row["text"])
        if key in seen or not key:
            continue
        seen.add(key)
        deduped.append({"text": row["text"], "label": int(row["label"]), "source": row["source"]})

    print(f"{len(rows)} rows total, {len(deduped)} after dedup")

    labels = [r["label"] for r in deduped]
    train, rest = train_test_split(
        deduped, test_size=0.30, random_state=42, stratify=labels
    )
    rest_labels = [r["label"] for r in rest]
    val, test = train_test_split(
        rest, test_size=0.50, random_state=42, stratify=rest_labels
    )

    write_jsonl(TRAIN_PATH, train)
    write_jsonl(VAL_PATH, val)
    write_jsonl(TEST_PATH, test)

    print(f"train={len(train)} val={len(val)} test={len(test)}")


if __name__ == "__main__":
    main()
