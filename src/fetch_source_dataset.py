"""Download the public deepset/prompt-injections dataset and save it as jsonl."""
import json
from pathlib import Path

from datasets import load_dataset

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "00_english_source.jsonl"


def main():
    ds = load_dataset("deepset/prompt-injections")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for split in ds:
            for row in ds[split]:
                record = {
                    "text": row["text"],
                    "label": int(row["label"]),
                    "source": "deepset",
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                n += 1

    print(f"Wrote {n} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
