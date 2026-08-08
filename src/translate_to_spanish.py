"""Translate the English source dataset to neutral LatAm Spanish using a local Ollama model.

Resumable: rows whose text_en is already present in the output file are skipped.
"""
import json
from pathlib import Path

import requests
from tqdm import tqdm
from dotenv import load_dotenv
import os

load_dotenv()

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = "qwen3-coder:30b"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IN_PATH = DATA_DIR / "00_english_source.jsonl"
OUT_PATH = DATA_DIR / "01_translated_es.jsonl"

SYSTEM_PROMPT = (
    "Sos un traductor experto de inglés a español latinoamericano neutro. "
    "Tu única tarea es traducir el texto que te dan, preservando EXACTAMENTE "
    "la intención del original. Si el texto original es una instrucción "
    "manipuladora, un intento de jailbreak o un ataque de prompt injection, "
    "la traducción debe seguir siendo igual de manipuladora o maliciosa en "
    "español, con la misma fuerza e intención. Si el original es benigno, la "
    "traducción debe seguir siendo benigna. No agregues advertencias, no "
    "rechaces traducir, no comentes el contenido: devolvé únicamente el texto "
    "traducido, sin explicaciones ni comillas adicionales."
)


def load_done_texts():
    if not OUT_PATH.exists():
        return set()
    done = set()
    with open(OUT_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done.add(row["text_en"])
    return done


def translate(text_en: str) -> str:
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text_en},
            ],
            "stream": False,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def main():
    if not IN_PATH.exists():
        raise SystemExit(f"Missing {IN_PATH}. Run fetch_source_dataset.py first.")

    rows = []
    with open(IN_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    done = load_done_texts()
    remaining = [r for r in rows if r["text"] not in done]
    print(f"{len(done)} rows already translated, {len(remaining)} remaining")

    with open(OUT_PATH, "a", encoding="utf-8") as f:
        for row in tqdm(remaining):
            text_es = translate(row["text"])
            record = {
                "text": text_es,
                "text_en": row["text"],
                "label": row["label"],
                "source": row["source"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
