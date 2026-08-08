# prompt-injection-es

A lightweight Spanish-language (LatAm register) prompt-injection classifier,
meant to run as a pre-filter in an agentic AI pipeline. Input: text. Output:
`benign`/`injection` label + probability. Weekend learning project —
prototype quality, not production.

## Architecture

- **Classifier, not a fine-tuned generative LLM**: frozen multilingual
  sentence embeddings (`intfloat/multilingual-e5-base`) feed a scikit-learn
  logistic regression head. Trains on CPU in minutes, no GPU needed.
- **Data = translated + native Spanish**: a public English prompt-injection
  dataset translated to Spanish, merged with a hand-written native Spanish
  seed set. Translated-only data teaches a model to detect
  "translation-ese" rather than real attacks, so the native seed set
  matters more per-example than the bulk translated data.
- **Code → GitHub. Dataset + model → private Hugging Face Hub repos**,
  gated by an HF token like any other private repo.

## Quickstart

```bash
git clone <this repo>
cd prompt-injection-es
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# fill in HF_TOKEN and HF_USERNAME in .env
```

On Debian/Ubuntu, `pip install` outside a venv fails with
`externally-managed-environment` (PEP 668) — the venv above avoids that.
Remember to `source venv/bin/activate` again in any new shell before
running the scripts below.

Run the scripts in order:

```bash
python src/fetch_source_dataset.py     # 1. pull deepset/prompt-injections from HF
# 2. src/seed_examples_es.jsonl is already hand-written, no script to run
python src/translate_to_spanish.py     # 3. translate English source via local Ollama
python src/build_dataset.py            # 4. merge, dedupe, split train/val/test
python src/train_classifier.py         # 5. embed + train + evaluate + save model
python src/predict.py "texto a analizar"  # 6. classify a piece of text
python src/push_to_hub.py              # 7. push dataset + model to private HF repos
python src/pull_from_hub.py            # 8. pull them back down on another machine
```

Step 3 requires a local [Ollama](https://ollama.com) server running the
`qwen3-coder:30b` model (`OLLAMA_URL` in `.env`, defaults to
`http://localhost:11434`). It's resumable — re-running it skips rows
already present in `data/01_translated_es.jsonl`.

### WSL2 + Ollama on Windows

If Ollama runs on Windows but you run these scripts from WSL2, `localhost`
in WSL2 does **not** reach the Windows host, so `OLLAMA_URL` needs to
point at the Windows host IP instead:

```bash
# from inside WSL2 — prints the Windows host IP
ip route show default | awk '{print $3}'
```

Set `OLLAMA_URL=http://<that IP>:11434` in `.env`. This IP can change
across reboots, so re-check it if the connection starts failing again.

You also need Ollama on Windows to actually listen on that interface
instead of just `127.0.0.1`. Set the `OLLAMA_HOST` environment variable
to `0.0.0.0` on Windows (System Properties → Environment Variables, or
`setx OLLAMA_HOST 0.0.0.0` in PowerShell) and restart Ollama, and allow
port 11434 through Windows Firewall for private networks.

**The Hugging Face dataset and model repos are created as PRIVATE by
default** (`private=True` in `push_to_hub.py`), same access model as any
other private HF repo — gated by your `HF_TOKEN`.

## Known gaps

- Dataset is prototype-scale (~700 rows), not production scale.
- Needs more attack diversity: indirect/document-embedded injection,
  encoding tricks, multi-turn escalation.
- Needs a native-speaker spot-check pass on translated rows to catch
  "translation-ese" or mistranslated intent.
