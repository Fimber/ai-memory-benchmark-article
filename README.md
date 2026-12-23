# Agent memory audit

This repo reruns the conversation from the article "AI agent memory: 4 long-term approaches compared in code" and checks what each store hands back after Ada moves from Pro to Enterprise.

The four approaches are:

1. Full history replay
2. A keyed LangGraph `SqliteStore`
3. Mem0 open source
4. Graphiti on FalkorDB Lite

Extraction does not call a paid model. A local OpenAI-compatible server returns fixed facts, and embeddings come from spaCy `en_core_web_md` word vectors. You can rerun the audit without an API key.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_md
python run_audit.py
```

The script writes `data/report.json`.

## What the audit checks

- Which plan each store returns for "now" and for September
- How many tokens each approach adds to the prompt
- Whether Bola's Starter plan stays out of Ada's results
- What remains after deleting Ada
- What Graphiti does when the model misses a contradiction or returns no dates

## Complete setup the article snippets leave out

The article's call sites match the pinned libraries. A few required setup lines are missing from the published snippets:

- `SqliteStore` lives in `langgraph-checkpoint-sqlite`. Call `store.setup()` before the first `put`.
- Mem0 `search()` and `get_all()` need `filters={"user_id": ...}`. The open-source `add()` rejects `timestamp`.
- Graphiti 1.0.1 needs a graph driver, an `LLMRuntime`, an embedder, and `build_indices_and_constraints()` before `add_episode`.
- `true_on()` needs timezone-aware datetimes on both the edges and the day you pass in.

`FINDINGS.md` records which article claims reproduced and which numbers moved.
