"""OpenAI-compatible local server that returns the article's fixed answers.

Chat extraction never calls a real model. Embeddings are spaCy en_core_web_md
word vectors, as the article describes.
"""

from __future__ import annotations

import ast
import json
import re
import threading
import time
from typing import Any

import numpy as np
import spacy
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from sessions import SESSION_FACTS
from tokens import count_message_tokens, count_tokens

NLP = spacy.load("en_core_web_md")
EMBEDDING_DIM = int(NLP.vocab.vectors_length or 300)

app = FastAPI()
STATE: dict[str, Any] = {
    "mode": "normal",  # normal | miss_contradiction | undated
    "calls": [],
}


def reset_state(mode: str = "normal") -> None:
    STATE["mode"] = mode
    STATE["calls"] = []


def recorded_calls() -> list[dict]:
    return list(STATE["calls"])


def embed_text(text: str) -> list[float]:
    doc = NLP(text or "")
    vector = doc.vector
    if vector is None or not np.any(vector):
        return [0.0] * EMBEDDING_DIM
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        return [0.0] * EMBEDDING_DIM
    return (vector / norm).astype(float).tolist()


def _joined_prompt(messages: list[dict]) -> str:
    parts = []
    for message in messages:
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        parts.append(str(content))
    return "\n".join(parts)


def _schema_name(response_format: dict | None) -> str:
    if not response_format:
        return ""
    if response_format.get("type") == "json_schema":
        schema = response_format.get("json_schema") or {}
        return str(schema.get("name") or "")
    return str(response_format.get("type") or "")


def _detect_session(prompt: str) -> tuple[str, str] | None:
    lowered = prompt.lower()
    if "starter plan" in lowered:
        return ("bola", "2026-10-05")
    if "moved to the enterprise plan" in lowered or "enterprise plan this morning" in lowered:
        return ("ada", "2026-10-19")
    if "node.js 22" in lowered or "exit code 137" in lowered:
        return ("ada", "2026-09-28")
    if "pro plan" in lowered and "eu-west" in lowered:
        return ("ada", "2026-09-07")
    if "hello, my team is on the starter plan" in lowered:
        return ("bola", "2026-10-05")
    return None


def _facts_for_prompt(prompt: str) -> dict:
    key = _detect_session(prompt)
    if key and key in SESSION_FACTS:
        return SESSION_FACTS[key]
    return {"profile": {}, "memories": [], "entities": [], "edges": []}


def _extract_json_block(prompt: str, tag: str) -> Any:
    pattern = rf"<{re.escape(tag)}>\s*(.*?)\s*</{re.escape(tag)}>"
    match = re.search(pattern, prompt, flags=re.S | re.I)
    if not match:
        return None
    raw = match.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return raw


def _reference_time(prompt: str) -> str | None:
    match = re.search(
        r"<REFERENCE_TIME>\s*([0-9T:\-+.Z]+)",
        prompt,
        flags=re.I,
    )
    if match:
        return match.group(1).strip()
    match = re.search(
        r"<REFERENCE TIME>\s*([0-9T:\-+.Z]+)",
        prompt,
        flags=re.I,
    )
    if match:
        return match.group(1).strip()
    match = re.search(r"2026-\d{2}-\d{2}T[0-9:.+\-Z]+", prompt)
    if match:
        return match.group(0)
    return None


def _iso_z(value: str | None) -> str | None:
    if not value:
        return None
    value = value.replace("+00:00", "Z")
    if value.endswith("Z"):
        return value
    if "T" in value:
        return value + "Z" if not value.endswith("Z") else value
    return f"{value}T00:00:00Z"


def _profile_update(prompt: str) -> dict:
    facts = _facts_for_prompt(prompt)
    profile = {"plan": None, "region": None, "contact": None, "runtime": None}
    profile.update(facts.get("profile") or {})
    return profile


def _mem0_memory(prompt: str) -> dict:
    facts = _facts_for_prompt(prompt)
    memories = []
    for index, text in enumerate(facts.get("memories") or []):
        memories.append({"id": str(index), "text": text, "attributed_to": "user"})
    return {"memory": memories}


def _entities_from_prompt(prompt: str) -> list[dict]:
    facts = _facts_for_prompt(prompt)
    names = list(facts.get("entities") or [])
    if not names:
        # Node extraction may run on a later prompt that still contains the episode.
        detected = _detect_session(prompt)
        if detected:
            names = list(SESSION_FACTS[detected]["entities"])
    return [
        {"name": name, "entity_type_id": 0, "episode_indices": [0]}
        for name in names
    ]


def _edges_from_prompt(prompt: str) -> list[dict]:
    facts = _facts_for_prompt(prompt)
    edges = []
    stamp = None if STATE["mode"] == "undated" else _iso_z(_reference_time(prompt))
    for source, target, relation, fact in facts.get("edges") or []:
        edge = {
            "source_entity_name": source,
            "target_entity_name": target,
            "relation_type": relation,
            "fact": fact,
            "episode_indices": [0],
        }
        # Leave dates off the edge so Graphiti asks the timestamp prompt.
        # The undated mistake mode also returns nulls from that prompt.
        edge["valid_at"] = None
        edge["invalid_at"] = None
        edges.append(edge)
    return edges


def _node_resolutions(prompt: str) -> dict:
    extracted = _extract_json_block(prompt, "ENTITIES") or []
    existing = _extract_json_block(prompt, "EXISTING ENTITIES") or []
    if not isinstance(extracted, list):
        extracted = []
    if not isinstance(existing, list):
        existing = []
    existing_by_name = {}
    for item in existing:
        if isinstance(item, dict):
            existing_by_name[str(item.get("name", "")).lower()] = item.get("candidate_id", -1)
    resolutions = []
    for item in extracted:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        entity_id = int(item.get("id", len(resolutions)))
        duplicate = existing_by_name.get(name.lower(), -1)
        resolutions.append(
            {
                "id": entity_id,
                "name": name,
                "duplicate_candidate_id": duplicate if duplicate is not None else -1,
            }
        )
    return {"entity_resolutions": resolutions}


def _edge_duplicate(prompt: str) -> dict:
    existing = _extract_json_block(prompt, "EXISTING FACTS") or []
    candidates = _extract_json_block(prompt, "FACT INVALIDATION CANDIDATES") or []
    new_fact = _extract_json_block(prompt, "NEW FACT")
    if isinstance(new_fact, dict):
        new_text = str(new_fact.get("fact") or new_fact)
    else:
        new_text = str(new_fact or "")
    duplicate_facts: list[int] = []
    contradicted: list[int] = []
    rows = []
    if isinstance(existing, list):
        rows.extend(existing)
    if isinstance(candidates, list):
        rows.extend(candidates)
    new_lower = new_text.lower()
    for row in rows:
        if not isinstance(row, dict):
            continue
        idx = int(row.get("idx", -1))
        fact = str(row.get("fact") or "").lower()
        if fact and fact == new_lower and idx < len(existing if isinstance(existing, list) else []):
            duplicate_facts.append(idx)
        plans = ("pro plan", "enterprise plan", "starter plan")
        new_plan = next((plan for plan in plans if plan in new_lower), None)
        old_plan = next((plan for plan in plans if plan in fact), None)
        if (
            STATE["mode"] != "miss_contradiction"
            and new_plan
            and old_plan
            and new_plan != old_plan
        ):
            contradicted.append(idx)
    return {"duplicate_facts": duplicate_facts, "contradicted_facts": contradicted}


def _timestamps(prompt: str) -> dict:
    if STATE["mode"] == "undated":
        return {"valid_at": None, "invalid_at": None}
    stamp = _iso_z(_reference_time(prompt))
    return {"valid_at": stamp, "invalid_at": None}


def _timestamps_batch(prompt: str) -> dict:
    facts = _extract_json_block(prompt, "FACTS") or []
    if not isinstance(facts, list):
        facts = []
    stamps = []
    for item in facts:
        ref = None
        if isinstance(item, dict):
            ref = item.get("reference_time") or item.get("ref_time")
        stamps.append(_timestamps(f"<REFERENCE TIME>\n{ref or _reference_time(prompt) or ''}\n"))
    if not stamps:
        stamps = [_timestamps(prompt)]
    return {"timestamps": stamps}


def _summaries(prompt: str) -> dict:
    entities = _extract_json_block(prompt, "ENTITIES") or []
    summaries = []
    if isinstance(entities, list):
        for item in entities:
            if isinstance(item, dict):
                name = str(item.get("name") or "entity")
                summaries.append({"name": name, "summary": f"{name} appears in the support chat."})
    return {"summaries": summaries}


def answer_chat(messages: list[dict], response_format: dict | None) -> str:
    prompt = _joined_prompt(messages)
    schema = _schema_name(response_format)
    prompt_lower = prompt.lower()

    if schema == "ProfileUpdate" or "fill in whatever the customer mentioned" in prompt_lower:
        return json.dumps(_profile_update(prompt))
    if "memory extractor" in prompt_lower or (
        response_format and response_format.get("type") == "json_object" and "new messages" in prompt_lower
    ):
        return json.dumps(_mem0_memory(prompt))
    if schema in {"ExtractedEntities"} or "entity extraction specialist" in prompt_lower:
        return json.dumps({"extracted_entities": _entities_from_prompt(prompt)})
    if schema in {"ExtractedEdges"} or "expert fact extractor" in prompt_lower:
        return json.dumps({"edges": _edges_from_prompt(prompt)})
    if schema == "CombinedExtraction":
        return json.dumps(
            {
                "extracted_entities": [
                    {"name": item["name"], "entity_type_id": 0}
                    for item in _entities_from_prompt(prompt)
                ],
                "edges": [
                    {
                        "source_entity_name": edge["source_entity_name"],
                        "target_entity_name": edge["target_entity_name"],
                        "relation_type": edge["relation_type"],
                        "fact": edge["fact"],
                        "episode_indices": [0],
                    }
                    for edge in _edges_from_prompt(prompt)
                ],
            }
        )
    if schema == "NodeResolutions" or "entity deduplication assistant" in prompt_lower:
        return json.dumps(_node_resolutions(prompt))
    if schema == "EdgeDuplicate" or "fact deduplication assistant" in prompt_lower:
        return json.dumps(_edge_duplicate(prompt))
    if schema == "EdgeTimestamps" or (
        "extract temporal bounds" in prompt_lower and "list of facts" not in prompt_lower
    ):
        return json.dumps(_timestamps(prompt))
    if schema == "BatchEdgeTimestamps" or "list of facts" in prompt_lower:
        return json.dumps(_timestamps_batch(prompt))
    if schema == "SummarizedEntities" or "generates concise entity summaries" in prompt_lower:
        return json.dumps(_summaries(prompt))
    if schema == "Summary":
        return json.dumps({"summary": "Support chat facts for this entity."})
    if schema == "SummaryDescription":
        return json.dumps({"description": "Support chat facts for this entity."})
    if schema == "SagaSummary":
        return json.dumps({"summary": "Support chat saga."})
    if "attribute extraction specialist" in prompt_lower:
        return json.dumps({})
    # Last resort: empty structured object so a missed schema is obvious in logs.
    return json.dumps({})


@app.get("/health")
def health():
    return {"ok": True, "mode": STATE["mode"], "calls": len(STATE["calls"])}


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    body = await request.json()
    raw = body.get("input", "")
    texts = raw if isinstance(raw, list) else [raw]
    data = []
    for index, text in enumerate(texts):
        if not isinstance(text, str):
            text = str(text)
        data.append(
            {
                "object": "embedding",
                "index": index,
                "embedding": embed_text(text),
            }
        )
    prompt_tokens = sum(count_tokens(str(text)) for text in texts)
    STATE["calls"].append(
        {
            "kind": "embedding",
            "prompt_tokens": prompt_tokens,
            "inputs": len(texts),
        }
    )
    return {
        "object": "list",
        "data": data,
        "model": body.get("model") or "spacy-md",
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages") or []
    response_format = body.get("response_format")
    content = answer_chat(messages, response_format)
    prompt_tokens = count_message_tokens(messages)
    completion_tokens = count_tokens(content)
    STATE["calls"].append(
        {
            "kind": "chat",
            "schema": _schema_name(response_format),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_preview": _joined_prompt(messages)[:400],
            "prompt": _joined_prompt(messages),
            "response": content,
        }
    )
    created = int(time.time())
    return JSONResponse(
        {
            "id": f"chatcmpl-local-{created}",
            "object": "chat.completion",
            "created": created,
            "model": body.get("model") or "fixed-extractor",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content, "refusal": None},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )


def start_server(host: str = "127.0.0.1", port: int = 8765) -> threading.Thread:
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(50):
        try:
            import httpx

            if httpx.get(f"http://{host}:{port}/health", timeout=0.2).status_code == 200:
                return thread
        except Exception:
            time.sleep(0.1)
    raise RuntimeError("local model server did not start")
