"""The four memory approaches from the article, wired to a real model."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tiktoken
from openai import OpenAI
from pydantic import BaseModel

from sessions import SESSIONS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ENC = tiktoken.get_encoding("cl100k_base")

PROFILE_PROMPT = """Extract the customer's support profile from this transcript.
Return JSON with keys plan, region, contact, and runtime.
Use null for any field the customer did not mention.
plan is the plan name only, such as Pro, Enterprise, or Starter.
region is the deploy region, such as eu-west.
contact is how they want incident updates, such as email.
runtime is the language and version, such as Node.js 22.
"""


class ProfileUpdate(BaseModel):
    plan: str | None = None
    region: str | None = None
    contact: str | None = None
    runtime: str | None = None


def token_count(text: str) -> int:
    return len(ENC.encode(text))


def openai_client(base_url: str) -> OpenAI:
    return OpenAI(api_key="local", base_url=base_url)


def replay_context(user: str) -> str:
    return "\n".join(
        f"[{when[:10]}] {role}: {text}"
        for who, when, messages in SESSIONS
        if who == user
        for role, text in messages
    )


def run_keyed_store(client: OpenAI, model: str) -> dict[str, Any]:
    from langgraph.store.sqlite import SqliteStore

    DATA.mkdir(exist_ok=True)
    db_path = DATA / "keyed_store.db"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()

    snapshots = []
    for user, when, messages in SESSIONS:
        transcript = "\n".join(f"{role}: {text}" for role, text in messages)
        reply = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": PROFILE_PROMPT},
                {"role": "user", "content": transcript},
            ],
            response_format={"type": "json_object"},
        )
        parsed = ProfileUpdate.model_validate_json(reply.choices[0].message.content)
        for field, value in parsed.model_dump(exclude_none=True).items():
            store.put(("users", user), field, {"value": value, "said_at": when[:10]})
        plan = store.get(("users", user), "plan")
        snapshots.append(
            {
                "user": user,
                "when": when[:10],
                "plan": None if plan is None else plan.value,
            }
        )

    def profile_text(user: str) -> str:
        lines = []
        for field in ("plan", "region", "contact", "runtime"):
            item = store.get(("users", user), field)
            if item is None:
                continue
            value = item.value
            lines.append(f"{field}: {value['value']} (said {value['said_at']})")
        return "\n".join(lines)

    ada = profile_text("ada")
    bola = profile_text("bola")
    conn.close()
    return {
        "name": "Keyed store (LangGraph)",
        "now_context": ada,
        "september_context": ada,
        "bola_context": bola,
        "snapshots": snapshots,
        "tokens": token_count(ada),
    }


def run_mem0(base_url: str, model: str, embed_model: str, embed_dims: int) -> dict[str, Any]:
    from mem0 import Memory

    import shutil

    DATA.mkdir(exist_ok=True)
    qdrant_path = DATA / "mem0_qdrant"
    history_path = DATA / "mem0_history.db"
    if qdrant_path.exists():
        shutil.rmtree(qdrant_path)
    if history_path.exists():
        history_path.unlink()

    os.environ["OPENAI_API_KEY"] = "local"
    config = {
        "llm": {
            "provider": "openai",
            "config": {
                "model": model,
                "temperature": 0.1,
                "api_key": "local",
                "openai_base_url": base_url,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": embed_model,
                "api_key": "local",
                "openai_base_url": base_url,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "support_memories",
                "path": str(qdrant_path),
                "embedding_model_dims": embed_dims,
                "on_disk": True,
            },
        },
        "history_db_path": str(history_path),
    }
    memory = Memory.from_config(config)

    for user, when, messages in SESSIONS:
        memory.add(
            [{"role": role, "content": text} for role, text in messages],
            user_id=user,
            metadata={"said_at": when[:10]},
        )

    def search_text(user: str, query: str) -> tuple[str, list[dict[str, Any]]]:
        hits = memory.search(query, filters={"user_id": user})["results"]
        lines = []
        slim = []
        for hit in hits:
            said = (hit.get("metadata") or {}).get("said_at") or hit.get("created_at", "")[:10]
            score = hit.get("score")
            fact = hit.get("memory")
            lines.append(f"{score:.3f}  {fact}  {said}" if isinstance(score, float) else f"{fact}  {said}")
            slim.append({"score": score, "memory": fact, "said_at": said, "user_id": hit.get("user_id")})
        return "\n".join(lines), slim

    now_text, now_hits = search_text("ada", "Which plan is Ada's team on?")
    sep_text, sep_hits = search_text("ada", "Which plan was Ada's team on in September?")
    bola_text, bola_hits = search_text("bola", "Which plan is my team on?")
    return {
        "name": "Memory layer (Mem0)",
        "now_context": now_text,
        "september_context": sep_text,
        "bola_context": bola_text,
        "now_hits": now_hits,
        "september_hits": sep_hits,
        "bola_hits": bola_hits,
        "tokens": token_count(now_text),
        "memory": memory,
    }


def true_on(edges: list[Any], day: datetime) -> list[Any]:
    kept = []
    for edge in edges:
        valid_at = edge.valid_at
        invalid_at = edge.invalid_at
        if valid_at is not None and valid_at.tzinfo is None:
            valid_at = valid_at.replace(tzinfo=timezone.utc)
        if invalid_at is not None and invalid_at.tzinfo is None:
            invalid_at = invalid_at.replace(tzinfo=timezone.utc)
        if (valid_at is None or valid_at <= day) and (invalid_at is None or invalid_at > day):
            kept.append(edge)
    return kept


def format_edge(edge: Any) -> str:
    start = edge.valid_at.date().isoformat() if edge.valid_at else "unknown"
    end = edge.invalid_at.date().isoformat() if edge.invalid_at else "now"
    return f"{edge.fact} ({start} to {end})"


async def run_graphiti(base_url: str, model: str, embed_model: str, embed_dims: int) -> dict[str, Any]:
    from graphiti_core import Graphiti
    from graphiti_core.driver.relate_driver import RelateDriver
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
    from graphiti_core.llm_client import LLMRuntime, LLMTransport
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
    from graphiti_core.nodes import EpisodeType

    os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"
    os.environ.setdefault("SEMAPHORE_LIMIT", "1")

    DATA.mkdir(exist_ok=True)
    graph_path = DATA / "graphiti.relate"
    if graph_path.exists():
        if graph_path.is_dir():
            shutil.rmtree(graph_path)
        else:
            graph_path.unlink()

    llm_config = LLMConfig(
        api_key="local",
        model=model,
        small_model=model,
        base_url=base_url,
        temperature=0,
    )
    llm_client = OpenAIGenericClient(config=llm_config, structured_output_mode="json_schema")
    from graphiti_core.cross_encoder.client import CrossEncoderClient

    class PassThroughReranker(CrossEncoderClient):
        async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
            return [(passage, 1.0 - i * 0.01) for i, passage in enumerate(passages)]

    graphiti = Graphiti(
        graph_driver=RelateDriver(str(graph_path)),
        llm_runtime=LLMRuntime(model=LLMTransport(llm_client).model(model)),
        embedder=OpenAIEmbedder(
            config=OpenAIEmbedderConfig(
                api_key="local",
                embedding_model=embed_model,
                embedding_dim=embed_dims,
                base_url=base_url,
            )
        ),
        cross_encoder=PassThroughReranker(),
        max_coroutines=1,
    )
    await graphiti.build_indices_and_constraints()

    try:
        for user, when, messages in SESSIONS:
            print(f"Graphiti storing {user} {when[:10]}...", flush=True)
            await graphiti.add_episode(
                name=f"{user} {when[:10]}",
                episode_body="\n".join(f"{role}: {text}" for role, text in messages),
                source=EpisodeType.message,
                source_description="support chat",
                reference_time=datetime.fromisoformat(when),
                group_id=user,
            )

        now_results = await graphiti.search(
            "Which plan is Ada's team on?",
            group_ids=["ada"],
            limit=10,
        )
        sep_results = await graphiti.search(
            "Which plan was Ada's team on in September?",
            group_ids=["ada"],
            limit=10,
        )
        bola_results = await graphiti.search(
            "Which plan is my team on?",
            group_ids=["bola"],
            limit=10,
        )

        now_day = datetime(2026, 12, 23, tzinfo=timezone.utc)
        sep_day = datetime(2026, 9, 15, tzinfo=timezone.utc)
        now_edges = true_on(now_results.edges, now_day)
        sep_edges = true_on(sep_results.edges, sep_day)

        now_text = "\n".join(format_edge(e) for e in now_edges)
        sep_text = "\n".join(format_edge(e) for e in sep_edges)
        bola_text = "\n".join(format_edge(e) for e in bola_results.edges)
        all_ada = "\n".join(format_edge(e) for e in now_results.edges)
        return {
            "name": "Temporal graph (Graphiti)",
            "now_context": now_text,
            "september_context": sep_text,
            "bola_context": bola_text,
            "all_ada": all_ada,
            "tokens": token_count(now_text),
            "raw_now": [format_edge(e) for e in now_results.edges],
            "raw_september": [format_edge(e) for e in sep_results.edges],
        }
    finally:
        await graphiti.close()


def ask_plan(client: OpenAI, model: str, question: str, context: str) -> str:
    reply = client.chat.completions.create(
        model=model,
        temperature=0.7,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a support agent. Answer using only the memory below. "
                    "Reply with JSON {\"plan\": \"<plan name>\"}. "
                    "Use Starter, Pro, Enterprise, or unknown."
                ),
            },
            {
                "role": "user",
                "content": f"Memory:\n{context}\n\nQuestion: {question}",
            },
        ],
        response_format={"type": "json_object"},
    )
    content = reply.choices[0].message.content or ""
    try:
        plan = json.loads(content).get("plan", content)
    except json.JSONDecodeError:
        plan = content
    return str(plan).strip()


def plan_is_correct(answer: str, expected: str) -> bool:
    return expected.lower() in answer.lower() and not (
        expected.lower() == "enterprise" and "pro" in answer.lower() and "enterprise" not in answer.lower()
    )
