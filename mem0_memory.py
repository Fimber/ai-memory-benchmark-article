"""Mem0 open-source memory with a local Qdrant database."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from tokens import count_tokens

os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("OPENAI_API_KEY", "local")


def build_memory(base_url: str, data_dir: Path):
    from mem0 import Memory

    data_dir.mkdir(parents=True, exist_ok=True)
    history = data_dir / "history.db"
    return Memory.from_config(
        {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": "fixed-extractor",
                    "api_key": "local",
                    "openai_base_url": base_url,
                },
            },
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": "spacy-md",
                    "api_key": "local",
                    "openai_base_url": base_url,
                    "embedding_dims": 300,
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "memory_audit",
                    "path": str(data_dir / "qdrant"),
                    "embedding_model_dims": 300,
                    "on_disk": True,
                },
            },
            "history_db_path": str(history),
        }
    )


def ingest_all(memory, sessions) -> None:
    for user, when, messages in sessions:
        memory.add(
            [{"role": role, "content": text} for role, text in messages],
            user_id=user,
            metadata={"said_at": when[:10]},
        )


def search_plan(memory, user: str, query: str = "Which plan is Ada's team on?"):
    return memory.search(query, filters={"user_id": user})["results"]


def facts_prompt(hits: list[dict]) -> str:
    lines = []
    for hit in hits:
        metadata = hit.get("metadata") or {}
        said_at = metadata.get("said_at") or (hit.get("created_at") or "")[:10]
        lines.append(f"{hit.get('memory')} (said {said_at})")
    return "\n".join(lines)


def history_counts(history_path: Path, user: str) -> dict:
    if not history_path.exists():
        return {"messages": 0, "history": 0, "message_texts": []}
    with sqlite3.connect(history_path) as db:
        messages = db.execute(
            "SELECT content FROM messages WHERE session_scope = ?",
            (f"user_id={user}",),
        ).fetchall()
        history = db.execute("SELECT COUNT(*) FROM history").fetchone()[0]
        user_history = db.execute(
            """
            SELECT COUNT(*) FROM history
            WHERE new_memory LIKE ? OR old_memory LIKE ?
            """,
            (f"%{user.capitalize()}%", f"%{user.capitalize()}%"),
        ).fetchone()[0]
    return {
        "messages": len(messages),
        "history": history,
        "user_history_guess": user_history,
        "message_texts": [row[0] for row in messages],
    }


def forget(memory, user: str, history_path: Path) -> None:
    ids = [
        item["id"]
        for item in memory.get_all(filters={"user_id": user}, top_k=10_000)["results"]
    ]
    memory.delete_all(user_id=user)
    with sqlite3.connect(history_path) as db:
        db.execute("DELETE FROM messages WHERE session_scope = ?", (f"user_id={user}",))
        db.executemany("DELETE FROM history WHERE memory_id = ?", [(i,) for i in ids])


def prompt_tokens(hits: list[dict]) -> int:
    return count_tokens(facts_prompt(hits))
