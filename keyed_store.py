"""Keyed store: one LangGraph SqliteStore field per known profile attribute."""

from __future__ import annotations

from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from sessions import SESSIONS, transcript
from tokens import count_tokens

PROMPT = (
    "Extract the customer's current support profile from the transcript. "
    "Fill in whatever the customer mentioned. Leave a field null when the "
    "session does not mention it. Do not guess."
)


class ProfileUpdate(BaseModel):
    plan: str | None = None
    region: str | None = None
    contact: str | None = None
    runtime: str | None = None


def make_client(base_url: str) -> OpenAI:
    return OpenAI(api_key="local", base_url=base_url)


def remember(store, client: OpenAI, user: str, when: str, messages) -> dict:
    reply = client.chat.completions.parse(
        model="fixed-extractor",
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": transcript(messages)},
        ],
        response_format=ProfileUpdate,
    )
    parsed = reply.choices[0].message.parsed
    written = {}
    if parsed is None:
        return written
    for field, value in parsed.model_dump(exclude_none=True).items():
        store.put(("users", user), field, {"value": value, "said_at": when[:10]})
        written[field] = value
    return written


def profile(store, user: str) -> dict:
    items = store.search(("users", user), limit=20)
    return {item.key: item.value for item in items}


def profile_prompt(store, user: str) -> str:
    rows = []
    for field, payload in sorted(profile(store, user).items()):
        rows.append(f"{field}: {payload['value']} (said {payload['said_at']})")
    return "\n".join(rows)


def forget(store, user: str) -> None:
    for item in store.search(("users", user), limit=100):
        store.delete(("users", user), item.key)


def ingest_all(store, client: OpenAI, sessions=SESSIONS) -> None:
    for user, when, messages in sessions:
        remember(store, client, user, when, messages)


def open_store(path: Path):
    from langgraph.store.sqlite import SqliteStore

    return SqliteStore.from_conn_string(str(path))
