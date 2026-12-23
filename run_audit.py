"""Rerun the article's four memory approaches and print a verification report."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path

from mock_server import recorded_calls, reset_state, start_server
from replay import context, replay_prompt_tokens, sessions_with_repeated_second
from sessions import SESSIONS
from tokens import count_tokens

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PORT = 8765
BASE_URL = f"http://127.0.0.1:{PORT}/v1"

os.environ.setdefault("OPENAI_API_KEY", "local")
os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")


def _ada_history_rows(history_path: Path) -> int:
    import sqlite3

    with sqlite3.connect(history_path) as db:
        rows = db.execute("SELECT memory_id, old_memory, new_memory, event FROM history").fetchall()
    count = 0
    for memory_id, old_memory, new_memory, event in rows:
        blob = f"{old_memory or ''} {new_memory or ''}"
        if "Ada" in blob:
            count += 1
    return count


def chat_calls(calls):
    return [call for call in calls if call["kind"] == "chat"]


def extraction_prompt_tokens(calls) -> int:
    """Count prompt content only. This is the figure that matches the article."""
    from tokens import count_tokens

    return sum(count_tokens(call.get("prompt") or "") for call in chat_calls(calls))


def section(title: str) -> None:
    print(f"\n== {title} ==")


async def run_graphiti(mode: str, data_dir: Path) -> dict:
    from graphiti_memory import (
        build_graphiti,
        day,
        facts_prompt,
        forget,
        ingest_all,
        prompt_tokens,
        search_facts,
        true_on,
    )

    reset_state(mode)
    graphiti = await build_graphiti(BASE_URL, data_dir / f"graphiti-{mode}.db")
    try:
        await ingest_all(graphiti)
        calls_after_write = recorded_calls()
        edges = await search_facts(graphiti, "ada", "Which plan is Ada's team on?")
        bola_edges = await search_facts(graphiti, "bola", "Which plan is Bola's team on?")
        now_edges = true_on(edges, day("2026-12-23"))
        sept_edges = true_on(edges, day("2026-09-15"))
        plan_edges = [edge for edge in edges if "plan" in edge.fact.lower()]
        result = {
            "mode": mode,
            "write_chat_calls": len(chat_calls(calls_after_write)),
            "write_prompt_tokens": extraction_prompt_tokens(calls_after_write),
            "schemas": [call["schema"] for call in chat_calls(calls_after_write)],
            "ada_facts": [facts_prompt([edge]) for edge in edges],
            "plan_facts": [facts_prompt([edge]) for edge in plan_edges],
            "now": [edge.fact for edge in now_edges if "plan" in edge.fact.lower()],
            "september": [edge.fact for edge in sept_edges if "plan" in edge.fact.lower()],
            "prompt_tokens": prompt_tokens(edges),
            "bola_facts": [edge.fact for edge in bola_edges],
            "plan_windows": [
                {
                    "fact": edge.fact,
                    "valid_at": edge.valid_at.isoformat() if edge.valid_at else None,
                    "invalid_at": edge.invalid_at.isoformat() if edge.invalid_at else None,
                }
                for edge in plan_edges
            ],
        }
        await forget(graphiti, "ada")
        after = await search_facts(graphiti, "ada", "Which plan is Ada's team on?")
        bola_after = await search_facts(graphiti, "bola", "Which plan is Bola's team on?")
        result["after_delete_ada"] = [edge.fact for edge in after]
        result["after_delete_bola"] = [edge.fact for edge in bola_after]
        return result
    finally:
        await graphiti.close()


def run_replay() -> dict:
    ada = context("ada")
    bola = context("bola")
    ten = sessions_with_repeated_second(10)
    hundred = sessions_with_repeated_second(100)
    return {
        "ada_prompt": ada,
        "ada_tokens": replay_prompt_tokens("ada"),
        "bola_prompt": bola,
        "ten_sessions_tokens": replay_prompt_tokens("ada", ten),
        "hundred_sessions_tokens": replay_prompt_tokens("ada", hundred),
        "mentions_both_plans": "Pro plan" in ada and "Enterprise plan" in ada,
    }


def run_keyed() -> dict:
    from keyed_store import forget, make_client, profile, profile_prompt, remember
    from langgraph.store.sqlite import SqliteStore

    reset_state("normal")
    db_path = DATA / "keyed.db"
    if db_path.exists():
        db_path.unlink()
    client = make_client(BASE_URL)
    snapshots = {}
    with SqliteStore.from_conn_string(str(db_path)) as store:
        store.setup()
        for user, when, messages in SESSIONS:
            remember(store, client, user, when, messages)
            if user == "ada" and when[:10] in {"2026-09-07", "2026-10-19"}:
                plan = store.get(("users", "ada"), "plan")
                snapshots[when[:10]] = plan.value if plan else None
        ada_profile = profile(store, "ada")
        bola_profile = profile(store, "bola")
        prompt = profile_prompt(store, "ada")
        calls = recorded_calls()
        forget(store, "ada")
        after_ada = profile(store, "ada")
        after_bola = profile(store, "bola")
    return {
        "plan_snapshots": snapshots,
        "ada_profile": ada_profile,
        "bola_profile": bola_profile,
        "prompt": prompt,
        "prompt_tokens": count_tokens(prompt),
        "write_chat_calls": len(chat_calls(calls)),
        "write_prompt_tokens": extraction_prompt_tokens(calls),
        "after_delete_ada": after_ada,
        "after_delete_bola": after_bola,
        "lost_pro": "Pro" not in prompt,
    }


def run_mem0() -> dict:
    from mem0_memory import (
        build_memory,
        facts_prompt,
        forget,
        history_counts,
        ingest_all,
        prompt_tokens,
        search_plan,
    )

    reset_state("normal")
    data_dir = DATA / "mem0"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True)
    memory = build_memory(BASE_URL, data_dir)
    ingest_all(memory, SESSIONS)
    calls = recorded_calls()
    now_hits = search_plan(memory, "ada", "Which plan is Ada's team on?")
    sept_hits = search_plan(memory, "ada", "Which plan was Ada's team on in September?")
    bola_hits = search_plan(memory, "bola", "Which plan is Bola's team on?")
    history_path = data_dir / "history.db"
    before_delete = history_counts(history_path, "ada")
    ids = [item["id"] for item in memory.get_all(filters={"user_id": "ada"}, top_k=10_000)["results"]]
    memory.delete_all(user_id="ada")
    after_search = search_plan(memory, "ada", "Which plan is Ada's team on?")
    after_history = history_counts(history_path, "ada")
    # Re-add one message and capture the extraction prompt Mem0 sends.
    reset_marker = len(recorded_calls())
    memory.add(
        [{"role": "user", "content": "Can you confirm my current plan?"}],
        user_id="ada",
        metadata={"said_at": "2026-12-23"},
    )
    leak_calls = [call for call in recorded_calls()[reset_marker:] if call["kind"] == "chat"]
    leak_prompt = leak_calls[0].get("prompt", "") if leak_calls else ""
    leaked = "Pro plan" in leak_prompt or "we're on the Pro plan" in leak_prompt
    # The preview is truncated; search the full recorded prompt via a second add after restoring.
    # Check the last messages table instead, then run the article's forget() on a fresh ingest.

    # Fresh ingest for the complete forget() path.
    memory.delete_all(user_id="ada")
    shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True)
    memory = build_memory(BASE_URL, data_dir)
    ingest_all(memory, SESSIONS)
    forget(memory, "ada", history_path)
    forgotten_history = history_counts(history_path, "ada")
    reset_marker = len(recorded_calls())
    memory.add(
        [{"role": "user", "content": "Can you confirm my current plan?"}],
        user_id="ada",
        metadata={"said_at": "2026-12-23"},
    )
    after_forget_calls = [call for call in recorded_calls()[reset_marker:] if call["kind"] == "chat"]
    after_forget_prompt = after_forget_calls[0].get("prompt", "") if after_forget_calls else ""

    return {
        "now_hits": [
            {
                "score": hit.get("score"),
                "memory": hit.get("memory"),
                "said_at": (hit.get("metadata") or {}).get("said_at"),
                "created_at": hit.get("created_at"),
            }
            for hit in now_hits
        ],
        "september_hits": [
            {
                "score": hit.get("score"),
                "memory": hit.get("memory"),
                "said_at": (hit.get("metadata") or {}).get("said_at"),
            }
            for hit in sept_hits
        ],
        "bola_hits": [hit.get("memory") for hit in bola_hits],
        "prompt": facts_prompt(now_hits),
        "prompt_tokens": prompt_tokens(now_hits),
        "write_chat_calls": len(chat_calls(calls)),
        "write_prompt_tokens": extraction_prompt_tokens(calls),
        "created_at_values": [hit.get("created_at") for hit in now_hits],
        "delete_all_search": [hit.get("memory") for hit in after_search],
        "history_before_delete": before_delete,
        "history_after_delete_all": after_history,
        "ada_history_rows_after_delete_all": _ada_history_rows(history_path),
        "delete_all_leaked_pro": leaked or ("Pro plan" in leak_prompt),
        "leak_prompt_preview": leak_prompt,
        "forget_history": forgotten_history,
        "forget_prompt_preview": after_forget_prompt,
        "forget_still_leaks_pro": "Pro plan" in after_forget_prompt,
        "memory_ids_before_delete": ids,
    }


def main() -> None:
    DATA.mkdir(exist_ok=True)
    try:
        import httpx
        httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=0.3)
    except Exception:
        start_server(port=PORT)
    report = {"replay": run_replay()}
    section("Replay")
    print(json.dumps({k: v for k, v in report["replay"].items() if k != "ada_prompt"}, indent=2))
    print(report["replay"]["ada_prompt"])

    section("Keyed store")
    report["keyed"] = run_keyed()
    print(json.dumps(report["keyed"], indent=2, default=str))

    section("Mem0")
    report["mem0"] = run_mem0()
    print(json.dumps(report["mem0"], indent=2, default=str))

    section("Graphiti normal")
    report["graphiti"] = asyncio.run(run_graphiti("normal", DATA))
    print(json.dumps(report["graphiti"], indent=2, default=str))

    section("Graphiti miss contradiction")
    report["graphiti_miss"] = asyncio.run(run_graphiti("miss_contradiction", DATA))
    print(json.dumps(report["graphiti_miss"], indent=2, default=str))

    section("Graphiti undated")
    report["graphiti_undated"] = asyncio.run(run_graphiti("undated", DATA))
    print(json.dumps(report["graphiti_undated"], indent=2, default=str))

    out = DATA / "report.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
