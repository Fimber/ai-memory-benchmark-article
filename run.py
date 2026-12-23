"""Run the four memory approaches with a real local model and real embeddings."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from memory_approaches import (
    ask_plan,
    openai_client,
    plan_is_correct,
    replay_context,
    run_graphiti,
    run_keyed_store,
    run_mem0,
    token_count,
)
from sessions import PLAN_NOW_QUESTION, PLAN_SEPTEMBER_QUESTION, SESSIONS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
HOST = "127.0.0.1"
PORT = 8765
BASE_URL = f"http://{HOST}:{PORT}/v1"
CHAT_MODEL = os.environ.get("CHAT_MODEL", str(ROOT / "models" / "Qwen2.5-1.5B-Instruct"))
EMBED_MODEL = os.environ.get("EMBED_MODEL", str(ROOT / "models" / "bge-small-en-v1.5"))
EMBED_DIMS = 384
TRIALS = 5


def wait_for_server(timeout: int = 600) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urlopen(f"http://{HOST}:{PORT}/v1/models", timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError, ConnectionError):
            time.sleep(2)
    raise RuntimeError("Local model server did not start")


def start_server() -> subprocess.Popen:
    env = os.environ.copy()
    env["CHAT_MODEL"] = CHAT_MODEL
    env["EMBED_MODEL"] = EMBED_MODEL
    log = open(ROOT / "data" / "local_server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "local_server.py")],
        cwd=str(ROOT),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    proc._log_file = log  # type: ignore[attr-defined]
    return proc


def evaluate(client, approach: dict) -> dict:
    now_answers = []
    sep_answers = []
    for _ in range(TRIALS):
        now_answers.append(ask_plan(client, CHAT_MODEL, PLAN_NOW_QUESTION, approach["now_context"]))
        sep_answers.append(ask_plan(client, CHAT_MODEL, PLAN_SEPTEMBER_QUESTION, approach["september_context"]))
    now_right = sum(plan_is_correct(a, "Enterprise") and "pro" not in a.lower() for a in now_answers)
    sep_right = sum(plan_is_correct(a, "Pro") and "enterprise" not in a.lower() for a in sep_answers)
    return {
        "now_answers": now_answers,
        "september_answers": sep_answers,
        "now_right": now_right,
        "september_right": sep_right,
        "right": now_right + sep_right,
        "asked": TRIALS * 2,
    }


def majority(answers: list[str]) -> str:
    counts: dict[str, int] = {}
    for answer in answers:
        counts[answer] = counts.get(answer, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def main() -> None:
    (ROOT / "data").mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    os.environ["OPENAI_API_KEY"] = "local"
    os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"

    print("Starting local model server...", flush=True)
    server = start_server()
    try:
        wait_for_server()
        client = openai_client(BASE_URL)

        replay_ada = replay_context("ada")
        replay_bola = replay_context("bola")
        approaches = [
            {
                "name": "Full history replay",
                "now_context": replay_ada,
                "september_context": replay_ada,
                "bola_context": replay_bola,
                "tokens": token_count(replay_ada),
            }
        ]

        reuse = os.environ.get("REUSE_STORES", "1") == "1"
        keyed_path = RESULTS / "keyed.json"
        mem0_path = RESULTS / "mem0.json"

        if reuse and keyed_path.exists():
            print("Reusing keyed store results...", flush=True)
            approaches.append(json.loads(keyed_path.read_text(encoding="utf-8")))
        else:
            print("Running keyed store...", flush=True)
            keyed = run_keyed_store(client, CHAT_MODEL)
            approaches.append(keyed)
            keyed_path.write_text(json.dumps(keyed, indent=2, default=str), encoding="utf-8")

        if reuse and mem0_path.exists():
            print("Reusing Mem0 results...", flush=True)
            approaches.append(json.loads(mem0_path.read_text(encoding="utf-8")))
        else:
            print("Running Mem0...", flush=True)
            mem0_result = run_mem0(BASE_URL, CHAT_MODEL, EMBED_MODEL, EMBED_DIMS)
            mem0_result.pop("memory", None)
            approaches.append(mem0_result)
            mem0_path.write_text(json.dumps(mem0_result, indent=2, default=str), encoding="utf-8")

        print("Running Graphiti...", flush=True)
        graphiti_result = asyncio.run(run_graphiti(BASE_URL, CHAT_MODEL, EMBED_MODEL, EMBED_DIMS))
        approaches.append(graphiti_result)
        (RESULTS / "graphiti.json").write_text(json.dumps(graphiti_result, indent=2, default=str), encoding="utf-8")

        rows = []
        for approach in approaches:
            print(f"Asking plan questions for {approach['name']}...", flush=True)
            scores = evaluate(client, approach)
            rows.append(
                {
                    "approach": approach["name"],
                    "plan_now": majority(scores["now_answers"]),
                    "plan_september": majority(scores["september_answers"]),
                    "tokens": approach["tokens"],
                    "right": f"{scores['right']} of {scores['asked']}",
                    "now_right": f"{scores['now_right']} of {TRIALS}",
                    "september_right": f"{scores['september_right']} of {TRIALS}",
                    "now_answers": scores["now_answers"],
                    "september_answers": scores["september_answers"],
                    "now_context": approach["now_context"],
                    "september_context": approach["september_context"],
                    "bola_context": approach.get("bola_context", ""),
                }
            )

        report = {
            "chat_model": CHAT_MODEL,
            "embed_model": EMBED_MODEL,
            "sessions": len(SESSIONS),
            "rows": rows,
        }
        (RESULTS / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

        print("\nApproach | Plan now | Plan in September | Tokens added to the prompt | How often the answer was right")
        print("-" * 110)
        for row in rows:
            print(
                f"{row['approach']} | {row['plan_now']} | {row['plan_september']} | "
                f"{row['tokens']} | {row['right']}"
            )
        print(f"\nWrote {RESULTS / 'report.json'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
        log = getattr(server, "_log_file", None)
        if log:
            log.close()


if __name__ == "__main__":
    main()
