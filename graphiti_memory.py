"""Graphiti temporal graph on embedded FalkorDB Lite."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from graphiti_core import Graphiti
from graphiti_core.driver.falkordb_driver import FalkorDriver
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.llm_client import LLMRuntime, LLMTransport
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.nodes import EpisodeType
from graphiti_core.utils.maintenance.graph_data_operations import clear_data
from redislite.async_falkordb_client import AsyncFalkorDB

from sessions import SESSIONS, transcript
from tokens import count_tokens


def true_on(edges, day: datetime):
    return [
        edge
        for edge in edges
        if (edge.valid_at is None or edge.valid_at <= day)
        and (edge.invalid_at is None or edge.invalid_at > day)
    ]


def format_edge(edge) -> str:
    start = edge.valid_at.date().isoformat() if edge.valid_at else "unknown"
    end = edge.invalid_at.date().isoformat() if edge.invalid_at else "now"
    return f"{edge.fact} ({start} to {end})"


async def build_graphiti(base_url: str, db_path: Path) -> Graphiti:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    falkor_db = AsyncFalkorDB(dbfilename=str(db_path))
    driver = FalkorDriver(falkor_db=falkor_db)
    llm_config = LLMConfig(
        api_key="local",
        model="fixed-extractor",
        base_url=base_url,
    )
    llm_client = OpenAIGenericClient(config=llm_config)
    llm_runtime = LLMRuntime(model=LLMTransport(llm_client).model("fixed-extractor"))
    graphiti = Graphiti(
        graph_driver=driver,
        llm_runtime=llm_runtime,
        embedder=OpenAIEmbedder(
            config=OpenAIEmbedderConfig(
                api_key="local",
                embedding_model="spacy-md",
                embedding_dim=300,
                base_url=base_url,
            )
        ),
    )
    await graphiti.build_indices_and_constraints()
    return graphiti


async def ingest_all(graphiti: Graphiti, sessions=SESSIONS) -> None:
    for user, when, messages in sessions:
        await graphiti.add_episode(
            name=f"{user} {when[:10]}",
            episode_body=transcript(messages),
            source_description="support chat",
            reference_time=datetime.fromisoformat(when),
            source=EpisodeType.message,
            group_id=user,
        )


async def search_facts(graphiti: Graphiti, user: str, query: str, limit: int = 20):
    results = await graphiti.search(
        query,
        group_ids=[user],
        limit=limit,
    )
    return results.edges


async def forget(graphiti: Graphiti, user: str) -> None:
    await clear_data(graphiti.driver, group_ids=[user])


def facts_prompt(edges) -> str:
    return "\n".join(format_edge(edge) for edge in edges)


def prompt_tokens(edges) -> int:
    return count_tokens(facts_prompt(edges))


def day(iso_date: str) -> datetime:
    return datetime.fromisoformat(f"{iso_date}T00:00:00+00:00").astimezone(timezone.utc)
