"""Token counts matching the article: tiktoken o200k_base."""

from __future__ import annotations

import tiktoken

ENCODING = tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


def count_message_tokens(messages: list[dict]) -> int:
    total = 0
    for message in messages:
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        total += count_tokens(str(content))
        total += count_tokens(str(message.get("role") or ""))
    return total
