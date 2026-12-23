"""Full history replay: every past message goes into the prompt with its date."""

from __future__ import annotations

from sessions import SESSIONS
from tokens import count_tokens


def context(user: str, sessions=SESSIONS) -> str:
    return "\n".join(
        f"[{when[:10]}] {role}: {text}"
        for who, when, messages in sessions
        if who == user
        for role, text in messages
    )


def replay_prompt_tokens(user: str = "ada", sessions=SESSIONS) -> int:
    return count_tokens(context(user, sessions))


def sessions_with_repeated_second(ada_session_count: int):
    """Repeat Ada's second session until she has `ada_session_count` sessions."""
    ada = [session for session in SESSIONS if session[0] == "ada"]
    second = SESSIONS[1]
    extra = max(0, ada_session_count - len(ada))
    rebuilt = []
    inserted = False
    for session in SESSIONS:
        rebuilt.append(session)
        if session is second and not inserted:
            rebuilt.extend([second] * extra)
            inserted = True
    return rebuilt
