"""The conversation from the article, plus helpers shared by every store."""

from __future__ import annotations

SESSIONS = [
    ("ada", "2026-09-07T09:00:00+00:00", [
        ("user", "Hi, we're on the Pro plan and we deploy to eu-west."),
        ("assistant", "Thanks, Ada. How should we reach you about incidents?"),
        ("user", "Email me. I never check Slack."),
    ]),
    ("ada", "2026-09-28T14:30:00+00:00", [
        ("user", "Our Node.js 22 builds keep failing with exit code 137."),
        ("assistant", "Exit code 137 usually means the build ran out of memory. Try a larger build machine."),
        ("user", "That fixed it, thanks."),
    ]),
    ("bola", "2026-10-05T11:00:00+00:00", [
        ("user", "Hello, my team is on the Starter plan."),
    ]),
    ("ada", "2026-10-19T08:15:00+00:00", [
        ("user", "We moved to the Enterprise plan this morning."),
        ("assistant", "Welcome to Enterprise, Ada."),
    ]),
]

PLAN_NOW_QUESTION = "Which plan is Ada's team on now?"
PLAN_SEPTEMBER_QUESTION = "Which plan was Ada's team on in September 2026?"
NOW_DAY = "2026-12-23"
SEPTEMBER_DAY = "2026-09-15"

# Fixed facts the local extractor returns for each session. Every store sees the
# same facts, so later differences come from the stores rather than extraction.
SESSION_FACTS = {
    ("ada", "2026-09-07"): {
        "profile": {"plan": "Pro", "region": "eu-west", "contact": "email"},
        "memories": [
            "Ada's team is on the Pro plan",
            "Ada's team deploys to eu-west",
            "Ada wants incident updates by email",
        ],
        "entities": ["Ada", "Ada's team", "Pro plan", "eu-west", "email"],
        "edges": [
            ("Ada's team", "Pro plan", "ON_PLAN", "Ada's team is on the Pro plan"),
            ("Ada's team", "eu-west", "DEPLOYS_TO", "Ada's team deploys to eu-west"),
            ("Ada", "email", "PREFERS_CONTACT", "Ada wants incident updates by email"),
        ],
    },
    ("ada", "2026-09-28"): {
        "profile": {"runtime": "Node.js 22"},
        "memories": [
            "Ada's team builds with Node.js 22",
        ],
        "entities": ["Ada's team", "Node.js 22"],
        "edges": [
            ("Ada's team", "Node.js 22", "BUILDS_WITH", "Ada's team builds with Node.js 22"),
        ],
    },
    ("bola", "2026-10-05"): {
        "profile": {"plan": "Starter"},
        "memories": [
            "Bola's team is on the Starter plan",
        ],
        "entities": ["Bola", "Bola's team", "Starter plan"],
        "edges": [
            ("Bola's team", "Starter plan", "ON_PLAN", "Bola's team is on the Starter plan"),
        ],
    },
    ("ada", "2026-10-19"): {
        "profile": {"plan": "Enterprise"},
        "memories": [
            "Ada's team is on the Enterprise plan",
        ],
        "entities": ["Ada", "Ada's team", "Enterprise plan"],
        "edges": [
            ("Ada's team", "Enterprise plan", "ON_PLAN", "Ada's team is on the Enterprise plan"),
        ],
    },
}


def transcript(messages: list[tuple[str, str]]) -> str:
    return "\n".join(f"{role}: {text}" for role, text in messages)


def session_key(user: str, when: str) -> tuple[str, str]:
    return (user, when[:10])
