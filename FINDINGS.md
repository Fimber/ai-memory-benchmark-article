# Findings

I reran the article's conversation on Python 3.12 with langgraph 1.3.6, mem0ai 2.2.1, and graphiti-core 1.0.1. A local server returned the same fixed facts for every store. Token counts use tiktoken `o200k_base`.

## Claims that reproduced

| Claim | Measured |
| --- | --- |
| Replay prompt for Ada is 168 tokens | 168 |
| Replay at 10 sessions is 651 tokens | 651 |
| Replay at 100 sessions is 6,861 tokens | 6,861 |
| Keyed store keeps Enterprise and drops Pro | Enterprise remains; Pro is gone |
| Keyed profile is 56 tokens | 56, when each line is `field: value (said YYYY-MM-DD)` |
| Mem0 search scores, rounded to 3 decimals | 0.952, 0.948, 0.841, 0.746, 0.740 |
| Mem0 ranks Enterprise first for both "now" and September | Yes |
| Mem0 facts with `said` dates are 89 tokens | 89 |
| Mem0 extraction prompt tokens | 30,993 when counting message content |
| Mem0 `created_at` is the run date, not the session date | Yes, 2026-12-23 |
| Mem0 OSS `add()` rejects `timestamp` | `ValueError` |
| Mem0 `search()` rejects top-level `user_id` | `ValueError`; `filters={"user_id": ...}` works |
| Bola's search returns only Starter | Yes, for Mem0, the keyed store, and Graphiti |
| Graphiti keeps Pro with an end date and Enterprise as current | Pro ends 2026-10-19; Enterprise stays open |
| Graphiti date filter returns Pro on 15 September and Enterprise on 23 December | Yes |
| Graphiti facts are 95 tokens | 95 |
| If the model misses the contradiction, both plans stay current | Yes |
| If the model flags a contradiction but returns no dates, both plans stay current | Yes |
| `delete_all(user_id="ada")` empties Mem0 search and leaves history | Search `[]`; 8 Ada messages remain; Ada history rows remain |
| The next Mem0 extraction prompt still contains "we're on the Pro plan" | Yes |
| The article's `forget()` clears Ada's messages and that leak | Yes |
| Keyed store and Graphiti deletion remove Ada and leave Bola | Yes |

The Mem0 score gap between Enterprise and Pro is 0.003 on this run (0.9517 vs 0.9485). The article's 0.004 gap is the same ranking after rounding.

## Numbers that moved

- Graphiti made **17** chat calls to store the four sessions in this rerun. The article says 18. The count depends on which Graphiti prompts fire, including timestamp extraction and occasional summary calls. The behavioral claims still held.
- Mem0 extraction is 30,993 tokens only if you count message content. Counting role names as well gives 31,001.

## Code that is right, and what the snippets omit

The published call sites match these library versions:

- Replay `context()` is correct.
- Keyed `put(("users", user), field, ...)` and `exclude_none=True` are correct. Without `exclude_none`, a later session can wipe a field the customer did not mention.
- Mem0 `add(..., user_id=..., metadata={"said_at": ...})` and `search(..., filters={"user_id": ...})` are correct for 2.2.1.
- Graphiti `add_episode(..., group_id=user)` is valid in 1.0.1, where `group_id` is required and keyword-only.
- `forget()` matches the `messages` and `history` tables in mem0ai 2.2.1.

The snippets are not complete programs. To run them you also need the store constructors, Graphiti's driver and model clients, and timezone-aware dates for `true_on()`. Those missing lines do not change the article's results.

## Limits of this rerun

The local server never misses a fact, so this does not measure real extraction. Search ranking used spaCy word vectors, as the article describes. I measured what each store returns, not how a downstream model would answer from that prompt.
