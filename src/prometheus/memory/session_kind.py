"""Which sessions are MACHINE traffic rather than a conversation with the user.

This started life private to :mod:`prometheus.memory.extractor`, where it kept eval chatter out
of the wiki. It is promoted here because the same question has three more callers coming:

* retention — machine sessions are disposable and should not need a human to delete them
* ``/api/status`` — "what fraction of the store is disposable" is a health figure
* the clients — a probe that names itself ``smoke:`` is asking to be treated as disposable

The audit that motivated the move: 92% of the durable store was tombstoned probe traffic, and
213 of those sessions were purged by hand. Of them only 68 (``bakeoff:``) were nameable by this
list — the rest arrived as ``desktop:``, ``ios:`` and ``beacon:`` because the harnesses that
created them chose ordinary-looking ids. The daemon CANNOT tell those from a real conversation,
which is the whole reason the naming contract has to be honoured by the client.
"""

from __future__ import annotations

import re

#: Reserved namespaces. A session id starting with one of these is fixture/eval material.
MACHINE_SESSION_PREFIXES: tuple[str, ...] = (
    "bakeoff:",
    "coding:",
    "eval:",
    "gym:",
    "smoke:",
)

#: Reserved bare ids (not a namespace, an exact name).
MACHINE_SESSION_IDS = frozenset({"system"})

#: Reserved namespace for ongoing Bot personas (``bot:<bot_id>:<session>``).
#: Bot sessions are NOT machine/eval chatter (retention must not auto-purge them as disposable),
#: but they are isolated from main memory extraction and the main wiki compiler.
BOT_SESSION_PREFIX = "bot:"

#: Valid bot id slug: lowercase ASCII letters, digits, hyphens, and underscores (2..64 chars, or 1 char).
BOT_ID_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$")


def is_machine_session(session_id: str | None) -> bool:
    """True iff *session_id* belongs to a machine harness, not a user chat."""
    sid = (session_id or "").strip()
    return sid in MACHINE_SESSION_IDS or sid.startswith(MACHINE_SESSION_PREFIXES)


def bot_id_from_session(session_id: str | None) -> str | None:
    """Extract the bot id from ``bot:<bot_id>[:<suffix>]``, or ``None`` if not a valid bot session."""
    sid = (session_id or "").strip()
    if not sid.startswith(BOT_SESSION_PREFIX):
        return None
    rest = sid[len(BOT_SESSION_PREFIX):]
    bot_id = rest.split(":", 1)[0]
    if not bot_id or not BOT_ID_PATTERN.fullmatch(bot_id):
        return None
    return bot_id


def is_bot_session(session_id: str | None) -> bool:
    """True iff *session_id* is a bot session (``bot:...``).

    Any session id starting with ``bot:`` (case-insensitive) is treated as bot
    traffic (fail-closed for isolation), even if its bot id slug is malformed.
    """
    sid = (session_id or "").strip()
    return sid.lower().startswith(BOT_SESSION_PREFIX)


def bot_session_id(bot_id: str, suffix: str = "main") -> str:
    """Build a canonical bot session id ``bot:<bot_id>:<suffix>``."""
    if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
        raise ValueError(f"invalid bot id: {bot_id!r}")
    clean_suffix = (suffix or "main").strip()
    if not clean_suffix or any(ch.isspace() for ch in clean_suffix):
        raise ValueError(f"invalid bot session suffix: {suffix!r}")
    return f"{BOT_SESSION_PREFIX}{bot_id}:{clean_suffix}"
