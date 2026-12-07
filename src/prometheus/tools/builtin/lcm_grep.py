"""LCM Grep Tool — FTS5 search over conversation messages and summaries.

Provides full-text search into the Lossless Context Management stores,
allowing the agent to recall prior conversation content and summaries
by keyword.
"""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, Field

from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Engine wiring — call set_lcm_engine() at startup to connect stores
# ---------------------------------------------------------------------------
_engine: object | None = None


def set_lcm_engine(engine: object) -> None:
    """Register the global LCM engine so the tool can access stores."""
    global _engine
    _engine = engine


def _get_engine():
    """Return the wired LCM engine or raise."""
    if _engine is None:
        raise RuntimeError(
            "LCM engine has not been initialised. "
            "Call set_lcm_engine() before using the lcm_grep tool."
        )
    return _engine


def _bot_lcm_session_allowed(session_id: str | None) -> bool:
    """Return True iff the active run (owner or bot) may read LCM records from *session_id*."""
    from prometheus.engine.tool_context import (
        active_bot_id,
        bot_can_read_main_memory,
        is_bot_run_context,
    )
    from prometheus.memory.session_kind import bot_id_from_session, is_bot_session

    if not is_bot_run_context():
        return True
    bid = active_bot_id()
    if bid is None:
        return False  # Fail closed on malformed bot: session id
    if is_bot_session(session_id):
        return bot_id_from_session(session_id) == bid
    return bot_can_read_main_memory()


def _bot_lcm_summary_allowed(engine: object, node: object, _seen: set[str] | None = None) -> bool:
    """Return True iff the active run (owner or bot) may inspect or expand *node*."""
    from prometheus.engine.tool_context import (
        active_bot_id,
        bot_can_read_main_memory,
        is_bot_run_context,
    )

    if not is_bot_run_context():
        return True
    if active_bot_id() is None:
        return False

    sessions: list[str] = []
    node_id = getattr(node, "id", None)
    summary_store = getattr(engine, "summary_store", None)
    conv_store = getattr(engine, "conversation_store", None)

    if node_id and summary_store is not None and hasattr(summary_store, "_conn"):
        try:
            row = summary_store._conn.execute(
                "SELECT session_id FROM lcm_summaries WHERE id = ?",
                (node_id,),
            ).fetchone()
            if row is not None and row["session_id"]:
                sessions.append(str(row["session_id"]))
        except Exception:
            pass

    source_ids = getattr(node, "source_message_ids", None) or ()
    if conv_store is not None and source_ids:
        for mid in source_ids:
            try:
                msg = conv_store.get_by_id(mid)
                if msg is not None and getattr(msg, "session_id", None):
                    sessions.append(str(msg.session_id))
            except Exception:
                pass

    if sessions:
        return all(_bot_lcm_session_allowed(s) for s in sessions)

    # Higher-depth summary with no direct session_id or source messages: inspect child summaries.
    parent_ids = getattr(node, "parent_ids", None) or ()
    if parent_ids and summary_store is not None:
        seen = set() if _seen is None else _seen
        if node_id:
            seen.add(str(node_id))
        checked_any = False
        for child_id in parent_ids:
            if str(child_id) in seen:
                continue
            try:
                child = summary_store.get_by_id(child_id)
            except Exception:
                child = None
            if child is not None:
                checked_any = True
                if not _bot_lcm_summary_allowed(engine, child, seen):
                    return False
        if checked_any:
            return True

    # Unattributed summary: isolated bots fail closed, read_main internal bots may read.
    return bot_can_read_main_memory()


def _bot_lcm_search_kwargs(requested_session_id: str | None) -> tuple[bool, dict[str, object]]:
    """Return ``(allowed, extra_kwargs)`` for ``conv_store.search`` / ``summary_store.search``.

    When ``allowed`` is False, the caller MUST return empty results immediately without querying.
    """
    from prometheus.engine.tool_context import (
        active_bot_id,
        bot_can_read_main_memory,
        is_bot_run_context,
    )

    if not is_bot_run_context():
        return True, {}
    bid = active_bot_id()
    if bid is None:
        return False, {}
    if requested_session_id is not None:
        if not _bot_lcm_session_allowed(requested_session_id):
            return False, {}
        return True, {}
    if bot_can_read_main_memory():
        return True, {"allow_bot_id": bid}
    return True, {"bot_id": bid}


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

class LCMGrepInput(BaseModel):
    """Arguments for the LCM grep tool."""

    query: str = Field(description="Full-text search query")
    session_id: str | None = Field(
        default=None,
        description="Restrict search to a specific session (omit for all sessions)",
    )
    search_target: Literal["messages", "summaries", "both"] = Field(
        default="both",
        description="Search messages, summaries, or both",
    )
    limit: int = Field(default=20, ge=1, le=200, description="Max results to return")


class LCMGrepTool(BaseTool):
    """Full-text search across LCM conversation messages and summaries."""

    name = "lcm_grep"
    description = (
        "Search conversation history and summaries using FTS5 full-text search. "
        "Returns matching messages and/or summary nodes ranked by relevance."
    )
    input_model = LCMGrepInput
    find_me = ("search conversation history", "full-text search past messages")

    def is_read_only(self, arguments: LCMGrepInput) -> bool:
        return True

    async def execute(
        self, arguments: LCMGrepInput, context: ToolExecutionContext
    ) -> ToolResult:
        try:
            engine = _get_engine()
        except RuntimeError as exc:
            return ToolResult(output=str(exc), is_error=True)

        allowed, bot_kwargs = _bot_lcm_search_kwargs(arguments.session_id)
        if not allowed:
            return ToolResult(output="(no matches)")

        results: list[str] = []

        # --- Search messages ---
        if arguments.search_target in ("messages", "both"):
            try:
                conv_store = engine.conversation_store
                messages = conv_store.search(
                    arguments.query,
                    session_id=arguments.session_id,
                    limit=arguments.limit,
                    **bot_kwargs,
                )
                for msg in messages:
                    if not _bot_lcm_session_allowed(getattr(msg, "session_id", None)):
                        continue
                    header = (
                        f"[message] id={msg.message_id} "
                        f"session={msg.session_id} "
                        f"role={msg.role} turn={msg.turn_index}"
                    )
                    snippet = msg.content[:300]
                    if len(msg.content) > 300:
                        snippet += "..."
                    results.append(f"{header}\n  {snippet}")
            except AttributeError as exc:
                # Defense in depth: LCMEngine exposes conversation_store as a
                # public property now, but this branch historically masked
                # the missing-attribute bug as a silent error string. If it
                # ever regresses, surface a warning in the daemon log
                # instead of letting it rot.
                log.warning(
                    "lcm_grep message-search: AttributeError on LCM engine — "
                    "likely contract drift with LCMEngine.conversation_store. "
                    "Error: %s", exc,
                )
                results.append(f"[message search error] {exc}")
            except Exception as exc:
                results.append(f"[message search error] {exc}")

        # --- Search summaries ---
        if arguments.search_target in ("summaries", "both"):
            try:
                summary_store = engine.summary_store
                if hasattr(summary_store, "search"):
                    summaries = summary_store.search(
                        arguments.query,
                        session_id=arguments.session_id,
                        limit=arguments.limit,
                        **bot_kwargs,
                    )
                    for node in summaries:
                        if not _bot_lcm_summary_allowed(engine, node):
                            continue
                        header = (
                            f"[summary] id={node.id} "
                            f"depth={node.depth} "
                            f"sources={len(node.source_message_ids)} "
                            f"leaf={node.is_leaf}"
                        )
                        snippet = node.summary_text[:300]
                        if len(node.summary_text) > 300:
                            snippet += "..."
                        results.append(f"{header}\n  {snippet}")
                else:
                    results.append("[summary search] summary store does not support FTS yet")
            except AttributeError as exc:
                # Same defense-in-depth as the message-search branch above.
                log.warning(
                    "lcm_grep summary-search: AttributeError on LCM engine — "
                    "likely contract drift with LCMEngine.summary_store. "
                    "Error: %s", exc,
                )
                results.append(f"[summary search error] {exc}")
            except Exception as exc:
                results.append(f"[summary search error] {exc}")

        if not results:
            return ToolResult(output="(no matches)")

        header = f"Found {len(results)} result(s) for query: {arguments.query!r}\n"
        return ToolResult(output=header + "\n\n".join(results))
