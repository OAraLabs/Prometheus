"""Tool classification for Bot memory isolation (WP-X.48 / B-2, B-3).

Modeled on :mod:`prometheus.web.route_access`: every registered tool in
Prometheus MUST be classified exactly once into one of three disjoint sets:

* :data:`MAIN_MEMORY_TOOLS` — tools that read or write main memory
  (``MEMORY.md``, ``USER.md``, ``memory.db``, the Prometheus wiki, LCM
  history/summaries, the Brain Vault, or cross-session/task listings). Every
  tool here MUST check :func:`prometheus.engine.tool_context.is_bot_run_context`
  (directly or via a shared bot-confinement helper) and confine bot runs to
  the bot's own namespace (or read-only main access for ``memory: read_main``
  internal bots; never main writes; fail closed on malformed ``bot:`` ids).
* :data:`PATH_SCOPED_TOOLS` — filesystem/shell tools (``bash`` plus every tool
  carrying a path argument in :data:`prometheus.permissions.tool_paths.TOOL_PATH_PARAM`)
  whose access to owner state is decided by **path** (via
  :func:`prometheus.permissions.checker.bot_owner_state_denial`, directory-walk
  pruning in ``grep``/``glob``, and Linux ``bwrap`` outside-agent confinement /
  macOS refusal in ``bash``), rather than by tool name alone.
* :data:`MEMORY_NEUTRAL_TOOLS` — tools that neither read/write the owner's
  persistent memory/wiki/LCM stores nor accept filesystem paths. Note: child-run
  and scheduling tools (``agent``, ``cron_create``, ``cron_delete``, ``cron_list``,
  ``sessions_spawn``, ``task_create``) enforce separate bot-confinement propagation
  or refusal rules, and ``sessions_send`` enforces B-6 (no bot-to-bot messaging).

The ratchet test ``test_b2_every_registered_tool_is_classified_once_for_bot_memory_isolation``
builds the real tool registry and fails whenever a new tool is registered
without being classified here, whenever a tool appears in more than one set,
or whenever a tool in ``TOOL_PATH_PARAM`` is missing from ``PATH_SCOPED_TOOLS``.
"""

from __future__ import annotations

#: Tools that read or write main memory / wiki / LCM / vault / audit / session & task listings
#: and MUST enforce bot context isolation in code.
MAIN_MEMORY_TOOLS: frozenset[str] = frozenset({
    "audit_query",
    "lcm_describe",
    "lcm_expand",
    "lcm_expand_query",
    "lcm_grep",
    "memory",
    "sessions_list",
    "task_get",
    "task_list",
    "task_output",
    "task_stop",
    "task_update",
    "vault_read",
    "vault_search",
    "wiki_compile",
    "wiki_lint",
    "wiki_query",
})

#: Tools that operate on filesystem paths or run a shell command: bot access is
#: decided by path (``SecurityGate`` + ``bot_owner_state_denial`` + tree-walk
#: pruning + ``bash`` Linux bwrap confinement / macOS refusal), never by tool
#: name alone. Every tool in ``TOOL_PATH_PARAM`` MUST be listed here.
PATH_SCOPED_TOOLS: frozenset[str] = frozenset({
    "bash",
    "bb_merge",
    "download_file",
    "edit_file",
    "glob",
    "grep",
    "image_generate",
    "lsp",
    "notebook_edit",
    "read_file",
    "task_create",
    "tts",
    "video_generate",
    "write_file",
    "youtube_transcript",
})

#: Registered tools that neither access the owner's persistent memory/wiki/LCM
#: stores nor accept filesystem paths.
MEMORY_NEUTRAL_TOOLS: frozenset[str] = frozenset({
    # Agent delegation, messaging, session dispatch, cron, scratchpad
    "agent",
    "ask_user",
    "cron_create",
    "cron_delete",
    "cron_list",
    "message",
    "sessions_send",
    "sessions_spawn",
    "todo_write",
    # Web, browser, visualization
    "browser",
    "dashboard",
    "web_fetch",
    "web_search",
    # Discovery, skills, diagnostics, symbiote, MCP
    "anatomy",
    "github_search",
    "mcp_status",
    "sentinel_status",
    "skill",
    "symbiote_graft",
    "symbiote_harvest",
    "symbiote_scout",
    "symbiote_status",
    "tool_search",
})


def bot_task_allowed(task: object) -> bool:
    """Return True iff the active run (owner or bot) may inspect, read, or mutate *task*.

    In a bot run (``is_bot_run_context()``), ONLY tasks whose ``session_id`` belongs to
    the exact active bot id are visible or controllable. Malformed ``bot:`` runs see nothing.
    """
    from prometheus.engine.tool_context import active_bot_id, is_bot_run_context
    from prometheus.memory.session_kind import bot_id_from_session

    if not is_bot_run_context():
        return True
    bid = active_bot_id()
    if bid is None:
        return False
    return bot_id_from_session(getattr(task, "session_id", None)) == bid
