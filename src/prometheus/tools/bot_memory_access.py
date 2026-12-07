"""Tool classification for Bot memory isolation (WP-X.48 / B-2, B-3).

Modeled on :mod:`prometheus.web.route_access`: every registered tool in
Prometheus MUST be classified exactly once into either:

* :data:`MAIN_MEMORY_TOOLS` — tools that read or write main memory
  (``MEMORY.md``, ``USER.md``, ``memory.db``, the Prometheus wiki, LCM
  history/summaries, the Brain Vault, or cross-session listings). Every tool
  here MUST check :func:`prometheus.engine.tool_context.is_bot_run_context`
  (directly or via a shared bot-confinement helper) and confine bot runs to
  the bot's own namespace (or read-only main access for ``memory: read_main``
  internal bots; never main writes; fail closed on malformed ``bot:`` ids).
* :data:`MEMORY_NEUTRAL_TOOLS` — tools that do not read or write the owner's
  persistent memory, wiki, or LCM stores.

The ratchet test ``test_b2_every_registered_tool_is_classified_once_for_bot_memory_isolation``
builds the real tool registry and fails whenever a new tool is registered
without being classified here, or whenever a tool appears in both sets.
"""

from __future__ import annotations

#: Tools that read or write main memory / wiki / LCM / vault / session & task listings
#: and MUST enforce bot context isolation in code.
MAIN_MEMORY_TOOLS: frozenset[str] = frozenset({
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

#: Registered tools that do not access the owner's persistent memory, wiki, or
#: LCM stores (filesystem/shell/web/task-creation/delegation/media/system utilities).
#: Note: filesystem & shell tools are bounded by the bot's workspace & SecurityGate;
#: ``sessions_send`` enforces the separate B-6 no-bot-to-bot messaging rule.
MEMORY_NEUTRAL_TOOLS: frozenset[str] = frozenset({
    # Core filesystem, search, shell, notebook, code
    "bash",
    "edit_file",
    "glob",
    "grep",
    "lsp",
    "notebook_edit",
    "read_file",
    "write_file",
    # Agent delegation, messaging, session dispatch, task creation, cron, blackboard
    "agent",
    "ask_user",
    "bb_merge",
    "cron_create",
    "cron_delete",
    "cron_list",
    "message",
    "sessions_send",
    "sessions_spawn",
    "task_create",
    "todo_write",
    # Web, browser, media, visualization
    "browser",
    "dashboard",
    "download_file",
    "image_generate",
    "tts",
    "video_generate",
    "web_fetch",
    "web_search",
    "youtube_transcript",
    # Discovery, skills, diagnostics, symbiote, MCP, audit
    "anatomy",
    "audit_query",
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
