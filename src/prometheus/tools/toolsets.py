"""Tool groups ("toolsets"): which groups of tools a chat's NEXT run is offered (``GET /api/sessions/{id}/toolsets``).

WHAT A GROUP IS
---------------
A name for tools that do one kind of thing, so a client can say "this chat can use the web, not the shell" without
listing fifty tool names. :data:`FIRST_PARTY` is the one map from a registered tool name to its group, and every tool
belongs to exactly one: ``tests/test_session_toolsets.py`` fails when the registry the daemon builds holds a tool no
group names, so a new tool cannot fall outside. An MCP server's tools are one group per server, ``mcp:<server name>``.
A tool the map does not know at run time (a plugin) lands in ``other`` rather than nowhere.

WHAT "ENABLED" MEANS
--------------------
``enabled`` is what the next run of that chat will be offered, decided by the run's own rules, not a copy of them:
:func:`compute` builds the loop context the chat's next turn would run on (``web/toolsets_routes.py``: the bridge's
own ``_turn_context``, so a voice-marked device's capability profile and a held device's profile apply exactly as
they would) and asks ``engine.agent_loop.resolve_run_advertisement``, the function ``run_loop`` itself calls at run
start. A tool is enabled when it is registered and ``config.profiles.profile_permits`` lets that run's profile call
it. Two things change how a tool is DESCRIBED to the model and never whether the run may use it, so neither turns a
tool off here: deferred loading (a deferred tool is sent as a skeleton, or found through ``tool_search``) and a
profile's ``max_tool_schemas`` (a context budget). The permission mode changes whether a call asks first, never
what is offered. A group is enabled when any of its tools is; ``reason`` says, in a sentence, why a group is off.

WHAT IS NEVER IN THE ANSWER
---------------------------
Tool names, labels and the read-only flag only. No arguments or schemas, no paths, no commands, no environment, and
no MCP server address or error detail (a failed server's detail can carry its command line): a server that is not
connected says only that. A profile's name is in a reason only for the operator.

Source: novel code for Prometheus, 2026-11-30.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

#: What every answer says about when it applies: the groups are fixed when a run starts, never mid-run.
APPLIES = "next run start"

#: The tool-name prefix of a registered MCP tool (``mcp/names.py``).
MCP_PREFIX = "mcp__"


@dataclass(frozen=True)
class Group:
    """One first-party group: its id, its label, its tools, and why it has none on a daemon that registered none."""

    id: str
    label: str
    tools: tuple[str, ...]
    absent: str = "none of these tools are registered on this daemon"


#: The first-party groups, in the order an answer lists them. Every name the daemon registers is in exactly one.
FIRST_PARTY: tuple[Group, ...] = (
    Group("files", "Files", ("read_file", "write_file", "edit_file", "grep", "glob", "notebook_edit")),
    Group("shell", "Shell", ("bash",)),
    Group("tasks", "Background tasks",
          ("task_create", "task_get", "task_list", "task_update", "task_stop", "task_output")),
    Group("cron", "Scheduled jobs", ("cron_create", "cron_list", "cron_delete")),
    Group("web", "Web", ("web_search", "web_fetch", "download_file", "youtube_transcript", "browser")),
    Group("memory", "Memory and wiki",
          ("memory", "lcm_grep", "lcm_expand", "lcm_describe", "lcm_expand_query",
           "wiki_query", "wiki_compile", "wiki_lint", "vault_search", "vault_read"),
          absent="memory is switched off on this daemon"),
    Group("messaging", "Messaging", ("message",)),
    Group("media", "Media", ("tts", "image_generate", "video_generate", "dashboard")),
    Group("agents", "Agents and sessions", ("agent", "sessions_list", "sessions_send", "sessions_spawn")),
    Group("planning", "Planning and questions", ("todo_write", "ask_user")),
    Group("skills", "Skills and tool search", ("skill", "tool_search")),
    Group("coding", "Code intelligence", ("lsp",),
          absent="code intelligence is off on this daemon (lsp.enabled)"),
    Group("symbiote", "GitHub research",
          ("github_search", "symbiote_scout", "symbiote_harvest", "symbiote_graft", "symbiote_status")),
    Group("system", "System status", ("sentinel_status", "anatomy", "audit_query", "mcp_status")),
)

#: Tools registered under a name no group knows (a plugin): listed here rather than dropped.
OTHER = Group("other", "Other tools", ())

#: Tool name -> group id, for the first-party groups.
GROUP_OF: dict[str, str] = {name: g.id for g in FIRST_PARTY for name in g.tools}

assert len(GROUP_OF) == sum(len(g.tools) for g in FIRST_PARTY), "a tool is named by two groups"


def group_of(tool: Any) -> str:
    """The group id of a registered tool: its first-party group, ``mcp:<server>``, or ``other``."""
    name = str(getattr(tool, "name", ""))
    if name in GROUP_OF:
        return GROUP_OF[name]
    server = getattr(tool, "server_name", None)
    if isinstance(server, str) and server:
        return f"mcp:{server}"
    return OTHER.id


@dataclass(frozen=True)
class McpServer:
    """What the answer needs to know about one configured MCP server, and nothing else."""

    name: str
    #: The server's own ``enabled`` switch (prometheus.yaml or the store).
    configured_on: bool = True
    #: The runtime's state: ``connected`` | ``failed`` | ``pending`` | ``disabled``; None when there is no runtime,
    #: or the runtime has no status for it.
    state: str | None = None
    #: Tools the server offers, and how many ``allowed_tools`` let through (its catalog entry); None when unknown.
    offered: int | None = None
    allowed: int | None = None


def mcp_servers(definitions: Iterable[tuple[str, dict]], runtime: Any | None) -> list[McpServer]:
    """One :class:`McpServer` per configured server, from the definitions (``/api/mcp/servers``'s source) and the
    live runtime. A server the runtime knows that no definition names is listed too."""
    statuses: dict[str, str] = {}
    catalog: dict[str, Any] = {}
    if runtime is not None:
        try:
            statuses = {s.name: s.state for s in runtime.list_statuses()}
            catalog = dict(runtime.get_catalog().servers)
        except Exception:  # noqa: BLE001 - a broken runtime reads as "no state", never as a crash
            statuses, catalog = {}, {}
    out: list[McpServer] = []
    seen: set[str] = set()
    for name, definition in definitions:
        if name in seen:
            continue
        seen.add(name)
        entry = catalog.get(name)
        out.append(McpServer(
            name=name,
            configured_on=bool((definition or {}).get("enabled", True)) if isinstance(definition, dict) else True,
            state=statuses.get(name) if runtime is not None else None,
            offered=getattr(entry, "tool_count", None),
            allowed=getattr(entry, "allowed_count", None),
        ))
    for name, state in statuses.items():
        if name not in seen:
            seen.add(name)
            entry = catalog.get(name)
            out.append(McpServer(name=name, state=state, offered=getattr(entry, "tool_count", None),
                                 allowed=getattr(entry, "allowed_count", None)))
    return out


#: How a reason names a voice origin (permissions/origins.py).
_ORIGIN_WORDS = {"voice_box": "voice box", "android_ptt": "push-to-talk device", "ios_ptt": "push-to-talk device",
                 "glasses": "glasses device"}


def _profile_reason(profile: Any, *, show_names: bool) -> str:
    """Why a group the run's profile leaves out is off, in a sentence."""
    name = str(getattr(profile, "name", "") or "")
    if name.startswith("origin:"):
        what = _ORIGIN_WORDS.get(name.split(":", 1)[1], "voice device")
        return f"this chat's device is marked as a {what}, and that leaves these tools out"
    held = bool(getattr(profile, "held", False))
    if not (show_names and name):
        return ("this chat's device is held to a profile that leaves these tools out" if held
                else "this chat's profile leaves these tools out")
    if held:
        return f"this chat's device is held to profile {name!r}, which leaves these tools out"
    return f"this chat's profile {name!r} leaves these tools out"


def _mcp_reason(server: McpServer, *, runtime_present: bool) -> str | None:
    """Why an MCP server's group has no tools a run could use, or None when the server is connected with tools."""
    if not server.configured_on or server.state == "disabled":
        return "server is turned off"
    if not runtime_present:
        return "MCP is not running on this daemon"
    if server.state == "pending":
        return "server is still connecting"
    if server.state == "failed":
        return "server failed to connect"
    if server.state != "connected":
        return "server not connected"
    if server.offered and server.allowed == 0:
        return "none of its tools are in allowed_tools"
    return None


def compute(
    session_id: str,
    turn_context: Any,
    *,
    mcp: Iterable[McpServer] = (),
    mcp_runtime_present: bool = False,
    show_profile_names: bool = False,
) -> dict[str, Any]:
    """The answer for ``GET /api/sessions/{session_id}/toolsets``.

    *turn_context* is the loop context the chat's next turn would run on (the bridge's ``_turn_context``); its
    ``tool_registry`` is what is registered and ``resolve_run_advertisement`` decides the profile the run is limited
    to. *mcp* is every configured MCP server (:func:`mcp_servers`).
    """
    from prometheus.config.profiles import profile_permits
    from prometheus.engine.agent_loop import resolve_run_advertisement
    from prometheus.tools.base import declared_read_only

    registry = getattr(turn_context, "tool_registry", None)
    tools: list[Any] = list(registry.list_tools()) if registry is not None else []
    adv = resolve_run_advertisement(
        turn_context, tools_enabled=True, effective_session_id=session_id, quiet=True,
    )
    profile = adv.profile

    members: dict[str, list[dict[str, Any]]] = {}
    for tool in sorted(tools, key=lambda t: str(t.name)):
        name = str(tool.name)
        members.setdefault(group_of(tool), []).append({
            "name": name,
            "read_only": declared_read_only(tool),
            "enabled": profile_permits(profile, name),  # type: ignore[arg-type]
        })

    def _group(gid: str, label: str, source: str, entries: list[dict[str, Any]], absent: str | None) -> dict:
        on = any(e["enabled"] for e in entries)
        if on:
            reason = None
        elif not entries:
            reason = absent or "none of these tools are registered on this daemon"
        else:
            reason = _profile_reason(profile, show_names=show_profile_names)
        return {"id": gid, "label": label, "enabled": on, "source": source, "tools": entries, "reason": reason}

    groups = [_group(g.id, g.label, "default", members.pop(g.id, []), g.absent) for g in FIRST_PARTY]
    for server in sorted(mcp, key=lambda s: s.name):
        gid = f"mcp:{server.name}"
        entries = members.pop(gid, [])
        down = _mcp_reason(server, runtime_present=mcp_runtime_present)
        if down is not None:
            # A server that is down cannot answer a call, so its tools are off even where the registry still holds
            # them (one whose probe failed after it connected): offering a tool that can only fail is not offering it.
            for e in entries:
                e["enabled"] = False
            groups.append({"id": gid, "label": f"{server.name} (MCP)", "enabled": False, "source": "mcp",
                           "tools": entries, "reason": down})
        else:
            groups.append(_group(gid, f"{server.name} (MCP)", "mcp", entries, "server offers no tools"))
    # MCP tools whose server no definition or status names (a test double, a server removed mid-flight).
    for gid in sorted(k for k in members if k.startswith("mcp:")):
        name = gid.split(":", 1)[1]
        groups.append(_group(gid, f"{name} (MCP)", "mcp", members.pop(gid), "server offers no tools"))
    if members.get(OTHER.id):
        groups.append(_group(OTHER.id, OTHER.label, "default", members.pop(OTHER.id), None))
    return {"session_id": session_id, "applies": APPLIES, "groups": groups}
