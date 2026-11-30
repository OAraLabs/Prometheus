"""``GET /api/sessions/{session_id}/toolsets`` — which tool groups a chat's NEXT run is offered (Beacon's R1).

THE RULE
--------
* The operator (the global token or an owner device) reads any session's groups; a scoped device reads its OWN
  sessions' and gets the same ``404 unknown session`` for another's as for one that does not exist; no credential is
  a 401. The ``toolsets`` capability is in ``server_capabilities``.
* Every registered tool is in exactly one group (``tools/toolsets.py``'s map, checked here against the registry the
  daemon builds), and every MCP server is a group of its own, ``mcp:<name>``.
* ``enabled`` is what the next run is offered, by the run's own rules: the far side here is the provider request
  ``run_loop`` sends on that same turn context. A voice-marked or held device's session shows only its profile's
  tools on; the rest carry a reason.
* No arguments, schemas, paths, commands or environment in the answer, and no MCP server's error detail.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")

from prometheus.__main__ import create_tool_registry  # noqa: E402
from prometheus.config.profiles import ActiveProfileState, ProfileStore  # noqa: E402
from prometheus.context.dynamic_tools import DynamicToolLoader  # noqa: E402
from prometheus.engine.agent_loop import LoopContext, run_loop  # noqa: E402
from prometheus.engine.messages import ConversationMessage, TextBlock  # noqa: E402
from prometheus.engine.usage import UsageSnapshot  # noqa: E402
from prometheus.mcp.adapter import McpToolAdapter  # noqa: E402
from prometheus.mcp.types import (  # noqa: E402
    McpCatalogTool,
    McpConnectionStatus,
    McpServerCatalog,
    McpToolCatalog,
)
from prometheus.permissions.origins import capability_profile  # noqa: E402
from prometheus.providers.base import (  # noqa: E402
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
    ModelProvider,
)
from prometheus.tools import toolsets  # noqa: E402
from prometheus.web.toolsets_routes import next_run_context  # noqa: E402
from tests.support.device_world import World  # noqa: E402

SECRET_COMMAND = "secret-mcp-launcher-7f3a"
SECRET_ARG = "tok-a91c-never-on-the-wire"
SECRET_DETAIL = "spawn /opt/hidden/bin/mcp-thing --api-key sk-should-not-leak failed"


class _RecordingProvider(ModelProvider):
    """One text round; records every request (the far side is the request)."""

    def __init__(self) -> None:
        self.requests: list[ApiMessageRequest] = []

    async def stream_message(self, request: ApiMessageRequest):
        self.requests.append(request)
        msg = ConversationMessage(role="assistant", content=[TextBlock(text="ok")])
        yield ApiTextDeltaEvent(text="ok")
        yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(), stop_reason="stop")


class _FakeMcpRuntime:
    """The two reads the route makes of a live MCP runtime."""

    def __init__(self, statuses: list[McpConnectionStatus], catalog: McpToolCatalog) -> None:
        self._statuses = statuses
        self._catalog = catalog

    def list_statuses(self) -> list[McpConnectionStatus]:
        return list(self._statuses)

    def get_catalog(self) -> McpToolCatalog:
        return self._catalog

    def list_tools(self) -> list[McpCatalogTool]:
        return list(self._catalog.tools)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "config"))
    (tmp_path / "data").mkdir()
    (tmp_path / "config").mkdir()


def _wire(w: World, tmp_path, provider: ModelProvider | None = None) -> ActiveProfileState:
    """Give the world's bridge the loop context the daemon builds: the real registry, loader and profile state."""
    registry = create_tool_registry({})
    state = ActiveProfileState(ProfileStore(custom_dir=tmp_path / "profiles"), "full")
    state.session_hold = w.devices.session_hold
    state.session_lookup = w.lcm.get_session_profile     # as the daemon wires it (daemon.py)
    w.bridge.loop_context = LoopContext(
        provider=provider or MagicMock(),
        model="test",
        system_prompt="BASE",
        max_tokens=64,
        tool_registry=registry,
        tool_loader=DynamicToolLoader(registry, {}),
        session_id="web",
        profile_resolver=state.get,
    )
    return state


@pytest.fixture
def w(tmp_path) -> World:
    world = World(tmp_path)
    _wire(world, tmp_path)
    return world


def _groups(body: dict) -> dict[str, dict]:
    return {g["id"]: g for g in body["groups"]}


def _enabled_tools(body: dict) -> set[str]:
    return {t["name"] for g in body["groups"] for t in g["tools"] if t["enabled"]}


# ── who may call ────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_operator_reads_a_sessions_groups(w):
    sid = w.operator_session()
    r = w.call("op", "GET", f"/api/sessions/{sid}/toolsets")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["session_id"] == sid
    assert body["applies"] == "next run start"
    groups = _groups(body)
    assert groups["shell"]["enabled"] is True and groups["shell"]["reason"] is None
    assert groups["files"]["source"] == "default"
    assert {"name": "read_file", "read_only": True, "enabled": True} in groups["files"]["tools"]
    assert {"name": "write_file", "read_only": False, "enabled": True} in groups["files"]["tools"]
    assert r.headers.get("cache-control") == "no-store"


def test_an_owner_device_reads_any_sessions_groups(w):
    owner = w.devices.mint_owner("Beacon on this Mac", "macos", by="test")
    sid = w.device_session("a")
    r = w.client.get(f"/api/sessions/{sid}/toolsets", headers={"Authorization": f"Bearer {owner['token']}"})
    assert r.status_code == 200, r.text
    assert _groups(r.json())["shell"]["enabled"] is True


def test_a_scoped_device_reads_its_own_session(w):
    sid = w.device_session("a")
    r = w.call("a", "GET", f"/api/sessions/{sid}/toolsets")
    assert r.status_code == 200, r.text
    assert r.json()["session_id"] == sid


def test_a_scoped_device_gets_the_404_of_none_for_another_devices_session(w):
    sid = w.device_session("a")
    r = w.call("b", "GET", f"/api/sessions/{sid}/toolsets")
    assert r.status_code == 404
    assert r.json() == {"error": "unknown session"}


def test_a_scoped_device_gets_the_404_of_none_for_an_operator_session(w):
    sid = w.operator_session()
    r = w.call("a", "GET", f"/api/sessions/{sid}/toolsets")
    assert r.status_code == 404
    assert r.json() == {"error": "unknown session"}


def test_no_credential_is_refused(w):
    sid = w.operator_session()
    r = w.client.get(f"/api/sessions/{sid}/toolsets")
    assert r.status_code == 401
    assert "groups" not in r.text


def test_an_unknown_session_matches_the_sibling_reads(w):
    """Like GET /api/sessions/{id}/profile and /workspace: the operator is answered for an id nobody has used (what a
    new chat under it would be offered); a scoped device gets the 404 it gets for any session not its own."""
    r = w.call("op", "GET", "/api/sessions/web:never-used/toolsets")
    assert r.status_code == 200, r.text
    assert _groups(r.json())["shell"]["enabled"] is True
    r = w.call("a", "GET", "/api/sessions/web:never-used/toolsets")
    assert r.status_code == 404
    assert r.json() == {"error": "unknown session"}


def test_no_agent_loop_is_a_503(tmp_path):
    world = World(tmp_path)          # its bridge has no loop context
    r = world.call("op", "GET", "/api/sessions/web:x/toolsets")
    assert r.status_code == 503
    assert r.json()["kind"] == "unavailable"


def test_the_route_is_open_to_a_scoped_device_and_classified_once():
    from prometheus.web.route_access import OPERATOR_ONLY, SCOPED_ALLOWED

    route = ("GET", "/api/sessions/{session_id}/toolsets")
    assert route in SCOPED_ALLOWED
    assert route not in OPERATOR_ONLY


def test_the_capability_is_advertised(w):
    assert "toolsets" in w.bridge._server_capabilities()


# ── groups ──────────────────────────────────────────────────────────────────────────────────────────────────────


def _daemon_registry():
    """Every tool the daemon can register into a chat's registry: create_tool_registry, plus the ones it adds when
    their subsystem is on (the audit log, lsp, the MCP status tool)."""
    from prometheus.tools.builtin.audit_query import AuditQueryTool
    from prometheus.tools.builtin.lsp import LSPTool
    from prometheus.tools.builtin.mcp_status import McpStatusTool

    registry = create_tool_registry({})
    registry.register(AuditQueryTool(MagicMock()))
    registry.register(LSPTool())
    registry.register(McpStatusTool(MagicMock()))
    return registry


def test_every_registered_tool_is_in_exactly_one_first_party_group():
    """A new tool must be given a group on purpose: one no group names fails here (and would land in "other")."""
    names = {t.name for t in _daemon_registry().list_tools()}
    ungrouped = sorted(n for n in names if n not in toolsets.GROUP_OF)
    assert not ungrouped, f"registered tools with no group in tools/toolsets.py: {ungrouped}"
    named = [n for g in toolsets.FIRST_PARTY for n in g.tools]
    assert len(named) == len(set(named)), "a tool is named by two groups"
    stale = sorted(set(named) - names)
    assert not stale, f"groups name tools the daemon never registers: {stale}"


def test_the_answer_lists_every_registered_tool_once(w):
    sid = w.operator_session()
    body = w.call("op", "GET", f"/api/sessions/{sid}/toolsets").json()
    listed = [t["name"] for g in body["groups"] for t in g["tools"]]
    registered = sorted(t.name for t in w.bridge.loop_context.tool_registry.list_tools())
    assert sorted(listed) == registered
    assert len(listed) == len(set(listed))
    assert "other" not in _groups(body), "every registered tool has a first-party group"
    ids = [g["id"] for g in body["groups"]]
    assert ids[: len(toolsets.FIRST_PARTY)] == [g.id for g in toolsets.FIRST_PARTY]


def test_a_group_with_nothing_registered_is_off_and_says_why(w):
    sid = w.operator_session()
    coding = _groups(w.call("op", "GET", f"/api/sessions/{sid}/toolsets").json())["coding"]
    assert coding["enabled"] is False and coding["tools"] == []
    assert "lsp.enabled" in coding["reason"]


def test_a_tool_no_group_knows_lands_in_other_not_nowhere(w):
    from pydantic import BaseModel

    from prometheus.tools.base import BaseTool, ToolResult

    class _PluginInput(BaseModel):
        pass

    class _Plugin(BaseTool):
        name = "plugin_thing"
        description = "a plugin"
        input_model = _PluginInput

        async def execute(self, arguments, context):
            return ToolResult(output="")

    w.bridge.loop_context.tool_registry.register(_Plugin())
    sid = w.operator_session()
    other = _groups(w.call("op", "GET", f"/api/sessions/{sid}/toolsets").json())["other"]
    assert other["enabled"] is True
    assert [t["name"] for t in other["tools"]] == ["plugin_thing"]


# ── enabled follows the run's own rules ─────────────────────────────────────────────────────────────────────────


def _what_run_loop_sends(w: World, sid: str, tmp_path) -> set[str]:
    """The tool names the provider request carries for the next run of *sid*, on the very turn context the route
    reads (the far side: what the model is actually offered)."""
    provider = _RecordingProvider()
    ctx = next_run_context(w.bridge, sid, w.devices)
    ctx = dataclasses.replace(ctx, provider=provider)

    async def _go():
        async for _e, _u in run_loop(ctx, [ConversationMessage.from_user_text("go")], session_id=sid):
            pass

    asyncio.run(_go())
    return {t["name"] for t in provider.requests[0].tools}


def test_a_voice_box_devices_session_shows_only_its_capability_set(w, tmp_path):
    sid = w.device_session("a")
    assert w.devices.set_origin(w.a["id"], "voice_box", by="test")
    body = w.call("a", "GET", f"/api/sessions/{sid}/toolsets").json()
    groups = _groups(body)

    allowed = set(capability_profile("voice_box").tools)
    registered = {t.name for t in w.bridge.loop_context.tool_registry.list_tools()}
    assert _enabled_tools(body) == allowed & registered
    assert _enabled_tools(body) == _what_run_loop_sends(w, sid, tmp_path), "the route and the run disagree"

    assert groups["shell"]["enabled"] is False
    assert groups["shell"]["reason"] == "this chat's device is marked as a voice box, and that leaves these tools out"
    assert groups["files"]["enabled"] is True and groups["files"]["reason"] is None   # read_file, grep, glob
    files = {t["name"]: t["enabled"] for t in groups["files"]["tools"]}
    assert files["read_file"] is True and files["write_file"] is False
    assert groups["messaging"]["enabled"] is False    # a voice box gets no messaging; a PTT device would


def test_a_held_devices_session_shows_only_its_profiles_groups(w, tmp_path):
    sid = w.device_session("a")
    assert w.devices.set_profile(w.a["id"], "research", by="test")
    body = w.call("op", "GET", f"/api/sessions/{sid}/toolsets").json()
    groups = _groups(body)

    research = set(ProfileStore(custom_dir=tmp_path / "profiles").get("research").tools)
    registered = {t.name for t in w.bridge.loop_context.tool_registry.list_tools()}
    assert _enabled_tools(body) == research & registered
    assert _enabled_tools(body) == _what_run_loop_sends(w, sid, tmp_path), "the route and the run disagree"

    for off in ("shell", "web", "tasks", "cron", "messaging", "media"):
        assert groups[off]["enabled"] is False, off
        # The operator is told which profile; the reason is a sentence the phone shows verbatim.
        assert groups[off]["reason"] == "this chat's device is held to profile 'research', which leaves these tools out"
    assert groups["memory"]["enabled"] is True and groups["memory"]["reason"] is None


def test_a_scoped_device_is_not_told_its_profiles_name(w):
    sid = w.device_session("a")
    assert w.devices.set_profile(w.a["id"], "research", by="test")
    shell = _groups(w.call("a", "GET", f"/api/sessions/{sid}/toolsets").json())["shell"]
    assert shell["reason"] == "this chat's device is held to a profile that leaves these tools out"
    assert "research" not in shell["reason"]


def test_a_session_bound_profile_limits_the_operators_session_too(w, tmp_path):
    sid = w.operator_session("telegram:42")
    w.lcm.set_session_profile(sid, "coder")
    body = w.call("op", "GET", f"/api/sessions/{sid}/toolsets").json()
    assert _groups(body)["web"]["enabled"] is False
    assert _groups(body)["web"]["reason"] == "this chat's profile 'coder' leaves these tools out"
    assert _enabled_tools(body) == _what_run_loop_sends(w, sid, tmp_path)


# ── MCP ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def _mcp_world(w: World) -> None:
    """Three servers: notes (connected, one tool), github (failed), quiet (connected, allowed_tools let none in);
    and one in the store that is switched off."""
    from prometheus.mcp.store import McpServerStore

    notes_tool = McpCatalogTool(server_name="notes", safe_server_name="notes", tool_name="search",
                                description="Search notes", input_schema={"type": "object"}, read_only_hint=True)
    catalog = McpToolCatalog(
        servers={
            "notes": McpServerCatalog(server_name="notes", launch_summary=SECRET_COMMAND, tool_count=1, allowed_count=1),
            "quiet": McpServerCatalog(server_name="quiet", launch_summary=SECRET_COMMAND, tool_count=3, allowed_count=0),
        },
        tools=[notes_tool],
    )
    runtime = _FakeMcpRuntime([
        McpConnectionStatus(name="notes", state="connected", transport="stdio", tool_count=1),
        McpConnectionStatus(name="github", state="failed", transport="stdio", detail=SECRET_DETAIL),
        McpConnectionStatus(name="quiet", state="connected", transport="stdio", tool_count=3),
    ], catalog)
    w.app.state.mcp_runtime = runtime
    w.bridge.loop_context.tool_registry.register(McpToolAdapter(runtime, notes_tool, "mcp__notes__search"))
    McpServerStore().upsert("paused", {"command": SECRET_COMMAND, "args": ["--key", SECRET_ARG], "enabled": False})


def test_an_mcp_server_not_connected_is_off_with_a_reason(w):
    _mcp_world(w)
    sid = w.operator_session()
    groups = _groups(w.call("op", "GET", f"/api/sessions/{sid}/toolsets").json())

    assert groups["mcp:notes"] == {
        "id": "mcp:notes", "label": "notes (MCP)", "enabled": True, "source": "mcp",
        "tools": [{"name": "mcp__notes__search", "read_only": True, "enabled": True}], "reason": None,
    }
    assert groups["mcp:github"]["enabled"] is False
    assert groups["mcp:github"]["reason"] == "server failed to connect"
    assert groups["mcp:quiet"]["enabled"] is False
    assert groups["mcp:quiet"]["reason"] == "none of its tools are in allowed_tools"
    assert groups["mcp:paused"]["enabled"] is False
    assert groups["mcp:paused"]["reason"] == "server is turned off"
    # mcp_status is a first-party tool, never an MCP group's
    assert "mcp_status" not in {t["name"] for g in groups.values() if g["source"] == "mcp" for t in g["tools"]}


def test_a_voice_box_gets_no_mcp_tool(w):
    _mcp_world(w)
    sid = w.device_session("a")
    assert w.devices.set_origin(w.a["id"], "voice_box", by="test")
    notes = _groups(w.call("a", "GET", f"/api/sessions/{sid}/toolsets").json())["mcp:notes"]
    assert notes["enabled"] is False
    assert notes["reason"].startswith("this chat's device is marked as a voice box")


def test_mcp_with_no_runtime_says_so(w):
    from prometheus.mcp.store import McpServerStore

    McpServerStore().upsert("later", {"command": SECRET_COMMAND})
    sid = w.operator_session()
    later = _groups(w.call("op", "GET", f"/api/sessions/{sid}/toolsets").json())["mcp:later"]
    assert later["enabled"] is False and later["reason"] == "MCP is not running on this daemon"


# ── what is never on the wire ───────────────────────────────────────────────────────────────────────────────────


def test_no_arguments_paths_commands_or_env_in_the_answer(w):
    _mcp_world(w)
    sid = w.device_session("a")
    for who in ("op", "a"):
        r = w.call(who, "GET", f"/api/sessions/{sid}/toolsets")
        assert r.status_code == 200, r.text
        text = r.text
        for secret in (SECRET_COMMAND, SECRET_ARG, SECRET_DETAIL, "/opt/hidden", "sk-should-not-leak", "stdio"):
            assert secret not in text, secret
        body = json.loads(text)
        assert set(body) == {"session_id", "applies", "groups"}
        for g in body["groups"]:
            assert set(g) == {"id", "label", "enabled", "source", "tools", "reason"}
            for t in g["tools"]:
                assert set(t) == {"name", "read_only", "enabled"}
        # No schema, description or argument text rides along.
        for marker in ("input_schema", "properties", "description", "command", "args", "env", "cwd", "workspace"):
            assert f'"{marker}"' not in text, marker
