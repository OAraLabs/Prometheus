"""Blackboard delegation chain telemetry (blackboard/0 §10, off by default).

Pins:
- Off by default (shipped template has blackboard.delegation_chain.enabled: false;
  literal-true only — truthy strings/ints stay off).
- Two nullable columns on tool_calls (acting_agent, delegated_by): NULL when off,
  NULL on pre-existing rows migrated from older DBs (never backfilled).
- Populated from run-scoped contextvars (RUN_ACTING, RUN_DELEGATED) during run_loop,
  reset on every exit path (normal and exception).
- SubagentSpawner propagates parent RUN_ACTING into child delegated_by and stamps
  child acting_agent = "subagent:<agent_id>" ONLY when parent has delegation enabled.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from prometheus.coordinator import agent_definitions
from prometheus.coordinator.subagent import SubagentSpawner
from prometheus.daemon import _delegation_acting, _delegation_chain_enabled, _delegation_grantor
from prometheus.engine.agent_loop import AgentLoop, LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolResultBlock, ToolUseBlock
from prometheus.engine.tool_context import RUN_ACTING, RUN_DELEGATED
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.base import ApiMessageCompleteEvent, ModelProvider
from prometheus.telemetry.tracker import ToolCallTelemetry
from prometheus.tools.base import BaseTool, ToolRegistry, ToolResult


def _reply(blocks):
    return ApiMessageCompleteEvent(
        message=ConversationMessage(role="assistant", content=blocks),
        usage=UsageSnapshot(input_tokens=1, output_tokens=1),
        stop_reason="stop",
    )


class _OneToolProvider(ModelProvider):
    async def stream_message(self, request):
        if any(isinstance(b, ToolResultBlock) for b in request.messages[-1].content):
            yield _reply([TextBlock(text="done")])
        else:
            yield _reply([ToolUseBlock(id="p1", name="probe", input={})])


class _FailingProvider(ModelProvider):
    async def stream_message(self, request):
        raise RuntimeError("boom")
        yield  # pragma: no cover


def _probe_registry(seen: list[tuple[str | None, str | None]]) -> ToolRegistry:
    class _In(BaseModel):
        pass

    class _Probe(BaseTool):
        name = "probe"
        description = "records RUN_ACTING and RUN_DELEGATED"
        input_model = _In

        def is_read_only(self, arguments):
            return True

        async def execute(self, arguments, context):
            seen.append((RUN_ACTING.get(), RUN_DELEGATED.get()))
            return ToolResult(output="ok")

    reg = ToolRegistry()
    reg.register(_Probe())
    return reg


def test_shipped_template_disables_delegation_chain_and_literal_true_only():
    template = Path(__file__).parent.parent / "config" / "prometheus.yaml.default"
    cfg = yaml.safe_load(template.read_text())
    assert _delegation_chain_enabled(cfg) is False
    assert _delegation_acting(cfg) is None
    assert _delegation_grantor(cfg) is None

    # Truthy non-booleans stay off (literal True only)
    for bad in ("true", "yes", 1, {}, []):
        c = {"blackboard": {"delegation_chain": {"enabled": bad}}, "system": {"name": "prometheus"}}
        assert _delegation_chain_enabled(c) is False
        assert _delegation_acting(c) is None
        assert _delegation_grantor(c) is None

    # Literal True enables daemon acting/grantor identities
    enabled = {
        "blackboard": {"delegation_chain": {"enabled": True}},
        "system": {"name": "alpha"},
    }
    assert _delegation_chain_enabled(enabled) is True
    assert _delegation_acting(enabled) == "agent:alpha"
    assert _delegation_grantor(enabled) == "owner"


def test_telemetry_columns_nullable_and_migration_never_backfills(tmp_path: Path):
    db_path = tmp_path / "telemetry.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT INTO schema_meta (key, value) VALUES ('schema_version', '3')")
    conn.execute(
        """
        CREATE TABLE tool_calls (
            id TEXT PRIMARY KEY,
            timestamp REAL NOT NULL,
            model TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            success INTEGER NOT NULL,
            retries INTEGER NOT NULL DEFAULT 0,
            latency_ms REAL,
            error_type TEXT,
            error_detail TEXT,
            raw_model_output TEXT,
            parsed_tool_call TEXT,
            is_golden INTEGER NOT NULL DEFAULT 0,
            repairs INTEGER NOT NULL DEFAULT 0,
            served_model TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO tool_calls (id, timestamp, model, tool_name, success) "
        "VALUES ('pre-row', 1.0, 'm', 'read', 1)"
    )
    conn.commit()
    conn.close()

    tracker = ToolCallTelemetry(db_path=str(db_path))
    try:
        # Outside any run (feature off): new row has NULL acting_agent/delegated_by
        tracker.record(model="m", tool_name="glob", success=True)

        # Inside delegation context: new row captures both identities
        t_act = RUN_ACTING.set("agent:prometheus")
        t_del = RUN_DELEGATED.set("owner")
        try:
            tracker.record(model="m", tool_name="grep", success=True)
        finally:
            RUN_ACTING.reset(t_act)
            RUN_DELEGATED.reset(t_del)

        cur = tracker._conn.execute(
            "SELECT id, tool_name, acting_agent, delegated_by FROM tool_calls"
        ).fetchall()
        by_tool = {r[1]: (r[2], r[3]) for r in cur}
        assert by_tool["read"] == (None, None)  # pre-existing row NEVER backfilled
        assert by_tool["glob"] == (None, None)  # off / outside run -> NULL
        assert by_tool["grep"] == ("agent:prometheus", "owner")
    finally:
        tracker.close()


def test_agent_loop_publishes_resets_and_records_delegation_chain(tmp_path: Path):
    tracker = ToolCallTelemetry(db_path=str(tmp_path / "tel.db"))
    try:
        seen_off: list[tuple[str | None, str | None]] = []
        loop_off = AgentLoop(
            provider=_OneToolProvider(),
            model="m",
            tool_registry=_probe_registry(seen_off),
            telemetry=tracker,
            cwd=tmp_path,
        )
        asyncio.run(loop_off.run_async(system_prompt="sys", user_message="go"))
        assert seen_off == [(None, None)]
        assert RUN_ACTING.get() is None
        assert RUN_DELEGATED.get() is None

        seen_on: list[tuple[str | None, str | None]] = []
        loop_on = AgentLoop(
            provider=_OneToolProvider(),
            model="m",
            tool_registry=_probe_registry(seen_on),
            telemetry=tracker,
            cwd=tmp_path,
            acting_agent="agent:prometheus",
            delegated_by="owner",
        )
        asyncio.run(loop_on.run_async(system_prompt="sys", user_message="go"))
        assert seen_on == [("agent:prometheus", "owner")]
        assert RUN_ACTING.get() is None
        assert RUN_DELEGATED.get() is None

        rows = tracker._conn.execute(
            "SELECT acting_agent, delegated_by FROM tool_calls WHERE tool_name = 'probe' ORDER BY rowid"
        ).fetchall()
        assert rows == [(None, None), ("agent:prometheus", "owner")]
    finally:
        tracker.close()


def test_run_loop_resets_delegation_context_on_exception(tmp_path: Path):
    ctx = LoopContext(
        provider=_FailingProvider(),
        model="m",
        system_prompt="sys",
        max_tokens=256,
        tool_registry=ToolRegistry(),
        cwd=tmp_path,
        acting_agent="agent:prometheus",
        delegated_by="owner",
    )
    async def _drain():
        async for _ in run_loop(ctx, [ConversationMessage(role="user", content=[TextBlock(text="go")])]):
            pass

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(_drain())
    assert RUN_ACTING.get() is None
    assert RUN_DELEGATED.get() is None


def test_subagent_propagates_delegation_chain_only_when_parent_active(tmp_path: Path, monkeypatch):
    tracker = ToolCallTelemetry(db_path=str(tmp_path / "sub.db"))
    try:
        seen: list[tuple[str | None, str | None]] = []
        monkeypatch.setitem(
            agent_definitions._BUILTIN_AGENTS,
            "prober",
            agent_definitions.AgentDefinition(name="prober", description="p", tools=["probe"]),
        )
        spawner = SubagentSpawner(
            _OneToolProvider(),
            parent_tool_registry=_probe_registry(seen),
            model="m",
            cwd=tmp_path,
            telemetry=tracker,
        )

        # Parent off (RUN_ACTING is None): subagent stays NULL
        res_off = asyncio.run(spawner.spawn("probe", agent_type="prober"))
        assert res_off.success is True
        assert seen[-1] == (None, None)

        # Parent on: subagent gets acting_agent="subagent:<id>", delegated_by=parent
        async def _spawn_under_parent():
            t_act = RUN_ACTING.set("agent:prometheus")
            t_del = RUN_DELEGATED.set("owner")
            try:
                res = await spawner.spawn("probe", agent_type="prober")
                # Child's finally must restore the parent's delegation context intact
                assert RUN_ACTING.get() == "agent:prometheus"
                assert RUN_DELEGATED.get() == "owner"
                return res
            finally:
                RUN_ACTING.reset(t_act)
                RUN_DELEGATED.reset(t_del)

        res_on = asyncio.run(_spawn_under_parent())
        assert res_on.success is True
        assert seen[-1] == (f"subagent:{res_on.agent_id}", "agent:prometheus")

        rows = tracker._conn.execute(
            "SELECT acting_agent, delegated_by FROM tool_calls WHERE tool_name = 'probe' ORDER BY rowid"
        ).fetchall()
        assert rows == [(None, None), (f"subagent:{res_on.agent_id}", "agent:prometheus")]
    finally:
        tracker.close()
