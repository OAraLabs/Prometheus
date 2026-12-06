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


def test_current_main_schema_migration_is_additive_and_idempotent(tmp_path: Path):
    """Migrate a DB matching the CURRENT main (24-column) schema with populated rows.

    Verifies:
    - additive only: adds nullable ``acting_agent`` and ``delegated_by`` (default NULL),
      no tables/columns/indexes dropped or rewritten, ``schema_version`` unchanged;
    - pre-existing rows stay byte-identical with unchanged rowids and NULL new columns;
    - idempotent: running initialization a second time is a complete no-op.
    """
    import hashlib

    db_path = tmp_path / "current_main_telemetry.db"
    # Build the exact current-main schema (all v2 tables, indexes, schema_meta, and
    # 24-column tool_calls without acting_agent / delegated_by), then populate rows.
    seed = ToolCallTelemetry(db_path=str(db_path))
    seed.record(model="m1", tool_name="read", success=True)
    seed.record(model="m2", tool_name="glob", success=False, error_type="timeout")
    seed.close()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("ALTER TABLE tool_calls DROP COLUMN acting_agent")
        conn.execute("ALTER TABLE tool_calls DROP COLUMN delegated_by")
        conn.commit()
        pre_cols = [r[1] for r in conn.execute("PRAGMA table_info(tool_calls)").fetchall()]
        assert "acting_agent" not in pre_cols and "delegated_by" not in pre_cols
        assert len(pre_cols) == 24
    finally:
        conn.close()

    def _snapshot(path: Path) -> dict:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            tables = [
                r[0]
                for r in c.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
            snap: dict = {"tables": {}, "indexes": {}, "meta": {}}
            for table in tables:
                info = c.execute(f'PRAGMA table_info("{table}")').fetchall()
                cols = [r[1] for r in info]
                order = "key" if table == "schema_meta" else "rowid"
                digest = hashlib.sha256()
                count = 0
                for row in c.execute(
                    f'SELECT {", ".join(chr(34) + col + chr(34) for col in cols)} '
                    f'FROM "{table}" ORDER BY {order}'
                ):
                    digest.update(repr(row).encode())
                    count += 1
                max_rowid = (
                    None
                    if table == "schema_meta"
                    else c.execute(f'SELECT MAX(rowid) FROM "{table}"').fetchone()[0]
                )
                snap["tables"][table] = {
                    "columns": [tuple(r[1:]) for r in info],
                    "count": count,
                    "max_rowid": max_rowid,
                    "rows": digest.hexdigest(),
                }
            snap["indexes"] = dict(
                c.execute("SELECT name, sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL")
            )
            snap["meta"] = dict(c.execute("SELECT key, value FROM schema_meta"))
            return snap
        finally:
            c.close()

    before = _snapshot(db_path)
    assert before["tables"]["tool_calls"]["count"] == 2

    # First migration pass.
    ToolCallTelemetry(db_path=str(db_path)).close()
    after_first = _snapshot(db_path)

    assert set(after_first["tables"]) == set(before["tables"])
    assert after_first["indexes"] == before["indexes"]
    assert after_first["meta"] == before["meta"]

    for table, old_tbl in before["tables"].items():
        new_tbl = after_first["tables"][table]
        if table != "tool_calls":
            assert new_tbl == old_tbl, f"unexpected change in table {table}"
            continue
        assert new_tbl["columns"][: len(old_tbl["columns"])] == old_tbl["columns"]
        added = new_tbl["columns"][len(old_tbl["columns"]) :]
        assert [c[0] for c in added] == ["acting_agent", "delegated_by"]
        for col in added:
            assert col[1] == "TEXT"
            assert col[2] == 0  # nullable
            assert col[3] is None  # default NULL
        assert new_tbl["count"] == old_tbl["count"]
        assert new_tbl["max_rowid"] == old_tbl["max_rowid"]

    # Pre-existing column values are byte-identical and new columns are NULL (never backfilled).
    c_check = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        old_col_names = [col[0] for col in before["tables"]["tool_calls"]["columns"]]
        digest = hashlib.sha256()
        for row in c_check.execute(
            f'SELECT {", ".join(chr(34) + col + chr(34) for col in old_col_names)} '
            "FROM tool_calls ORDER BY rowid"
        ):
            digest.update(repr(row).encode())
        assert digest.hexdigest() == before["tables"]["tool_calls"]["rows"]
        non_null = c_check.execute(
            "SELECT COUNT(*) FROM tool_calls WHERE acting_agent IS NOT NULL OR delegated_by IS NOT NULL"
        ).fetchone()[0]
        assert non_null == 0
    finally:
        c_check.close()

    # Second migration pass: strictly idempotent no-op.
    ToolCallTelemetry(db_path=str(db_path)).close()
    after_second = _snapshot(db_path)
    assert after_second == after_first


def test_delegation_columns_are_redacted_at_capture_and_scrubbed_on_export(tmp_path: Path):
    """Both capture-time redaction and ``oara scrub`` scrub secret-shaped text in
    ``acting_agent`` and ``delegated_by`` while leaving normal identities intact."""
    from prometheus.security.scrub_capture_stores import TELEMETRY_TARGETS, scrub_sqlite

    db_path = tmp_path / "scrub_delegation.db"
    fake_secret = "ghp_" + "A" * 36
    tracker = ToolCallTelemetry(db_path=str(db_path))
    try:
        t_act = RUN_ACTING.set(f"agent:{fake_secret}")
        t_del = RUN_DELEGATED.set(f"owner:{fake_secret}")
        try:
            tracker.record(model="m", tool_name="read", success=True)
        finally:
            RUN_ACTING.reset(t_act)
            RUN_DELEGATED.reset(t_del)

        t_act2 = RUN_ACTING.set("agent:prometheus")
        t_del2 = RUN_DELEGATED.set("owner")
        try:
            tracker.record(model="m", tool_name="glob", success=True)
        finally:
            RUN_ACTING.reset(t_act2)
            RUN_DELEGATED.reset(t_del2)

        rows = dict(
            tracker._conn.execute(
                "SELECT tool_name, acting_agent || '|' || delegated_by FROM tool_calls"
            ).fetchall()
        )
        assert fake_secret not in rows["read"]
        assert rows["glob"] == "agent:prometheus|owner"

        # Simulate an unscrubbed pre-existing row written directly to SQLite and run scrub_sqlite.
        tracker._conn.execute(
            "UPDATE tool_calls SET acting_agent = ?, delegated_by = ? WHERE tool_name = 'glob'",
            (f"agent:{fake_secret}", f"owner:{fake_secret}"),
        )
        tracker._conn.commit()
    finally:
        tracker.close()

    counts = scrub_sqlite(db_path, TELEMETRY_TARGETS, apply=True, stamp="delegation-test")
    assert counts["tool_calls.acting_agent"] == 1
    assert counts["tool_calls.delegated_by"] == 1

    conn = sqlite3.connect(str(db_path))
    try:
        all_text = "\n".join(
            f"{a or ''}|{d or ''}"
            for a, d in conn.execute("SELECT acting_agent, delegated_by FROM tool_calls")
        )
        assert fake_secret not in all_text
    finally:
        conn.close()

