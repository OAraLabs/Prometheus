"""Unit and integration tests for opt-in, run-scoped orchestration middleware.

Covers:
1. Strict opt-in configuration: ONLY ``orchestration_middleware.enabled: true``
   activates the pipeline (a top-level ``enabled: true`` never does, and
   ``compact_subagent_report`` also respects ``enabled=False``).
2. Repeated error-loop hints: never locks/blocks tools; emits one short hint
   after a tool fails the same way 3 times; resets on any success and at every
   new user turn; state is strictly per-run and freed on normal exit, exception,
   or cancellation.
3. Read-before-edit and sleep-polling guards: append short advisory hints
   without blocking execution and without false positives on shell keywords
   used as arguments (e.g. ``echo do sleep``).
4. Permission ordering & telemetry: hooks run strictly AFTER
   ``permission_checker`` approval, emit a telemetry row whenever a tool or
   subagent result is modified, and never double-advance ``retry_index`` in
   real ``ToolCallTelemetry``.
5. Long subagent reports: short reports stay untouched; oversized reports
   (``> 4,000`` chars) spill atomically inside a confined workspace subdirectory
   (rejecting root/absolute paths and symlinks at any level) with old files
   cleaned up by both age and retained-count limits.
6. Byte-identical real-loop parity when disabled (off vs ``None``).
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from prometheus.coordinator.subagent import SubagentSpawner, attach_subagent_spawner
from prometheus.daemon import build_tool_registry
from prometheus.engine.agent_loop import AgentLoop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.orchestration import (
    ErrorLoopConfig,
    HandoffCompactorConfig,
    HandoffEnvelopeCompactor,
    OrchestrationConfig,
    OrchestrationMiddlewarePipeline,
    RunGuards,
    detect_sleep_polling,
    load_orchestration_config,
    make_default_orchestration_pipeline,
)
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ModelProvider,
)
from prometheus.telemetry.tracker import ToolCallTelemetry
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolRegistry, ToolResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _PathInput(BaseModel):
    path: str


class _WriteInput(BaseModel):
    path: str
    content: str = ""


class _CmdInput(BaseModel):
    command: str


class _ReadTool(BaseTool):
    name = "read_file"
    description = "Read a file."
    input_model = _PathInput

    async def execute(self, arguments: _PathInput, context: ToolExecutionContext) -> ToolResult:
        p = Path(arguments.path)
        if not p.is_absolute():
            p = context.cwd / p
        return ToolResult(output=p.read_text(encoding="utf-8"))


class _WriteTool(BaseTool):
    name = "write_file"
    description = "Write a file."
    input_model = _WriteInput

    async def execute(self, arguments: _WriteInput, context: ToolExecutionContext) -> ToolResult:
        p = Path(arguments.path)
        if not p.is_absolute():
            p = context.cwd / p
        p.write_text(arguments.content, encoding="utf-8")
        return ToolResult(output=f"wrote {p.name}")


class _BashTool(BaseTool):
    name = "bash"
    description = "Run a shell command."
    input_model = _CmdInput

    async def execute(self, arguments: _CmdInput, context: ToolExecutionContext) -> ToolResult:
        return ToolResult(output=f"ran: {arguments.command}")


class _FailOrPassTool(BaseTool):
    name = "probe_tool"
    description = "Fails or succeeds based on command text."
    input_model = _CmdInput

    async def execute(self, arguments: _CmdInput, context: ToolExecutionContext) -> ToolResult:
        if arguments.command.startswith("fail:"):
            # Format: "fail:<err_msg>" or "fail:<err_msg>#<attempt>" (same error, varied args)
            err = arguments.command[5:].split("#", 1)[0]
            return ToolResult(output=err, is_error=True)
        return ToolResult(output=f"ok:{arguments.command}", is_error=False)


class _ScriptedProvider(ModelProvider):
    def __init__(self, turns: list[list[Any]]) -> None:
        self._turns = list(turns)
        self.requests: list[ApiMessageRequest] = []
        self.tool_results: list[tuple[str, bool]] = []

    async def stream_message(self, request: ApiMessageRequest):
        self.requests.append(request)
        if request.messages:
            last = request.messages[-1]
            for block in getattr(last, "content", ()):
                if getattr(block, "type", None) == "tool_result":
                    self.tool_results.append(
                        (str(getattr(block, "content", "")), bool(getattr(block, "is_error", False)))
                    )
        blocks = self._turns.pop(0) if self._turns else [TextBlock(text="done")]
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=blocks),
            usage=UsageSnapshot(input_tokens=10, output_tokens=5),
            stop_reason="stop",
        )


class _RaisingProvider(ModelProvider):
    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    async def stream_message(self, request: ApiMessageRequest):
        raise self._exc
        yield  # pragma: no cover


class _TelemetryRecorder:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record(self, **kwargs: Any) -> None:
        self.rows.append(dict(kwargs))


@dataclass
class _PermDecision:
    allowed: bool
    requires_confirmation: bool = False
    action: str = "allow"
    reason: str = ""
    safety: bool = False


class _StubPermissionChecker:
    def __init__(self, *, allow: bool, reason: str = "denied by policy") -> None:
        self._allow = allow
        self._reason = reason
        self.calls: list[str] = []

    def evaluate(self, tool_name: str, **kwargs: Any) -> _PermDecision:
        self.calls.append(tool_name)
        return _PermDecision(
            allowed=self._allow,
            requires_confirmation=False,
            action="allow" if self._allow else "deny",
            reason=self._reason,
        )


def _enabled_pipeline(tmp_path: Path) -> OrchestrationMiddlewarePipeline:
    p = make_default_orchestration_pipeline(
        {"orchestration_middleware": {"enabled": True}},
        workspace_root=tmp_path,
    )
    assert p is not None and p.enabled
    return p


# ---------------------------------------------------------------------------
# Strict opt-in configuration
# ---------------------------------------------------------------------------


def test_only_orchestration_middleware_enabled_turns_it_on(tmp_path: Path) -> None:
    assert make_default_orchestration_pipeline({}) is None
    assert make_default_orchestration_pipeline({"orchestration_middleware": {}}) is None
    assert make_default_orchestration_pipeline({"orchestration_middleware": {"enabled": False}}) is None
    # Top-level enabled: true MUST NOT activate the pipeline.
    assert load_orchestration_config({"enabled": True, "model": {}}).enabled is False
    assert make_default_orchestration_pipeline({"enabled": True, "model": {}}) is None
    # Truthy strings must not activate it either.
    assert load_orchestration_config({"orchestration_middleware": {"enabled": "true"}}).enabled is False
    # Disabled pipeline must not spill or compact subagent reports.
    disabled = OrchestrationMiddlewarePipeline(
        OrchestrationConfig(enabled=False), workspace_root=tmp_path
    )
    huge = "x" * 6000
    env = disabled.compact_subagent_report(task_id="off-task", raw_output=huge)
    assert not env.spilled
    assert env.artifact_path is None
    assert env.inline_text == huge
    assert not (tmp_path / ".prometheus").exists()
    # Only explicit boolean True under orchestration_middleware enables it.
    cfg = load_orchestration_config({"orchestration_middleware": {"enabled": True}})
    assert cfg.enabled is True
    assert make_default_orchestration_pipeline({"orchestration_middleware": {"enabled": True}}) is not None


# ---------------------------------------------------------------------------
# Scope check: dropped experimental modules stay absent, narrow spawns preserved
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "removed_mod",
    [
        "prometheus.orchestration.shared_read_cache",
        "prometheus.orchestration.sampler_guard",
        "prometheus.orchestration.resource_lease",
        "prometheus.orchestration.notification_router",
        "prometheus.orchestration.task_watchdog",
        "prometheus.orchestration.spawn_gates",
        "prometheus.orchestration.mutation_budget",
        "prometheus.orchestration.circuit_breaker",
    ],
)
def test_removed_modules_are_not_present(removed_mod: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(removed_mod)


def test_subagent_spawner_preserves_tools_subset_and_distinct_file_tasks(tmp_path: Path) -> None:
    registry = build_tool_registry({})
    provider = _ScriptedProvider(
        turns=[
            [TextBlock(text="SUMMARY OF a.py")],
            [TextBlock(text="SUMMARY OF b.py")],
            [TextBlock(text="WEB SEARCH RESULT")],
        ]
    )
    pipeline = _enabled_pipeline(tmp_path)
    spawner = SubagentSpawner(
        provider=provider,
        parent_tool_registry=registry,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )

    r1 = asyncio.run(
        spawner.spawn(
            task="Read src/a.py and summarise the public API of the module for me",
            agent_type="explorer",
            parent_session_id="s1",
        )
    )
    r2 = asyncio.run(
        spawner.spawn(
            task="Read src/b.py and summarise the public API of the module for me",
            agent_type="explorer",
            parent_session_id="s1",
        )
    )
    assert r1.success and r1.text == "SUMMARY OF a.py"
    assert r2.success and r2.text == "SUMMARY OF b.py"

    # Narrow tools_subset on general-purpose is preserved untouched.
    r3 = asyncio.run(
        spawner.spawn(
            task="do web search",
            agent_type="general-purpose",
            tools_subset=["web_search"],
            parent_session_id="s1",
        )
    )
    assert r3.success and r3.text == "WEB SEARCH RESULT"
    assert {t["name"] for t in provider.requests[2].tools} == {"web_search"}


# ---------------------------------------------------------------------------
# Error-loop hints, per-run isolation, turn reset, and teardown cleanup
# ---------------------------------------------------------------------------


def test_ordinary_chat_never_locks_tools_and_resets_across_turns_and_success(tmp_path: Path) -> None:
    reg = ToolRegistry()
    reg.register(_FailOrPassTool())
    reg.register(_ReadTool())

    sample = tmp_path / "ok.txt"
    sample.write_text("hello\n", encoding="utf-8")

    # Use real ToolCallTelemetry to verify schema compatibility AND no double retry_index advance.
    tel_db = tmp_path / "telemetry.db"
    telemetry = ToolCallTelemetry(db_path=tel_db)
    pipeline = _enabled_pipeline(tmp_path)

    # Turn 1: two failures followed by a success (no lock!), then a 3rd same-error streak
    # paired in parallel with a read_file so the loop continues and the model receives the hint.
    p1 = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="e1", name="probe_tool", input={"command": "fail:boom#1"})],
            [ToolUseBlock(id="e2", name="probe_tool", input={"command": "fail:boom#2"})],
            [
                ToolUseBlock(id="e3", name="probe_tool", input={"command": "fail:boom#3"}),
                ToolUseBlock(id="r1", name="read_file", input={"path": str(sample)}),
            ],
            [ToolUseBlock(id="r2", name="read_file", input={"path": str(sample)})],
            [TextBlock(text="turn 1 done")],
        ]
    )
    loop1 = AgentLoop(
        provider=p1,
        tool_registry=reg,
        telemetry=telemetry,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    res1 = asyncio.run(loop1.run_async(system_prompt="s", user_message="turn 1", session_id="tg:1"))
    assert res1.text == "turn 1 done"

    # First 2 failures have no hint; 3rd failure gets one short hint; subsequent read_file succeeds!
    assert "[hint]" not in p1.tool_results[0][0]
    assert "[hint]" not in p1.tool_results[1][0]
    assert "[hint]" in p1.tool_results[2][0] and "3 times" in p1.tool_results[2][0]
    assert p1.tool_results[3] == ("hello\n", False)
    assert p1.tool_results[4] == ("hello\n", False)
    assert pipeline.guards.live_run_count() == 0

    # Verify real SQLite telemetry row for the hint AND verify retry_index was not double-incremented.
    with sqlite3.connect(tel_db) as conn:
        hint_rows = conn.execute(
            "SELECT tool_name, error_type, retry_index FROM tool_calls WHERE error_type LIKE 'orchestration_hint:%'"
        ).fetchall()
        probe_rows = conn.execute(
            "SELECT retry_index FROM tool_calls WHERE tool_name = 'probe_tool' AND error_type = 'tool_error' ORDER BY rowid"
        ).fetchall()
    assert len(hint_rows) == 1
    assert hint_rows[0][:2] == ("probe_tool", "orchestration_hint:repeated_error_loop")
    assert [r[0] for r in probe_rows] == [0, 1, 2]

    # Turn 2 in the SAME chat session: fresh run_key; 2 failures do NOT carry over from Turn 1,
    # and a success resets the streak cleanly.
    p2 = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="e4", name="probe_tool", input={"command": "fail:boom#4"})],
            [ToolUseBlock(id="e5", name="probe_tool", input={"command": "fail:boom#5"})],
            [ToolUseBlock(id="s1", name="probe_tool", input={"command": "pass"})],
            [ToolUseBlock(id="e6", name="probe_tool", input={"command": "fail:boom#6"})],
            [TextBlock(text="turn 2 done")],
        ]
    )
    loop2 = AgentLoop(
        provider=p2,
        tool_registry=reg,
        telemetry=telemetry,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    res2 = asyncio.run(loop2.run_async(system_prompt="s", user_message="turn 2", session_id="tg:1"))
    assert res2.text == "turn 2 done"
    assert all("[hint]" not in content for content, _ in p2.tool_results)
    assert pipeline.guards.live_run_count() == 0


def test_run_state_freed_on_exception_and_cancellation(tmp_path: Path) -> None:
    pipeline = _enabled_pipeline(tmp_path)
    reg = ToolRegistry()

    loop_err = AgentLoop(
        provider=_RaisingProvider(RuntimeError("provider boom")),
        tool_registry=reg,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    with pytest.raises(RuntimeError, match="provider boom"):
        asyncio.run(loop_err.run_async(system_prompt="s", user_message="u", session_id="s-err"))
    assert pipeline.guards.live_run_count() == 0

    class _BlockingProvider(ModelProvider):
        def __init__(self) -> None:
            self.started = asyncio.Event()

        async def stream_message(self, request: ApiMessageRequest):
            self.started.set()
            await asyncio.sleep(10.0)
            yield  # pragma: no cover

    async def _run_and_cancel() -> None:
        bp = _BlockingProvider()
        loop_cancel = AgentLoop(
            provider=bp,
            tool_registry=reg,
            cwd=tmp_path,
            orchestration_pipeline=pipeline,
        )
        task = asyncio.create_task(
            loop_cancel.run_async(system_prompt="s", user_message="u", session_id="s-cancel")
        )
        await bp.started.wait()
        assert pipeline.guards.live_run_count() == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_and_cancel())
    assert pipeline.guards.live_run_count() == 0


def test_run_guards_isolated_per_run_key_and_different_errors_reset() -> None:
    guards = RunGuards(error_loop=ErrorLoopConfig(enabled=True, repeat_threshold=3))
    k1 = guards.new_run_key()
    k2 = guards.new_run_key()

    for _ in range(2):
        assert guards.observe_after_execute(
            k1, tool_name="bash", tool_input={"command": "x"}, output="err", is_error=True
        ) == []
        assert guards.observe_after_execute(
            k2, tool_name="bash", tool_input={"command": "x"}, output="err", is_error=True
        ) == []

    assert guards.observe_after_execute(
        k1, tool_name="bash", tool_input={"command": "x"}, output="other error", is_error=True
    ) == []
    hints = guards.observe_after_execute(
        k2, tool_name="bash", tool_input={"command": "x"}, output="err", is_error=True
    )
    assert len(hints) == 1 and hints[0].code == "repeated_error_loop"

    guards.end_run(k1)
    guards.end_run(k2)
    assert guards.live_run_count() == 0


# ---------------------------------------------------------------------------
# Read-before-edit & sleep-loop hints (non-blocking), after permission_checker
# ---------------------------------------------------------------------------


def test_read_before_edit_and_sleep_polling_emit_hints_without_blocking(tmp_path: Path) -> None:
    existing = tmp_path / "notes.txt"
    existing.write_text("v1\n", encoding="utf-8")

    reg = ToolRegistry()
    reg.register(_ReadTool())
    reg.register(_WriteTool())
    reg.register(_BashTool())

    telemetry = _TelemetryRecorder()
    perm = _StubPermissionChecker(allow=True)
    pipeline = _enabled_pipeline(tmp_path)

    provider = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="w1", name="write_file", input={"path": str(existing), "content": "v2\n"})],
            [ToolUseBlock(id="w2", name="write_file", input={"path": str(existing), "content": "v3\n"})],
            [ToolUseBlock(id="b1", name="bash", input={"command": "sleep 5 && echo ok"})],
            [ToolUseBlock(id="b2", name="bash", input={"command": "echo do sleep"})],
            [TextBlock(text="all completed")],
        ]
    )

    loop = AgentLoop(
        provider=provider,
        tool_registry=reg,
        permission_checker=perm,
        telemetry=telemetry,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    res = asyncio.run(loop.run_async(system_prompt="s", user_message="edit and run", session_id="s-hint"))
    assert res.text == "all completed"
    assert existing.read_text(encoding="utf-8") == "v3\n"
    assert perm.calls == ["write_file", "write_file", "bash", "bash"]

    assert provider.tool_results[0][1] is False and "read_file" in provider.tool_results[0][0]
    assert "[hint]" not in provider.tool_results[1][0]
    assert provider.tool_results[2][1] is False and "[hint]" in provider.tool_results[2][0]
    assert "[hint]" not in provider.tool_results[3][0]

    hint_rows = [r for r in telemetry.rows if str(r.get("error_type", "")).startswith("orchestration_hint:")]
    assert [r["error_type"] for r in hint_rows] == [
        "orchestration_hint:read_before_edit",
        "orchestration_hint:sleep_polling",
    ]
    assert pipeline.guards.live_run_count() == 0


def test_hooks_do_not_run_when_permission_checker_denies(tmp_path: Path) -> None:
    existing = tmp_path / "protected.txt"
    existing.write_text("original\n", encoding="utf-8")

    reg = ToolRegistry()
    reg.register(_WriteTool())
    reg.register(_BashTool())

    telemetry = _TelemetryRecorder()
    perm = _StubPermissionChecker(allow=False, reason="blocked by security gate")
    pipeline = _enabled_pipeline(tmp_path)

    provider = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="w1", name="write_file", input={"path": str(existing), "content": "hacked"})],
            [ToolUseBlock(id="b1", name="bash", input={"command": "sleep 10"})],
            [TextBlock(text="stopped")],
        ]
    )
    loop = AgentLoop(
        provider=provider,
        tool_registry=reg,
        permission_checker=perm,
        telemetry=telemetry,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    res = asyncio.run(loop.run_async(system_prompt="s", user_message="try denied", session_id="s-deny"))
    assert res.text == "stopped"
    assert existing.read_text(encoding="utf-8") == "original\n"
    assert any("blocked by security gate" in content for content, _ in provider.tool_results)
    assert all("[hint]" not in content for content, _ in provider.tool_results)
    assert not any(
        str(r.get("error_type", "")).startswith("orchestration_hint:")
        for r in telemetry.rows
    )
    assert pipeline.guards.live_run_count() == 0


@pytest.mark.parametrize(
    "cmd,expected",
    [
        ("sleep 5", True),
        ("while true; do sleep 2; echo hi; done", True),
        ("if true; then sleep 3; fi", True),
        ("python3 -c 'import time; time.sleep(1)'", True),
        ("echo 'do not sleep'", False),
        ("echo do sleep", False),
        ("grep -r do sleep.py", False),
        ('echo "then" sleep 5', False),
        ("grep -rn sleep src/", False),
    ],
)
def test_detect_sleep_polling_patterns(cmd: str, expected: bool) -> None:
    assert (detect_sleep_polling(cmd) is not None) is expected


# ---------------------------------------------------------------------------
# Long subagent reports: workspace confinement, symlink guards, age + count cleanup
# ---------------------------------------------------------------------------


def test_handoff_compactor_spill_confinement_and_cleanup(tmp_path: Path) -> None:
    clock = _FakeClock(1_700_000_000.0)
    compactor = HandoffEnvelopeCompactor(
        HandoffCompactorConfig(
            max_inline_chars=4000,
            max_retained_files=2,
            max_file_age_sec=3600.0,
        ),
        workspace_root=tmp_path,
        clock=clock,
    )

    # Short output stays untouched without creating any file.
    short = compactor.compact(task_id="t-short", raw_output="Short summary", status="completed")
    assert not short.spilled and short.artifact_path is None and short.inline_text == "Short summary"
    assert not (tmp_path / ".prometheus" / "handoffs").exists()

    big = "- Updated src/mod.py\n- 15 passed\n" + ("detail line\n" * 500)

    # 1. Spill inside workspace + age-based cleanup.
    env1 = compactor.compact(task_id="../escape/t1", raw_output=big, status="completed")
    assert env1.spilled is True and len(env1.inline_text) <= 4000
    assert env1.artifact_path is not None and env1.artifact_path.startswith(".prometheus/handoffs/")
    p1 = tmp_path / env1.artifact_path
    assert p1.resolve().is_relative_to(tmp_path.resolve())
    assert p1.read_text(encoding="utf-8") == big
    assert json.loads(env1.inline_text)["artifact_path"] == env1.artifact_path

    os.utime(p1, (clock.now - 5000.0, clock.now - 5000.0))
    env2 = compactor.compact(task_id="t2", raw_output=big, status="completed")
    assert not p1.exists(), "expired handoff file should be pruned by age"
    assert env2.artifact_path and (tmp_path / env2.artifact_path).is_file()

    # 2. Retained-count cleanup (all files fresh, distinct mtimes -> oldest evicted; newest kept even on equal mtime).
    p2 = tmp_path / env2.artifact_path
    os.utime(p2, (clock.now - 30.0, clock.now - 30.0))
    env3 = compactor.compact(task_id="t3", raw_output=big, status="completed")
    assert env3.artifact_path
    p3 = tmp_path / env3.artifact_path
    os.utime(p3, (clock.now - 10.0, clock.now - 10.0))
    env4 = compactor.compact(task_id="t4", raw_output=big, status="completed")
    assert env4.artifact_path
    p4 = tmp_path / env4.artifact_path
    assert not p2.exists(), "oldest fresh file should be pruned by max_retained_files=2"
    assert p3.is_file() and p4.is_file()

    # 3. Reject root dir (".") and absolute spill_dir_rel so root README.md can never be pruned.
    readme = tmp_path / "README.md"
    readme.write_text("# Keep me\n", encoding="utf-8")
    root_compactor = HandoffEnvelopeCompactor(
        HandoffCompactorConfig(spill_dir_rel="."), workspace_root=tmp_path
    )
    with pytest.raises(ValueError, match="subdirectory"):
        root_compactor.compact(task_id="t-root", raw_output=big)
    assert readme.is_file()

    abs_compactor = HandoffEnvelopeCompactor(
        HandoffCompactorConfig(spill_dir_rel=str(tmp_path / "abs")), workspace_root=tmp_path
    )
    with pytest.raises(ValueError, match="relative"):
        abs_compactor.compact(task_id="t-abs", raw_output=big)

    # 4. Reject symlinks at .prometheus, .prometheus/handoffs, and target <task_id>.md.
    outside = tmp_path / "outside"
    outside.mkdir()

    ws_parent_sym = tmp_path / "ws_parent_sym"
    ws_parent_sym.mkdir()
    os.symlink(outside, ws_parent_sym / ".prometheus")
    with pytest.raises(ValueError, match="symlink"):
        compactor.compact(task_id="t-sym1", raw_output=big, workspace_root=ws_parent_sym)

    ws_dir_sym = tmp_path / "ws_dir_sym"
    (ws_dir_sym / ".prometheus").mkdir(parents=True)
    os.symlink(outside, ws_dir_sym / ".prometheus" / "handoffs")
    with pytest.raises(ValueError, match="symlink"):
        compactor.compact(task_id="t-sym2", raw_output=big, workspace_root=ws_dir_sym)

    ws_file_sym = tmp_path / "ws_file_sym"
    (ws_file_sym / ".prometheus" / "handoffs").mkdir(parents=True)
    target_outside = outside / "victim.md"
    target_outside.write_text("untouched", encoding="utf-8")
    os.symlink(target_outside, ws_file_sym / ".prometheus" / "handoffs" / "t-sym3.md")
    with pytest.raises(ValueError, match="symlink"):
        compactor.compact(task_id="t-sym3", raw_output=big, workspace_root=ws_file_sym)
    assert target_outside.read_text(encoding="utf-8") == "untouched"


def test_subagent_spawner_compacts_long_report_and_records_real_telemetry(tmp_path: Path) -> None:
    tel_db = tmp_path / "sub_telemetry.db"
    telemetry = ToolCallTelemetry(db_path=tel_db)
    pipeline = _enabled_pipeline(tmp_path)
    reg = ToolRegistry()
    reg.register(_ReadTool())

    big_reply = "- Audited src/core.py\n- 9 passed\n" + ("x" * 5000)
    provider = _ScriptedProvider(turns=[[TextBlock(text=big_reply)]])
    spawner = SubagentSpawner(
        provider=provider,
        parent_tool_registry=reg,
        cwd=tmp_path,
        telemetry=telemetry,
        orchestration_pipeline=pipeline,
    )
    res = asyncio.run(spawner.spawn(task="audit src/core.py", agent_type="explorer"))
    assert res.success
    assert res.metadata.get("handoff_spilled") is True
    assert len(res.text) <= 4000
    with sqlite3.connect(tel_db) as conn:
        rows = conn.execute(
            "SELECT tool_name, error_type FROM tool_calls WHERE error_type = 'orchestration_handoff_compacted'"
        ).fetchall()
    assert rows == [("agent", "orchestration_handoff_compacted")]


# ---------------------------------------------------------------------------
# Byte-identical real-loop parity when OFF
# ---------------------------------------------------------------------------


def test_real_loop_with_pipeline_off_sends_byte_identical_requests(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("initial\n", encoding="utf-8")

    def _run(pipeline: Any) -> tuple[str, list[dict[str, Any]]]:
        target.write_text("initial\n", encoding="utf-8")
        reg = ToolRegistry()
        reg.register(_ReadTool())
        reg.register(_WriteTool())
        reg.register(_BashTool())
        provider = _ScriptedProvider(
            turns=[
                [ToolUseBlock(id="t1", name="write_file", input={"path": str(target), "content": "changed\n"})],
                [ToolUseBlock(id="t2", name="bash", input={"command": "sleep 1"})],
                [TextBlock(text="finished")],
            ]
        )
        loop = AgentLoop(
            provider=provider,
            tool_registry=reg,
            cwd=tmp_path,
            orchestration_pipeline=pipeline,
        )
        attach_subagent_spawner(loop)
        res = asyncio.run(loop.run_async(system_prompt="sys", user_message="go", session_id="s-off"))
        serialized = [
            {
                "model": req.model,
                "system_prompt": req.system_prompt,
                "tools": req.tools,
                "tool_choice": req.tool_choice,
                "max_tokens": req.max_tokens,
                "messages": [
                    {
                        "role": m.role,
                        "blocks": [repr(b) for b in m.content],
                    }
                    for m in req.messages
                ],
            }
            for req in provider.requests
        ]
        return res.text, serialized

    text_none, reqs_none = _run(None)
    text_off, reqs_off = _run(OrchestrationMiddlewarePipeline(OrchestrationConfig(enabled=False)))
    text_default, reqs_default = _run(make_default_orchestration_pipeline({}))

    assert text_none == text_off == text_default == "finished"
    assert json.dumps(reqs_none, sort_keys=True) == json.dumps(reqs_off, sort_keys=True)
    assert json.dumps(reqs_none, sort_keys=True) == json.dumps(reqs_default, sort_keys=True)
