"""Unit and integration tests for opt-in, run-scoped orchestration middleware.

Covers:
1. Strict opt-in configuration: ONLY ``orchestration_middleware.enabled: true``
   activates the pipeline (a top-level ``enabled: true`` never does, and
   ``compact_subagent_report`` also respects ``enabled=False``).
2. Telemetry discipline: hints and handoff compactions write to
   ``subsystem_runs`` via ``record_run()`` and NEVER add extra rows to
   ``tool_calls``.
3. Error-loop hint on 2nd consecutive same-tool/same-error failure (before
   ``AgentLoop``'s 3-strike breaker stops the turn); never locks tools; resets
   on any success and at every new user turn; per-run state freed on normal
   exit, exception, or cancellation.
4. Read-before-edit hint: emitted ONLY when an edit of an unread existing
   regular file FAILS (never after a successful edit); skips symlinks.
5. Fail-open subagent report spill: acts ONLY when ``estimate_tokens > 4000``
   (matching ``tool_result_max``); emits plain verbatim head + tail + absolute
   path outside git so ``git status`` stays clean and parent can open from any
   folder; fails open on ``OSError`` or symlink refusal; cleans up old files by
   age and retained count.
6. ``[hint]`` stripping before ``_CircuitBreaker`` runs ONLY when the pipeline
   is enabled; OFF runs send byte-identical requests and results.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sqlite3
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from prometheus.coordinator.subagent import SubagentSpawner, attach_subagent_spawner
from prometheus.daemon import build_tool_registry
from prometheus.engine.agent_loop import AgentLoop, LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.orchestration import (
    ErrorLoopConfig,
    HandoffCompactorConfig,
    HandoffEnvelopeCompactor,
    OrchestrationConfig,
    OrchestrationMiddlewarePipeline,
    RunGuards,
    load_orchestration_config,
    make_default_orchestration_pipeline,
)
from prometheus.permissions.checker import SecurityGate
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ModelProvider,
)
from prometheus.telemetry.tracker import ToolCallTelemetry
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolRegistry, ToolResult
from prometheus.tools.builtin.file_edit import FileEditTool
from prometheus.tools.builtin.file_read import FileReadTool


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


class _CmdInput(BaseModel):
    command: str


class _FailOrPassTool(BaseTool):
    name = "probe_tool"
    description = "Fails or succeeds based on command text."
    input_model = _CmdInput

    async def execute(self, arguments: _CmdInput, context: ToolExecutionContext) -> ToolResult:
        if arguments.command.startswith("fail:"):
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
        spill_dir=tmp_path / "handoff-spill",
    )
    assert p is not None and p.enabled
    return p


# ---------------------------------------------------------------------------
# Strict opt-in configuration & dropped modules
# ---------------------------------------------------------------------------


def test_only_orchestration_middleware_enabled_turns_it_on(tmp_path: Path) -> None:
    assert make_default_orchestration_pipeline({}) is None
    assert make_default_orchestration_pipeline({"orchestration_middleware": {}}) is None
    assert make_default_orchestration_pipeline({"orchestration_middleware": {"enabled": False}}) is None
    assert load_orchestration_config({"enabled": True, "model": {}}).enabled is False
    assert make_default_orchestration_pipeline({"enabled": True, "model": {}}) is None
    assert load_orchestration_config({"orchestration_middleware": {"enabled": "true"}}).enabled is False

    # Disabled pipeline must not spill even a >4,000-token report.
    spill = tmp_path / "disabled-spill"
    disabled = OrchestrationMiddlewarePipeline(
        OrchestrationConfig(enabled=False), spill_dir=spill
    )
    huge = "word " * 6000
    env = disabled.compact_subagent_report(task_id="off-task", raw_output=huge)
    assert not env.spilled and env.artifact_path is None and env.inline_text == huge
    assert not spill.exists()

    cfg = load_orchestration_config({"orchestration_middleware": {"enabled": True}})
    assert cfg.enabled is True
    assert cfg.error_loop.repeat_threshold == 2
    assert cfg.handoff_compactor.max_inline_tokens is None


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
        "prometheus.orchestration.sleep_guard",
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

    r1 = asyncio.run(spawner.spawn(task="Summarise src/a.py", agent_type="explorer", parent_session_id="s1"))
    r2 = asyncio.run(spawner.spawn(task="Summarise src/b.py", agent_type="explorer", parent_session_id="s1"))
    r3 = asyncio.run(
        spawner.spawn(
            task="do web search",
            agent_type="general-purpose",
            tools_subset=["web_search"],
            parent_session_id="s1",
        )
    )
    assert r1.success and r1.text == "SUMMARY OF a.py"
    assert r2.success and r2.text == "SUMMARY OF b.py"
    assert r3.success and r3.text == "WEB SEARCH RESULT"
    assert {t["name"] for t in provider.requests[2].tools} == {"web_search"}


# ---------------------------------------------------------------------------
# Telemetry in subsystem_runs (never tool_calls) + 2nd-failure error hint
# ---------------------------------------------------------------------------


def test_error_hint_fires_on_second_failure_logs_subsystem_runs_and_resets_per_turn(
    tmp_path: Path,
) -> None:
    reg = ToolRegistry()
    reg.register(_FailOrPassTool())
    reg.register(FileReadTool())

    sample = tmp_path / "ok.txt"
    sample.write_text("hello\n", encoding="utf-8")

    tel_db = tmp_path / "telemetry.db"
    telemetry = ToolCallTelemetry(db_path=tel_db)
    pipeline = _enabled_pipeline(tmp_path)

    # Turn 1: 1st failure (no hint), 2nd same-error failure (hint fires BEFORE 3-strike breaker!),
    # model acts on hint and calls read_file -> succeeds cleanly.
    p1 = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="e1", name="probe_tool", input={"command": "fail:boom#1"})],
            [ToolUseBlock(id="e2", name="probe_tool", input={"command": "fail:boom#2"})],
            [ToolUseBlock(id="r1", name="read_file", input={"path": str(sample)})],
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

    assert "[hint]" not in p1.tool_results[0][0]
    assert "[hint]" in p1.tool_results[1][0] and "2 times" in p1.tool_results[1][0]
    assert p1.tool_results[2][1] is False and "hello" in p1.tool_results[2][0]
    assert pipeline.guards.live_run_count() == 0

    # Verify telemetry: tool_calls has ONLY the 3 real tool calls (zero hint rows added;
    # AgentLoop also records its own `_loop_transition` rows), while subsystem_runs
    # recorded the hint row under subsystem='orchestration'.
    with sqlite3.connect(tel_db) as conn:
        tool_rows = conn.execute(
            "SELECT tool_name, error_type FROM tool_calls WHERE tool_name != '_loop_transition' ORDER BY rowid"
        ).fetchall()
        orch_tc = conn.execute(
            "SELECT COUNT(*) FROM tool_calls WHERE tool_name LIKE '%orchestration%' OR error_type LIKE '%hint%'"
        ).fetchone()[0]
        sub_rows = conn.execute(
            "SELECT subsystem, operation, outcome FROM subsystem_runs WHERE subsystem = 'orchestration'"
        ).fetchall()
    assert orch_tc == 0
    assert [r[0] for r in tool_rows] == ["probe_tool", "probe_tool", "read_file"]
    assert sub_rows == [("orchestration", "hint:repeated_error_loop", "success")]

    # Turn 2 in the SAME chat: 1 failure -> success -> 1 failure produces zero hints (reset across turns & on success).
    p2 = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="e3", name="probe_tool", input={"command": "fail:boom#3"})],
            [ToolUseBlock(id="s1", name="probe_tool", input={"command": "pass"})],
            [ToolUseBlock(id="e4", name="probe_tool", input={"command": "fail:boom#4"})],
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
    guards = RunGuards(error_loop=ErrorLoopConfig(enabled=True, repeat_threshold=2))
    k1 = guards.new_run_key()
    k2 = guards.new_run_key()

    assert guards.observe_after_execute(
        k1, tool_name="bash", tool_input={"command": "x"}, output="err", is_error=True
    ) == []
    assert guards.observe_after_execute(
        k2, tool_name="bash", tool_input={"command": "x"}, output="err", is_error=True
    ) == []
    # Different error resets k1; 2nd matching error on k2 emits hint.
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
# Read-before-edit hint ONLY on failed edit + post-permission ordering
# ---------------------------------------------------------------------------


def test_read_before_edit_hints_only_when_edit_fails_never_on_success(tmp_path: Path) -> None:
    existing = tmp_path / "calc.py"
    existing.write_text("def f():\n    return 1\n", encoding="utf-8")

    reg = ToolRegistry()
    reg.register(FileReadTool())
    reg.register(FileEditTool())

    tel_db = tmp_path / "rbe_tel.db"
    telemetry = ToolCallTelemetry(db_path=tel_db)
    perm = _StubPermissionChecker(allow=True)
    pipeline = _enabled_pipeline(tmp_path)

    provider = _ScriptedProvider(
        turns=[
            # 1. Failed unread edit -> emits read_before_edit hint.
            [ToolUseBlock(id="e1", name="edit_file", input={"path": str(existing), "old_str": "NOPE", "new_str": "x"})],
            # 2. Successful unread edit (still haven't called read_file!) -> NO hint!
            [ToolUseBlock(id="e2", name="edit_file", input={"path": str(existing), "old_str": "return 1", "new_str": "return 2"})],
            # 3. Failed edit AFTER file is already known -> NO read_before_edit hint.
            [ToolUseBlock(id="e3", name="edit_file", input={"path": str(existing), "old_str": "MISSING", "new_str": "y"})],
            [TextBlock(text="done")],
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
    res = asyncio.run(loop.run_async(system_prompt="s", user_message="edit", session_id="s-rbe"))
    assert res.text == "done"
    assert "return 2" in existing.read_text(encoding="utf-8")
    assert perm.calls == ["edit_file", "edit_file", "edit_file"]

    assert provider.tool_results[0][1] is True and "read_file" in provider.tool_results[0][0]
    assert provider.tool_results[1][1] is False and "[hint]" not in provider.tool_results[1][0]
    assert provider.tool_results[2][1] is True and "read_file" not in provider.tool_results[2][0]

    # Verify tool_calls has ONLY the 3 real edit_file calls (no second row from the hint);
    # subsystem_runs has 1 orchestration hint row.
    with sqlite3.connect(tel_db) as conn:
        edit_rows = conn.execute(
            "SELECT tool_name, error_type FROM tool_calls WHERE tool_name != '_loop_transition' ORDER BY rowid"
        ).fetchall()
        sr_rows = conn.execute(
            "SELECT operation FROM subsystem_runs WHERE subsystem = 'orchestration'"
        ).fetchall()
    assert [r[0] for r in edit_rows] == ["edit_file", "edit_file", "edit_file"]
    assert sr_rows == [("hint:read_before_edit",)]


def test_hooks_do_not_run_when_permission_checker_denies(tmp_path: Path) -> None:
    existing = tmp_path / "protected.txt"
    existing.write_text("original\n", encoding="utf-8")

    reg = ToolRegistry()
    reg.register(FileEditTool())

    tel_db = tmp_path / "deny_tel.db"
    telemetry = ToolCallTelemetry(db_path=tel_db)
    perm = _StubPermissionChecker(allow=False, reason="blocked by security gate")
    pipeline = _enabled_pipeline(tmp_path)

    provider = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="e1", name="edit_file", input={"path": str(existing), "old_str": "NOPE", "new_str": "x"})],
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
    with sqlite3.connect(tel_db) as conn:
        sr_rows = conn.execute(
            "SELECT operation FROM subsystem_runs WHERE subsystem = 'orchestration'"
        ).fetchall()
    assert sr_rows == []
    assert pipeline.guards.live_run_count() == 0


# ---------------------------------------------------------------------------
# Long subagent reports: >4000 tokens only, plain verbatim head+tail+path,
# outside git status, parent-openable, fail-open on OSError/symlink, cleanup
# ---------------------------------------------------------------------------


def test_handoff_compactor_threshold_verbatim_format_fail_open_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _FakeClock(1_700_000_000.0)
    spill_dir = tmp_path / "spill"
    compactor = HandoffEnvelopeCompactor(
        HandoffCompactorConfig(
            max_inline_tokens=4000,
            head_chars=500,
            tail_chars=500,
            max_retained_files=2,
            max_file_age_sec=3600.0,
        ),
        spill_dir=spill_dir,
        clock=clock,
    )

    # Under 4,000 tokens (~10,000 chars) passes through completely unchanged!
    medium = "HEAD\n" + ("normal finding text\n" * 400) + "TAIL"
    res_med = compactor.compact(task_id="t-med", raw_output=medium)
    assert not res_med.spilled and res_med.artifact_path is None and res_med.inline_text == medium
    assert not spill_dir.exists()

    # Over 4,000 tokens (~25,000 chars) spills to private dir with plain verbatim head + tail + abs path.
    big = "START-MARKER\n" + ("finding detail payload line\n" * 900) + "END-MARKER"
    env1 = compactor.compact(task_id="../unsafe/t1", raw_output=big)
    assert env1.spilled is True
    assert env1.artifact_path is not None
    p1 = Path(env1.artifact_path)
    assert p1.is_absolute() and p1.is_file()
    assert p1.read_text(encoding="utf-8") == big
    assert env1.inline_text.startswith("START-MARKER\n")
    assert "END-MARKER" in env1.inline_text
    assert env1.artifact_path in env1.inline_text
    # No JSON wrapper.
    assert not env1.inline_text.lstrip().startswith("{")

    # Parent in a completely different git workspace can open the spilled file via read_file,
    # and the git workspace stays 100% clean (git status empty).
    parent_ws = tmp_path / "user-repo"
    parent_ws.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=parent_ws, check=True)
    read_tool = FileReadTool()
    read_res = asyncio.run(
        read_tool.execute(
            read_tool.input_model(path=env1.artifact_path, offset=0, limit=5),
            ToolExecutionContext(cwd=parent_ws),
        )
    )
    assert not read_res.is_error and "START-MARKER" in read_res.output
    git_st = subprocess.check_output(["git", "status", "--porcelain"], cwd=parent_ws, text=True)
    assert git_st == ""

    # Age-based cleanup prunes expired file.
    os.utime(p1, (clock.now - 5000.0, clock.now - 5000.0))
    env2 = compactor.compact(task_id="t2", raw_output=big)
    assert not p1.exists()
    assert env2.artifact_path and Path(env2.artifact_path).is_file()

    # Retained-count cleanup prunes oldest fresh file while keeping the newly written one.
    p2 = Path(env2.artifact_path)
    os.utime(p2, (clock.now - 30.0, clock.now - 30.0))
    env3 = compactor.compact(task_id="t3", raw_output=big)
    assert env3.artifact_path
    p3 = Path(env3.artifact_path)
    os.utime(p3, (clock.now - 10.0, clock.now - 10.0))
    env4 = compactor.compact(task_id="t4", raw_output=big)
    assert env4.artifact_path
    p4 = Path(env4.artifact_path)
    assert not p2.exists() and p3.is_file() and p4.is_file()

    # Fail-open on symlink spill dir (must return normal report untouched, never raise).
    outside = tmp_path / "outside"
    outside.mkdir()
    sym_dir = tmp_path / "sym-spill"
    os.symlink(outside, sym_dir)
    sym_compactor = HandoffEnvelopeCompactor(spill_dir=sym_dir)
    env_sym = sym_compactor.compact(task_id="t-sym", raw_output=big)
    assert not env_sym.spilled and env_sym.artifact_path is None and env_sym.inline_text == big

    # Fail-open on OSError (e.g. disk full) — returns normal report untouched, never raises.
    def _disk_full(*args: Any, **kwargs: Any) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr("prometheus.orchestration.handoff_compactor._atomic_write_text", _disk_full)
    env_full = compactor.compact(task_id="t-full", raw_output=big)
    assert not env_full.spilled and env_full.artifact_path is None and env_full.inline_text == big


def test_subagent_spawner_spills_over_4000_tokens_and_records_subsystem_run(tmp_path: Path) -> None:
    tel_db = tmp_path / "sub_tel.db"
    telemetry = ToolCallTelemetry(db_path=tel_db)
    pipeline = _enabled_pipeline(tmp_path)
    reg = ToolRegistry()
    reg.register(FileReadTool())

    big_reply = "REPORT-HEAD\n" + ("audit observation line payload\n" * 900) + "REPORT-TAIL"
    provider = _ScriptedProvider(turns=[[TextBlock(text=big_reply)]])
    spawner = SubagentSpawner(
        provider=provider,
        parent_tool_registry=reg,
        cwd=tmp_path,
        telemetry=telemetry,
        orchestration_pipeline=pipeline,
        tool_result_max=4000,
    )
    res = asyncio.run(spawner.spawn(task="audit repo", agent_type="explorer"))
    assert res.success
    assert res.metadata.get("handoff_spilled") is True
    assert "REPORT-HEAD" in res.text and "REPORT-TAIL" in res.text
    assert res.metadata["handoff_artifact_path"] in res.text

    with sqlite3.connect(tel_db) as conn:
        tc_rows = conn.execute("SELECT COUNT(*) FROM tool_calls").fetchone()[0]
        sr_rows = conn.execute(
            "SELECT subsystem, operation, outcome FROM subsystem_runs WHERE subsystem = 'orchestration'"
        ).fetchall()
    assert tc_rows == 0
    assert sr_rows == [("orchestration", "handoff_compacted", "success")]


# ---------------------------------------------------------------------------
# Byte-identical real-loop parity when OFF + enabled-only [hint] stripping
# ---------------------------------------------------------------------------


def test_real_loop_with_pipeline_off_sends_byte_identical_requests(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"

    def _run(pipeline: Any) -> tuple[str, list[dict[str, Any]]]:
        target.write_text("initial\n", encoding="utf-8")
        reg = ToolRegistry()
        reg.register(FileReadTool())
        reg.register(FileEditTool())
        reg.register(_FailOrPassTool())
        provider = _ScriptedProvider(
            turns=[
                [ToolUseBlock(id="e1", name="edit_file", input={"path": str(target), "old_str": "NOPE", "new_str": "x"})],
                [ToolUseBlock(id="p1", name="probe_tool", input={"command": "fail:err#1"})],
                [ToolUseBlock(id="p2", name="probe_tool", input={"command": "fail:err#2"})],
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
                    {"role": m.role, "blocks": [repr(b) for b in m.content]}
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


def test_hint_stripping_before_circuit_breaker_only_runs_when_pipeline_enabled(tmp_path: Path) -> None:
    """When OFF, tool errors literally containing '\\n\\n[hint] ' with different suffixes stay distinct."""

    class _HintSuffixTool(BaseTool):
        name = "hint_tool"
        description = "Emits errors with distinct text after a literal [hint] marker."
        input_model = _CmdInput

        async def execute(self, arguments: _CmdInput, context: ToolExecutionContext) -> ToolResult:
            return ToolResult(output=f"base\n\n[hint] {arguments.command}", is_error=True)

    def _run(pipeline: Any) -> str:
        reg = ToolRegistry()
        reg.register(_HintSuffixTool())
        provider = _ScriptedProvider(
            turns=[
                [ToolUseBlock(id="h1", name="hint_tool", input={"command": "alpha"})],
                [ToolUseBlock(id="h2", name="hint_tool", input={"command": "beta"})],
                [ToolUseBlock(id="h3", name="hint_tool", input={"command": "gamma"})],
                [TextBlock(text="completed_all_four")],
            ]
        )
        loop = AgentLoop(
            provider=provider,
            tool_registry=reg,
            cwd=tmp_path,
            orchestration_pipeline=pipeline,
        )
        return asyncio.run(loop.run_async(system_prompt="s", user_message="go", session_id="s-strip")).text

    # When OFF, "base\n\n[hint] alpha/beta/gamma" are NOT stripped -> 3 distinct errors -> breaker does NOT trip!
    assert _run(None) == "completed_all_four"
    assert _run(OrchestrationMiddlewarePipeline(OrchestrationConfig(enabled=False))) == "completed_all_four"
    # When ON, stripping "\n\n[hint] ..." collapses all 3 to "base" -> AgentLoop's 3-strike breaker trips!
    assert _run(_enabled_pipeline(tmp_path)) != "completed_all_four"


def test_empty_error_hint_stripped_for_breaker_and_repeat_detector(tmp_path: Path) -> None:
    """Empty-content tool errors produce leading '[hint] ' (no '\\n\\n'); both breaker and repeat detector strip it."""

    class _EmptyErrTool(BaseTool):
        name = "empty_err"
        description = "Always returns empty error output."
        input_model = _CmdInput

        async def execute(self, arguments: _CmdInput, context: ToolExecutionContext) -> ToolResult:
            return ToolResult(output="", is_error=True)

    reg = ToolRegistry()
    reg.register(_EmptyErrTool())
    provider = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="e1", name="empty_err", input={"command": "c1"})],
            [ToolUseBlock(id="e2", name="empty_err", input={"command": "c2"})],
            [ToolUseBlock(id="e3", name="empty_err", input={"command": "c3"})],
            [TextBlock(text="should_not_reach")],
        ]
    )
    loop = AgentLoop(
        provider=provider,
        tool_registry=reg,
        cwd=tmp_path,
        orchestration_pipeline=_enabled_pipeline(tmp_path),
    )
    res = asyncio.run(loop.run_async(system_prompt="s", user_message="go", session_id="s-empty-err"))
    # Attempt 2 gets leading "[hint] ..." with no "\n\n" prefix, and attempt 3 still trips breaker.
    assert provider.tool_results[1][0].startswith("[hint] ")
    assert res.text != "should_not_reach"

    # Also verify _ProgressRepeatDetector still detects 3 identical read-only failing calls
    # even when attempt 2 has "\n\n[hint] ..." appended.
    class _ReadOnlyErrTool(BaseTool):
        name = "ro_err"
        description = "Read-only tool that always returns the same error."
        input_model = _CmdInput

        def is_read_only(self, arguments: _CmdInput | None = None) -> bool:
            return True

        async def execute(self, arguments: _CmdInput, context: ToolExecutionContext) -> ToolResult:
            return ToolResult(output="not found", is_error=True)

    ro_reg = ToolRegistry()
    ro_reg.register(_ReadOnlyErrTool())
    ro_provider = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="r1", name="ro_err", input={"command": "q1"})],
            [ToolUseBlock(id="r2", name="ro_err", input={"command": "q2"})],
            [ToolUseBlock(id="r3", name="ro_err", input={"command": "q3"})],
            [ToolUseBlock(id="r4", name="ro_err", input={"command": "q4"})],
            [ToolUseBlock(id="r5", name="ro_err", input={"command": "q5"})],
            [ToolUseBlock(id="r6", name="ro_err", input={"command": "q6"})],
            [TextBlock(text="should_not_reach_ro")],
        ]
    )
    ro_loop = AgentLoop(
        provider=ro_provider,
        tool_registry=ro_reg,
        cwd=tmp_path,
        orchestration_pipeline=_enabled_pipeline(tmp_path),
    )
    ro_res = asyncio.run(ro_loop.run_async(system_prompt="s", user_message="go", session_id="s-ro-err"))
    assert "\n\n[hint] " in ro_provider.tool_results[1][0]
    assert ro_res.text != "should_not_reach_ro"


def test_handoff_preexisting_permissive_dir_tightened_to_0700_and_fail_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spill = tmp_path / "preexisting-spill"
    spill.mkdir(mode=0o755)
    os.chmod(spill, 0o755)
    assert (stat.S_IMODE(os.lstat(spill).st_mode) & 0o077) != 0

    comp = HandoffEnvelopeCompactor(
        HandoffCompactorConfig(enabled=True, max_inline_tokens=4000, head_chars=200, tail_chars=200),
        spill_dir=spill,
    )
    big = "X" * 24000
    env = comp.compact(task_id="tighten-1", raw_output=big)
    assert env.spilled is True
    assert (stat.S_IMODE(os.lstat(spill).st_mode) & 0o077) == 0

    # Real SecurityGate allows reading the spilled report path without confirmation.
    assert env.artifact_path is not None
    decision = SecurityGate().evaluate("read_file", file_path=env.artifact_path)
    assert decision.allowed is True
    assert decision.requires_confirmation is False

    # If chmod cannot tighten a permissive directory, compact() fails open instead of writing into it.
    spill2 = tmp_path / "sticky-permissive"
    spill2.mkdir(mode=0o755)
    os.chmod(spill2, 0o755)
    comp2 = HandoffEnvelopeCompactor(
        HandoffCompactorConfig(enabled=True, max_inline_tokens=4000),
        spill_dir=spill2,
    )

    def _boom_chmod(*args: Any, **kwargs: Any) -> None:
        raise OSError("chmod refused")

    monkeypatch.setattr(os, "chmod", _boom_chmod)
    env2 = comp2.compact(task_id="tighten-fail", raw_output=big)
    assert env2.spilled is False
    assert env2.inline_text == big


def test_subagent_spawner_fail_open_on_runtime_error_and_skips_bot_runs(tmp_path: Path) -> None:
    reg = ToolRegistry()
    reg.register(FileReadTool())
    big_report = "HEAD\n" + ("word " * 5000) + "\nTAIL"

    class _ExplodingPipeline:
        enabled = True

        def compact_subagent_report(self, **kwargs: Any) -> Any:
            raise RuntimeError("symlink loop")

    provider = _ScriptedProvider(turns=[[TextBlock(text=big_report)]])
    spawner = SubagentSpawner(
        provider=provider,
        parent_tool_registry=reg,
        cwd=tmp_path,
        orchestration_pipeline=_ExplodingPipeline(),
        tool_result_max=4000,
    )
    res = asyncio.run(spawner.spawn(task="audit", agent_type="explorer"))
    assert res.success is True
    assert res.text == big_report
    assert not res.metadata.get("handoff_spilled")

    # Bot runs skip handoff spilling so bot reports never enter the owner's temp spill dir.
    spill_dir = tmp_path / "bot-spill"
    pipeline = _enabled_pipeline(spill_dir)
    bot_provider = _ScriptedProvider(turns=[[TextBlock(text=big_report)]])
    bot_spawner = SubagentSpawner(
        provider=bot_provider,
        parent_tool_registry=reg,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
        tool_result_max=4000,
    )
    from prometheus.engine.tool_context import bot_budget_meter_context, bot_run_context

    class _NoopMeter:
        def wrap_provider(self, prov: Any) -> Any:
            return prov

    with bot_run_context("helper-bot"), bot_budget_meter_context(_NoopMeter()):
        bot_res = asyncio.run(bot_spawner.spawn(task="audit", agent_type="explorer"))
    assert bot_res.success is True
    assert bot_res.text == big_report
    assert not bot_res.metadata.get("handoff_spilled")
    assert not spill_dir.exists()


def test_handoff_explicit_max_inline_tokens_override_and_nonfinite_age(tmp_path: Path) -> None:
    cfg = load_orchestration_config(
        {
            "orchestration_middleware": {
                "enabled": True,
                "handoff_compactor": {
                    "max_inline_tokens": 500,
                    "max_file_age_sec": float("inf"),
                },
            }
        }
    )
    assert cfg.handoff_compactor.max_inline_tokens == 500
    assert cfg.handoff_compactor.max_file_age_sec == 7 * 86400.0

    # Explicit config max_inline_tokens (500) is respected even when caller passes tool_result_max=4000.
    pipeline = OrchestrationMiddlewarePipeline(cfg, spill_dir=tmp_path / "override-spill")
    mid_report = "token " * 1000  # ~1500 tokens: > 500, < 4000
    env = pipeline.compact_subagent_report(task_id="ovr", raw_output=mid_report, max_inline_tokens=4000)
    assert env.spilled is True


def test_read_before_edit_skips_symlinks_even_with_decided_path_and_canonicalizes_cwd(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    target = real_dir / "mod.py"
    target.write_text("x = 1\n", encoding="utf-8")

    # Symlink target must be skipped even when decided_path is already resolved.
    link = real_dir / "link.py"
    link.symlink_to(target)
    guards = RunGuards()
    rk = guards.new_run_key()
    note = guards.inspect_before_execute(
        rk,
        tool_name="edit_file",
        tool_input={"path": str(link)},
        cwd=str(real_dir),
        decided_path=str(target.resolve()),
    )
    assert note.unread_existing_edit_path is None

    # Symlinked cwd (like /tmp -> /private/tmp): read via symlink dir matches edit via real dir.
    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(real_dir)
    guards.observe_after_execute(
        rk,
        tool_name="read_file",
        tool_input={"path": "mod.py"},
        output="x = 1\n",
        is_error=False,
        cwd=str(dir_link),
        decided_path=str(target.resolve()),
    )
    note_after = guards.inspect_before_execute(
        rk,
        tool_name="edit_file",
        tool_input={"path": "mod.py"},
        cwd=str(dir_link),
        decided_path=None,
    )
    assert note_after.unread_existing_edit_path is None
    guards.end_run(rk)


def test_bare_run_loop_web_path_runs_orchestration_pipeline_and_cleans_up(tmp_path: Path) -> None:
    reg = ToolRegistry()
    reg.register(_FailOrPassTool())
    pipeline = _enabled_pipeline(tmp_path)
    provider = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="w1", name="probe_tool", input={"command": "fail:web#1"})],
            [ToolUseBlock(id="w2", name="probe_tool", input={"command": "fail:web#2"})],
            [TextBlock(text="web ok")],
        ]
    )
    ctx = LoopContext(
        provider=provider,
        model="test-model",
        system_prompt="s",
        max_tokens=512,
        tool_registry=reg,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    async def _drain() -> list[Any]:
        events: list[Any] = []
        async for ev in run_loop(
            ctx,
            [ConversationMessage(role="user", content=[TextBlock(text="go")])],
            session_id="web-1",
        ):
            events.append(ev)
        return events

    events = asyncio.run(_drain())
    assert events
    assert "[hint]" in provider.tool_results[1][0]
    assert pipeline.guards.live_run_count() == 0
