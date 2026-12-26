"""Deterministic unit and integration tests for P0 orchestration middlewares.

Covers:
1. LoopCircuitBreakerMiddleware (ReadBeforeEditPrecondition, consecutive hard
   error cap, structured-output retry cap, config toggles, session isolation).
2. TaskWatchdogMiddleware (idle STALL_WARNING, activity reset, hard-timeout
   auto-reap, parent session teardown reaping, daemon exclusion).
3. HandoffEnvelopeCompactor (inline <= 4,000 cap, structured JSON fields,
   spill-to-disk under .prometheus/handoffs/<task_id>.md, path sanitization).
4. CapabilityTierGateMiddleware + SpawnDeduplicatorMiddleware (read_only_explore
   default, WriteIntentContract unlock & rejection mode, exact + near-duplicate
   TTL deduplication, force_respawn escape hatch).
5. ZeroSleepPollingGuard (shell sleep loops, inline python/node sleep, no false
   positives on echo/grep/normal commands).
6. System-1 P(__none__) Sampler Guard (Inkling-2-Mini profile, tools=[] +
   single-token logit_bias -100, OpenAICompatProvider + StubProvider + AgentLoop
   wire verification).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from prometheus.coordinator.subagent import SubagentSpawner
from prometheus.engine.agent_loop import AgentLoop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.orchestration import (
    CapabilityTierGateConfig,
    CapabilityTierGateMiddleware,
    HandoffCompactorConfig,
    HandoffEnvelopeCompactor,
    LoopCircuitBreakerConfig,
    LoopCircuitBreakerMiddleware,
    OrchestrationConfig,
    OrchestrationMiddlewarePipeline,
    SamplerGuard,
    SamplerGuardConfig,
    SamplerGuardProfile,
    SpawnDeduplicatorConfig,
    SpawnDeduplicatorMiddleware,
    SpawnDecision,
    SpawnRequest,
    TaskWatchdogConfig,
    TaskWatchdogMiddleware,
    ToolCallEvent,
    ToolOutcomeEvent,
    WriteIntentContract,
    ZeroSleepPollingConfig,
    ZeroSleepPollingGuard,
    extract_p_none,
    load_orchestration_config,
)
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ModelProvider,
)
from prometheus.providers.openai_compat import OpenAICompatProvider
from prometheus.providers.stub import StubProvider
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolRegistry, ToolResult
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Helpers (clean-room generic test doubles)
# ---------------------------------------------------------------------------


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _DummyReadInput(BaseModel):
    path: str


class _DummyEditInput(BaseModel):
    path: str
    content: str = ""


class _DummyBashInput(BaseModel):
    command: str


class _DummyReadTool(BaseTool):
    name = "read_file"
    description = "Read a file."
    input_model = _DummyReadInput

    async def execute(self, arguments: _DummyReadInput, context: ToolExecutionContext) -> ToolResult:
        p = Path(arguments.path)
        if not p.is_absolute():
            p = context.cwd / p
        return ToolResult(output=p.read_text(encoding="utf-8"))


class _DummyEditTool(BaseTool):
    name = "edit_file"
    description = "Edit a file."
    input_model = _DummyEditInput

    async def execute(self, arguments: _DummyEditInput, context: ToolExecutionContext) -> ToolResult:
        p = Path(arguments.path)
        if not p.is_absolute():
            p = context.cwd / p
        p.write_text(arguments.content, encoding="utf-8")
        return ToolResult(output=f"edited {p.name}")


class _DummyBashTool(BaseTool):
    name = "bash"
    description = "Run a shell command."
    input_model = _DummyBashInput

    async def execute(self, arguments: _DummyBashInput, context: ToolExecutionContext) -> ToolResult:
        return ToolResult(output=f"ran: {arguments.command}")


class _DummyFailingTool(BaseTool):
    name = "flaky_tool"
    description = "Always returns a hard error."
    input_model = _DummyBashInput

    async def execute(self, arguments: _DummyBashInput, context: ToolExecutionContext) -> ToolResult:
        return ToolResult(output="boom: command failed", is_error=True)


class _ScriptedProvider(ModelProvider):
    """Deterministic scripted provider that records requests and yields canned turns."""

    def __init__(self, turns: list[list[Any]]) -> None:
        self._turns = list(turns)
        self.requests: list[ApiMessageRequest] = []

    async def stream_message(self, request: ApiMessageRequest):
        self.requests.append(request)
        blocks = self._turns.pop(0) if self._turns else [TextBlock(text="done")]
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=blocks),
            usage=UsageSnapshot(input_tokens=10, output_tokens=5),
            stop_reason="stop",
        )


# ---------------------------------------------------------------------------
# 1. LoopCircuitBreakerMiddleware
# ---------------------------------------------------------------------------


def test_read_before_edit_blocks_unread_existing_file_and_allows_after_read(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")

    cb = LoopCircuitBreakerMiddleware()

    # Blocked before Read.
    dec = cb.pre_tool_call(
        ToolCallEvent(session_id="s1", tool_name="edit_file", tool_input={"path": str(target)})
    )
    assert not dec.allowed
    assert dec.code == "READ_BEFORE_EDIT_REQUIRED"
    assert "read_file" in dec.hint.lower()

    # Write on a brand-new (non-existent) file is allowed.
    new_file = tmp_path / "brand_new.py"
    dec_new = cb.pre_tool_call(
        ToolCallEvent(session_id="s1", tool_name="write_file", tool_input={"path": str(new_file)})
    )
    assert dec_new.allowed

    # After successful Read, Edit is allowed in that session (but still blocked in another session).
    cb.post_tool_call(
        ToolOutcomeEvent(
            session_id="s1",
            tool_name="read_file",
            tool_input={"path": str(target)},
            output="x = 1\n",
            is_error=False,
        )
    )
    assert cb.pre_tool_call(
        ToolCallEvent(session_id="s1", tool_name="edit_file", tool_input={"path": str(target)})
    ).allowed
    assert not cb.pre_tool_call(
        ToolCallEvent(session_id="s2", tool_name="edit_file", tool_input={"path": str(target)})
    ).allowed


def test_circuit_breaker_trips_on_two_consecutive_hard_errors_and_resets_on_success() -> None:
    cb = LoopCircuitBreakerMiddleware(LoopCircuitBreakerConfig(max_consecutive_hard_errors=2))

    # First error -> warning, not halted yet.
    a1 = cb.post_tool_call(
        ToolOutcomeEvent(
            session_id="s1", tool_name="bash", tool_input={"command": "false"}, output="exit 1", is_error=True
        )
    )
    assert not a1.halt
    assert not cb.is_tripped("s1")

    # Success resets the streak.
    cb.post_tool_call(
        ToolOutcomeEvent(
            session_id="s1", tool_name="bash", tool_input={"command": "true"}, output="ok", is_error=False
        )
    )

    # Two consecutive errors -> trips and blocks subsequent tool calls.
    a2 = cb.post_tool_call(
        ToolOutcomeEvent(
            session_id="s1", tool_name="bash", tool_input={"command": "bad1"}, output="err1", is_error=True
        )
    )
    assert not a2.halt
    a3 = cb.post_tool_call(
        ToolOutcomeEvent(
            session_id="s1", tool_name="bash", tool_input={"command": "bad2"}, output="err2", is_error=True
        )
    )
    assert a3.halt
    assert a3.status == "escalated_error"
    assert a3.diagnostic["reason"] == "consecutive_hard_errors"
    assert cb.is_tripped("s1")

    # Subsequent pre_tool_call is blocked with structured escalation metadata.
    blocked = cb.pre_tool_call(
        ToolCallEvent(session_id="s1", tool_name="read_file", tool_input={"path": "foo.py"})
    )
    assert not blocked.allowed
    assert blocked.code == "CIRCUIT_BREAKER_OPEN"
    assert blocked.metadata["status"] == "escalated_error"


def test_circuit_breaker_trips_on_three_structured_output_retries() -> None:
    cb = LoopCircuitBreakerMiddleware(LoopCircuitBreakerConfig(max_structured_output_retries=3))

    for attempt in range(2):
        act = cb.record_structured_output_failure(
            "s-schema",
            error_detail=f"Output does not match required schema (attempt {attempt + 1})",
        )
        assert not act.halt

    tripped = cb.record_structured_output_failure(
        "s-schema",
        error_detail="Output does not match required schema: missing required property 'summary'",
    )
    assert tripped.halt
    assert tripped.status == "escalated_error"
    assert tripped.diagnostic["reason"] == "structured_output_retry_limit"
    assert tripped.diagnostic["retry_count"] == 3
    assert cb.is_tripped("s-schema")


# ---------------------------------------------------------------------------
# 2. TaskWatchdogMiddleware
# ---------------------------------------------------------------------------


def test_task_watchdog_idle_warning_activity_reset_and_hard_timeout_reap() -> None:
    clock = _FakeClock(1000.0)
    stalls = []
    reaped_calls = []
    status_updates = []

    wd = TaskWatchdogMiddleware(
        TaskWatchdogConfig(idle_timeout_sec=180.0, hard_timeout_sec=900.0),
        clock=clock,
        reap_fn=lambda lease, reason: reaped_calls.append((lease.task_id, lease.pid, reason)) or True,
        on_stall=stalls.append,
        on_status_update=lambda tid, status, reason: status_updates.append((tid, status, reason)),
    )

    wd.register("task-1", parent_session_id="sess-A", pid=4242, worker_id="worker-1")

    # Before idle threshold -> no warning.
    clock.advance(100.0)
    w, r = wd.check_all()
    assert not w and not r

    # Cross 180s idle -> emits structured STALL_WARNING once.
    clock.advance(85.0)
    w, r = wd.check_all()
    assert len(w) == 1
    assert w[0].code == "STALL_WARNING"
    assert w[0].task_id == "task-1"
    assert w[0].pid == 4242
    assert len(stalls) == 1
    assert not r

    # Second check without activity does not spam duplicate warning.
    clock.advance(10.0)
    w2, _ = wd.check_all()
    assert not w2

    # Activity resets idle timer (and clears stall_warned).
    assert wd.record_activity("task-1")
    clock.advance(181.0)
    w3, _ = wd.check_all()
    assert len(w3) == 1

    # Cross 900s hard timeout -> auto-reaps and updates status to failed.
    clock.advance(600.0)
    _, reaped = wd.check_all()
    assert len(reaped) == 1
    assert reaped[0].task_id == "task-1"
    assert reaped[0].reaped is True
    assert "hard_timeout_exceeded" in reaped[0].reason
    assert status_updates[-1][:2] == ("task-1", "failed")
    assert wd.active_leases() == []


def test_task_watchdog_reaps_owned_non_daemon_tasks_on_session_close() -> None:
    clock = _FakeClock(500.0)
    reaped_ids: list[str] = []
    wd = TaskWatchdogMiddleware(
        clock=clock,
        reap_fn=lambda lease, reason: reaped_ids.append(lease.task_id) or True,
    )

    wd.register("t-owned-1", parent_session_id="sess-1", pid=101, is_daemon=False)
    wd.register("t-owned-2", parent_session_id="sess-1", pid=102, is_daemon=False)
    wd.register("t-daemon", parent_session_id="sess-1", pid=103, is_daemon=True)
    wd.register("t-other", parent_session_id="sess-2", pid=104, is_daemon=False)

    results = wd.on_session_close("sess-1")
    assert {r.task_id for r in results} == {"t-owned-1", "t-owned-2"}
    assert set(reaped_ids) == {"t-owned-1", "t-owned-2"}
    # Daemon and other-session tasks remain active.
    remaining = {lease.task_id for lease in wd.active_leases()}
    assert remaining == {"t-daemon", "t-other"}


# ---------------------------------------------------------------------------
# 3. HandoffEnvelopeCompactor
# ---------------------------------------------------------------------------


def test_handoff_compactor_inline_and_spill_to_disk(tmp_path: Path) -> None:
    compactor = HandoffEnvelopeCompactor(
        HandoffCompactorConfig(max_inline_chars=4000, spill_dir_rel=".prometheus/handoffs"),
        workspace_root=tmp_path,
    )

    # Small output stays inline without spilling.
    small = compactor.compact(
        task_id="worker-small",
        raw_output="- Checked src/service/handler.py\n- 12 passed in 0.4s",
        status="completed",
    )
    assert not small.spilled
    assert small.artifact_path is None
    assert len(small.inline_text) <= 4000
    assert "src/service/handler.py" in small.files_changed
    assert "12 passed" in small.test_result

    # Oversized output (>4,000 chars) spills full body to .prometheus/handoffs/<task_id>.md.
    huge_output = (
        "- Updated src/core/engine.py and tests/test_engine.py\n"
        "- 42 passed, 0 failed\n"
        + ("log detail line " * 600)
    )
    assert len(huge_output) > 9000
    spilled = compactor.compact(
        task_id="../unsafe/task:99",
        raw_output=huge_output,
        status="completed",
    )
    assert spilled.spilled is True
    assert len(spilled.inline_text) <= 4000
    assert spilled.artifact_path is not None
    assert spilled.artifact_path.startswith(".prometheus/handoffs/")
    # Sanitized path never escapes spill dir.
    disk_file = tmp_path / spilled.artifact_path
    assert disk_file.is_file()
    assert disk_file.read_text(encoding="utf-8") == huge_output
    parsed = json.loads(spilled.inline_text)
    assert set(parsed.keys()) == {
        "status",
        "files_changed",
        "test_result",
        "key_findings",
        "artifact_path",
    }
    assert parsed["artifact_path"] == spilled.artifact_path


# ---------------------------------------------------------------------------
# 4. CapabilityTierGateMiddleware + SpawnDeduplicatorMiddleware
# ---------------------------------------------------------------------------


def test_capability_tier_gate_defaults_to_read_only_and_unlocks_with_contract() -> None:
    gate = CapabilityTierGateMiddleware(
        CapabilityTierGateConfig(fast_tier_model="fast-explore-model")
    )

    # Without WriteIntentContract, general-purpose is downgraded to read_only_explore.
    req = SpawnRequest(
        parent_session_id="sess-1",
        task="Inspect routing logic in src/router.py",
        agent_type="general-purpose",
    )
    dec = gate.evaluate(req, SpawnDecision())
    assert dec.allowed
    assert dec.tier == "read_only_explore"
    assert dec.fast_tier_eligible is True
    assert dec.effective_tools == ["read_file", "grep", "glob"]
    assert dec.effective_model == "fast-explore-model"
    assert dec.effective_max_turns == 12

    # With valid WriteIntentContract, mutating_worker is unlocked.
    contract = WriteIntentContract(
        target_files=("src/router.py",),
        verification_cmd="pytest tests/test_router.py",
        done_criteria="All routing tests pass",
    )
    req_write = SpawnRequest(
        parent_session_id="sess-1",
        task="Fix timeout handling in src/router.py",
        agent_type="worker",
        write_intent=contract,
    )
    dec_write = gate.evaluate(req_write, SpawnDecision())
    assert dec_write.allowed
    assert dec_write.tier == "mutating_worker"
    assert dec_write.fast_tier_eligible is False
    assert dec_write.effective_agent_type == "worker"

    # Strict mode rejects mutating spawn lacking contract.
    strict_gate = CapabilityTierGateMiddleware(
        CapabilityTierGateConfig(downgrade_on_missing_contract=False)
    )
    dec_blocked = strict_gate.evaluate(req, SpawnDecision())
    assert not dec_blocked.allowed
    assert "WriteIntentContract" in dec_blocked.reason


def test_spawn_deduplicator_exact_near_duplicate_ttl_and_force_respawn() -> None:
    clock = _FakeClock(100.0)
    dedup = SpawnDeduplicatorMiddleware(
        SpawnDeduplicatorConfig(ttl_sec=900.0, jaccard_threshold=0.65),
        clock=clock,
    )

    req1 = SpawnRequest(
        parent_session_id="sess-1",
        task="Audit error handling in src/service/worker.py and report edge cases",
        agent_type="explorer",
    )
    d1 = dedup.evaluate(req1, SpawnDecision(), candidate_task_id="sub-1")
    assert d1.allowed and not d1.deduplicated

    # Exact duplicate within TTL is deduplicated.
    d2 = dedup.evaluate(req1, SpawnDecision(), candidate_task_id="sub-2")
    assert d2.deduplicated and not d2.allowed
    assert d2.existing_task_id == "sub-1"

    # Near-duplicate within TTL (high token overlap) is also deduplicated.
    req_near = SpawnRequest(
        parent_session_id="sess-1",
        task="Audit error handling in src/service/worker.py and report any edge cases",
        agent_type="explorer",
    )
    d3 = dedup.evaluate(req_near, SpawnDecision(), candidate_task_id="sub-3")
    assert d3.deduplicated
    assert d3.existing_task_id == "sub-1"

    # force_respawn=True bypasses deduplication.
    req_force = SpawnRequest(
        parent_session_id="sess-1",
        task=req1.task,
        agent_type="explorer",
        force_respawn=True,
    )
    d4 = dedup.evaluate(req_force, SpawnDecision(), candidate_task_id="sub-4")
    assert d4.allowed and not d4.deduplicated

    # After 15-minute TTL expires, identical spawn is allowed again.
    clock.advance(901.0)
    d5 = dedup.evaluate(req1, SpawnDecision(), candidate_task_id="sub-5")
    assert d5.allowed and not d5.deduplicated


# ---------------------------------------------------------------------------
# 5. ZeroSleepPollingGuard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "sleep 5",
        "sleep 10 && curl -s http://127.0.0.1:8000/health",
        "while true; do sleep 2; cat status.txt; done",
        "python3 -c 'import time; time.sleep(3)'",
        "FOO=1 /bin/sleep 1",
    ],
)
def test_zero_sleep_polling_guard_blocks_sleep_loops(cmd: str) -> None:
    guard = ZeroSleepPollingGuard(ZeroSleepPollingConfig(enabled=True))
    dec = guard.pre_tool_call(
        ToolCallEvent(session_id="s1", tool_name="bash", tool_input={"command": cmd})
    )
    assert not dec.allowed
    assert dec.code == "ZERO_SLEEP_POLLING"
    assert "await_tasks" in dec.hint


@pytest.mark.parametrize(
    "cmd",
    [
        "echo 'do not sleep on this bug'",
        "grep -rn sleep src/",
        "pytest tests/test_sleep_guard.py",
        "git status -sb",
    ],
)
def test_zero_sleep_polling_guard_allows_non_polling_commands(cmd: str) -> None:
    guard = ZeroSleepPollingGuard(ZeroSleepPollingConfig(enabled=True))
    dec = guard.pre_tool_call(
        ToolCallEvent(session_id="s1", tool_name="bash", tool_input={"command": cmd})
    )
    assert dec.allowed


# ---------------------------------------------------------------------------
# 6. System-1 P(__none__) Sampler Guard + OpenAI/vLLM wire dispatch
# ---------------------------------------------------------------------------


def test_sampler_guard_triggers_for_inkling_2_mini_at_threshold() -> None:
    guard = SamplerGuard(
        SamplerGuardConfig(
            enabled=True,
            profiles=(
                SamplerGuardProfile(
                    name="inkling-2-mini",
                    model_patterns=("inkling-2-mini",),
                    call_start_token_id=151657,
                    none_threshold=0.90,
                    bias_value=-100.0,
                ),
            ),
        )
    )
    sample_tools = [{"name": "read_file", "description": "Read file", "input_schema": {}}]

    # Below threshold -> pass through untouched.
    low = guard.evaluate(model="Inkling-2-Mini", p_none=0.89, tools=sample_tools)
    assert not low.triggered
    assert low.effective_tools == sample_tools
    assert low.logit_bias is None

    # At/above threshold -> tools=[] AND logit_bias={call_start_token_id: -100}.
    high = guard.evaluate(model="local/Inkling-2-Mini-Q4", p_none=0.93, tools=sample_tools)
    assert high.triggered
    assert high.effective_tools == []
    assert high.logit_bias == {"151657": -100.0}

    # Unlisted model -> untouched even at P(__none__) = 0.99.
    other = guard.evaluate(model="other-model-70b", p_none=0.99, tools=sample_tools)
    assert not other.triggered
    assert other.effective_tools == sample_tools
    assert other.logit_bias is None

    # extract_p_none handles dict, float, and duck-typed Pick.
    assert extract_p_none({"p_none": 0.95}) == 0.95
    assert extract_p_none({"probs": {"__none__": 0.91}}) == 0.91


def test_openai_compat_and_stub_providers_serialize_tools_empty_and_logit_bias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[dict[str, Any]] = []

    class _FakeResponse:
        status_code = 200
        text = ""

        def raise_for_status(self) -> None:
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            chunk = {
                "choices": [{"delta": {"content": "hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            }
            yield f"data: {json.dumps(chunk)}"
            yield "data: [DONE]"

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method: str, url: str, json: dict[str, Any], headers: Any = None):
            captured_payloads.append(json)
            return _FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)

    req = ApiMessageRequest(
        model="Inkling-2-Mini",
        messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])],
        tools=[],
        logit_bias={"151657": -100.0},
        explicit_empty_tools=True,
    )

    async def _run() -> None:
        p1 = OpenAICompatProvider(base_url="http://127.0.0.1:9999/v1", api_key="test-key")
        async for _ in p1.stream_message(req):
            pass
        p2 = StubProvider(base_url="http://127.0.0.1:9999")
        async for _ in p2.stream_message(req):
            pass

    asyncio.run(_run())
    assert len(captured_payloads) == 2
    for payload in captured_payloads:
        assert payload["tools"] == []
        assert payload["logit_bias"] == {"151657": -100.0}


# ---------------------------------------------------------------------------
# End-to-end integration with AgentLoop & SubagentSpawner
# ---------------------------------------------------------------------------


def test_agent_loop_end_to_end_with_p0_pipeline_and_sampler_guard(tmp_path: Path) -> None:
    existing = tmp_path / "notes.txt"
    existing.write_text("original\n", encoding="utf-8")

    reg = ToolRegistry()
    reg.register(_DummyReadTool())
    reg.register(_DummyEditTool())
    reg.register(_DummyBashTool())
    reg.register(_DummyFailingTool())

    pipeline = OrchestrationMiddlewarePipeline(
        OrchestrationConfig(enabled=True),
        workspace_root=tmp_path,
    )

    # Script: (1) attempt unread Edit -> blocked; (2) attempt sleep in Bash -> blocked;
    # (3) Read file -> succeeds; (4) Edit file -> succeeds; (5) final text.
    provider = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="t1", name="edit_file", input={"path": str(existing), "content": "bad"})],
            [ToolUseBlock(id="t2", name="bash", input={"command": "sleep 3"})],
            [ToolUseBlock(id="t3", name="read_file", input={"path": str(existing)})],
            [ToolUseBlock(id="t4", name="edit_file", input={"path": str(existing), "content": "updated"})],
            [TextBlock(text="all done")],
        ]
    )

    loop = AgentLoop(
        provider=provider,
        model="Inkling-2-Mini",
        tool_registry=reg,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    res = asyncio.run(loop.run_async(system_prompt="test", user_message="update notes", session_id="s-int"))
    assert res.text == "all done"
    assert existing.read_text(encoding="utf-8") == "updated"

    # Now verify SamplerGuard fires via AgentLoop when instinct_p_none >= 0.90.
    p_guard = _ScriptedProvider(turns=[[TextBlock(text="plain answer")]])
    loop_guard = AgentLoop(
        provider=p_guard,
        model="Inkling-2-Mini",
        tool_registry=reg,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
        tool_metadata={"instinct_p_none": 0.95},
    )
    res2 = asyncio.run(loop_guard.run_async(system_prompt="test", user_message="hello"))
    assert res2.text == "plain answer"
    assert p_guard.requests[0].tools == []
    assert p_guard.requests[0].explicit_empty_tools is True
    assert p_guard.requests[0].logit_bias == {"151657": -100.0}


def test_subagent_spawner_end_to_end_p0_tier_dedup_and_handoff_spill(tmp_path: Path) -> None:
    reg = ToolRegistry()
    for name in ("read_file", "edit_file", "bash"):
        if name == "read_file":
            reg.register(_DummyReadTool())
        elif name == "edit_file":
            reg.register(_DummyEditTool())
        else:
            reg.register(_DummyBashTool())

    huge_reply = "- Verified src/pkg/mod.py\n- 10 passed\n" + ("x" * 5000)
    provider = _ScriptedProvider(turns=[[TextBlock(text=huge_reply)]])
    pipeline = OrchestrationMiddlewarePipeline(
        OrchestrationConfig(enabled=True),
        workspace_root=tmp_path,
    )
    spawner = SubagentSpawner(
        provider=provider,
        parent_tool_registry=reg,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )

    # First spawn without WriteIntentContract -> downgraded to read_only_explore, output spilled <= 4000c.
    r1 = asyncio.run(
        spawner.spawn(
            task="Inspect src/pkg/mod.py for edge cases",
            agent_type="general-purpose",
            parent_session_id="parent-1",
        )
    )
    assert r1.success
    assert r1.metadata["tier"] == "read_only_explore"
    assert r1.metadata["handoff_spilled"] is True
    assert len(r1.text) <= 4000
    assert {t["name"] for t in provider.requests[0].tools} == {"read_file"}

    # Second identical spawn within TTL -> deduplicated without invoking provider again.
    r2 = asyncio.run(
        spawner.spawn(
            task="Inspect src/pkg/mod.py for edge cases",
            agent_type="general-purpose",
            parent_session_id="parent-1",
        )
    )
    assert r2.success
    assert r2.metadata.get("deduplicated") is True
    assert len(provider.requests) == 1


def test_config_loader_parses_toggles_and_custom_profiles() -> None:
    cfg = load_orchestration_config(
        {
            "orchestration_middleware": {
                "enabled": True,
                "circuit_breaker": {
                    "enabled": True,
                    "read_before_edit": False,
                    "max_consecutive_hard_errors": 3,
                    "max_structured_output_retries": 4,
                },
                "sampler_guard": {
                    "enabled": True,
                    "profiles": {
                        "custom-mini": {
                            "model_patterns": ["custom-mini"],
                            "call_start_token_id": 99999,
                            "none_threshold": 0.92,
                            "bias_value": -100,
                        }
                    },
                },
            }
        }
    )
    assert cfg.enabled is True
    assert cfg.circuit_breaker.read_before_edit is False
    assert cfg.circuit_breaker.max_consecutive_hard_errors == 3
    assert cfg.circuit_breaker.max_structured_output_retries == 4
    assert cfg.sampler_guard.profiles[0].call_start_token_id == 99999
    assert cfg.sampler_guard.profiles[0].none_threshold == 0.92
