"""Deterministic unit and integration tests for P1 orchestration middlewares.

Covers:
7. SharedReadCacheMiddleware (git_blob_sha keying & freshness check, slice hits,
   invalidation on disk change / edit, spawn context manifest, KV Cartridge
   manifest export, AgentLoop short-circuit integration).
8. FileMutationBudgetGuard (pause after 4 edits to same file without verify,
   require verification command + git diff --stat to reset) +
   ResourceLeaseRegistry (PROM_PORT_BASE ephemeral blocks, slot reuse, atomic
   branch/PR advisory locks, rollback on contention, session teardown).
9. ReactiveNotificationRouter (2s burst coalescing into single
   BatchCompletionEvent with summary table, coordinator exit gate blocking
   while owned non-daemon tasks run, daemon tasks allowed).
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from prometheus.coordinator.subagent import SubagentSpawner
from prometheus.engine.agent_loop import AgentLoop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.orchestration import (
    FileMutationBudgetConfig,
    FileMutationBudgetGuard,
    OrchestrationConfig,
    OrchestrationMiddlewarePipeline,
    ReactiveNotificationConfig,
    ReactiveNotificationRouter,
    ResourceLeaseConfig,
    ResourceLeaseRegistry,
    SharedReadCacheConfig,
    SharedReadCacheMiddleware,
    SpawnRequest,
    ToolCallEvent,
    ToolOutcomeEvent,
    WriteIntentContract,
    compute_git_blob_sha,
)
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ModelProvider,
)
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolRegistry, ToolResult


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ReadInput(BaseModel):
    path: str
    start_line: int | None = None
    end_line: int | None = None


class _CountingReadTool(BaseTool):
    name = "read_file"
    description = "Read a file and count disk invocations."
    input_model = _ReadInput

    def __init__(self) -> None:
        self.invocations = 0

    async def execute(self, arguments: _ReadInput, context: ToolExecutionContext) -> ToolResult:
        self.invocations += 1
        p = Path(arguments.path)
        if not p.is_absolute():
            p = context.cwd / p
        return ToolResult(output=p.read_text(encoding="utf-8"))


class _ScriptedProvider(ModelProvider):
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
# 7. SharedReadCacheMiddleware
# ---------------------------------------------------------------------------


def test_git_blob_sha_matches_git_hash_object(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    raw = b"def greet(name: str) -> str:\n    return f'hi {name}'\n"
    sample.write_bytes(raw)

    ours = compute_git_blob_sha(raw)
    git_out = subprocess.check_output(["git", "hash-object", str(sample)], text=True).strip()
    assert ours == git_out


def test_shared_read_cache_slices_freshness_spawn_manifest_and_cartridge_export(
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    mod = src_dir / "worker.py"
    mod.write_text(
        "class Worker:\n"
        "    def start(self):\n"
        "        return 1\n"
        "\n"
        "def helper(x):\n"
        "    return x + 1\n",
        encoding="utf-8",
    )

    cache = SharedReadCacheMiddleware(SharedReadCacheConfig(enabled=True), workspace_root=tmp_path)

    # Initial miss before read.
    assert cache.get_slice("sess-1", "src/worker.py") is None

    # Populate via post_tool_call on read_file.
    cache.post_tool_call(
        ToolOutcomeEvent(
            session_id="sess-1",
            tool_name="read_file",
            tool_input={"path": "src/worker.py"},
            output=mod.read_text(encoding="utf-8"),
            is_error=False,
            cwd=str(tmp_path),
        )
    )

    # Fresh sliced hit via pre_tool_call.
    hit = cache.pre_tool_call(
        ToolCallEvent(
            session_id="sess-1",
            tool_name="read_file",
            tool_input={"path": "src/worker.py", "start_line": 5, "end_line": 6},
            cwd=str(tmp_path),
        )
    )
    assert hit.allowed
    assert hit.code == "SHARED_READ_CACHE_HIT"
    assert hit.short_circuit_output is not None
    assert "def helper(x):" in hit.short_circuit_output
    assert "class Worker:" not in hit.short_circuit_output

    # Spawn manifest carries symbol outline and bounded excerpt for named file.
    manifest = cache.build_spawn_manifest("sess-1", named_files=("src/worker.py",))
    assert manifest is not None
    assert manifest["file_count"] == 1
    entry = manifest["files"][0]
    assert entry["path"] == "src/worker.py"
    assert "L1:Worker" in entry["symbols"]
    assert "L5:helper" in entry["symbols"]
    assert "excerpt" in entry

    # KV Cartridge export format is deterministic and includes blob SHA + byte length.
    cart = cache.export_cartridge_manifest("sess-1")
    assert cart["schema_version"] == 1
    assert len(cart["entries"]) == 1
    assert cart["entries"][0]["git_blob_sha"] == compute_git_blob_sha(mod.read_bytes())

    # On-disk mutation invalidates freshness check automatically (cache miss).
    mod.write_text("class Worker:\n    pass\n", encoding="utf-8")
    miss = cache.pre_tool_call(
        ToolCallEvent(
            session_id="sess-1",
            tool_name="read_file",
            tool_input={"path": "src/worker.py"},
            cwd=str(tmp_path),
        )
    )
    assert miss.allowed
    assert miss.short_circuit_output is None


def test_agent_loop_short_circuits_cached_read_via_pipeline(tmp_path: Path) -> None:
    target = tmp_path / "config.py"
    target.write_text("VALUE = 42\n", encoding="utf-8")

    read_tool = _CountingReadTool()
    reg = ToolRegistry()
    reg.register(read_tool)

    pipeline = OrchestrationMiddlewarePipeline(
        OrchestrationConfig(enabled=True),
        workspace_root=tmp_path,
    )
    provider = _ScriptedProvider(
        turns=[
            [ToolUseBlock(id="r1", name="read_file", input={"path": "config.py"})],
            [ToolUseBlock(id="r2", name="read_file", input={"path": "config.py"})],
            [TextBlock(text="done")],
        ]
    )
    loop = AgentLoop(
        provider=provider,
        tool_registry=reg,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    res = asyncio.run(loop.run_async(system_prompt="test", user_message="read twice", session_id="s-cache"))
    assert res.text == "done"
    # Second read was served from SharedReadCacheMiddleware without hitting disk tool again.
    assert read_tool.invocations == 1
    assert pipeline.shared_read_cache.stats("s-cache")["hits"] == 1


# ---------------------------------------------------------------------------
# 8. FileMutationBudgetGuard + ResourceLeaseRegistry
# ---------------------------------------------------------------------------


def test_file_mutation_budget_guard_pauses_at_four_and_resets_after_verify_and_diff_stat(
    tmp_path: Path,
) -> None:
    guard = FileMutationBudgetGuard(
        FileMutationBudgetConfig(
            enabled=True,
            max_same_file_edits_without_verify=4,
            require_git_diff_stat=True,
        )
    )
    guard.set_verification_cmd("s1", "pytest tests/test_mod.py")
    target = str(tmp_path / "mod.py")

    # First 3 edits: no pause.
    for i in range(3):
        assert guard.pre_tool_call(
            ToolCallEvent(session_id="s1", tool_name="edit_file", tool_input={"path": target})
        ).allowed
        act = guard.post_tool_call(
            ToolOutcomeEvent(
                session_id="s1",
                tool_name="edit_file",
                tool_input={"path": target},
                output=f"edit {i + 1}",
                is_error=False,
            )
        )
        assert act.status == "ok"

    # 4th edit triggers pause warning note.
    act4 = guard.post_tool_call(
        ToolOutcomeEvent(
            session_id="s1",
            tool_name="edit_file",
            tool_input={"path": target},
            output="edit 4",
            is_error=False,
        )
    )
    assert act4.status == "budget_paused"
    assert "MUTATION_BUDGET_PAUSE" in act4.injected_note

    # 5th edit is blocked before execution.
    blocked = guard.pre_tool_call(
        ToolCallEvent(session_id="s1", tool_name="edit_file", tool_input={"path": target})
    )
    assert not blocked.allowed
    assert blocked.code == "MUTATION_BUDGET_EXCEEDED"
    assert "git diff --stat" in blocked.hint

    # Running verification alone is not enough when require_git_diff_stat=True.
    guard.post_tool_call(
        ToolOutcomeEvent(
            session_id="s1",
            tool_name="bash",
            tool_input={"command": "pytest tests/test_mod.py"},
            output="3 passed",
            is_error=False,
        )
    )
    assert not guard.pre_tool_call(
        ToolCallEvent(session_id="s1", tool_name="edit_file", tool_input={"path": target})
    ).allowed

    # Running git diff --stat completes the gate and resets the counter.
    guard.post_tool_call(
        ToolOutcomeEvent(
            session_id="s1",
            tool_name="bash",
            tool_input={"command": "git diff --stat"},
            output=" mod.py | 4 ++--",
            is_error=False,
        )
    )
    assert guard.pre_tool_call(
        ToolCallEvent(session_id="s1", tool_name="edit_file", tool_input={"path": target})
    ).allowed
    assert guard.edit_count("s1", target) == 0


def test_resource_lease_registry_port_blocks_advisory_locks_and_rollback(tmp_path: Path) -> None:
    reg = ResourceLeaseRegistry(
        ResourceLeaseConfig(port_base_start=20000, port_stride=10, max_slots=8),
        workspace_root=tmp_path,
    )

    l1 = reg.acquire(
        worker_id="w1",
        parent_session_id="sess-A",
        locks=("branch:feat/cache", "pr:42"),
    )
    assert l1 is not None
    assert l1.port_base == 20000
    assert l1.port_end == 20009
    assert l1.env["PROM_PORT_BASE"] == "20000"
    assert reg.inspect_lock("branch:feat/cache")["worker_id"] == "w1"

    # Second worker requesting an overlapping lock is rejected AND rolls back its new lock.
    l_conflict = reg.acquire(
        worker_id="w2",
        parent_session_id="sess-A",
        locks=("branch:feat/new", "pr:42"),
    )
    assert l_conflict is None
    assert reg.inspect_lock("branch:feat/new") is None

    # Disjoint locks succeed and receive the next contiguous port block (20010..20019).
    l2 = reg.acquire(
        worker_id="w2",
        parent_session_id="sess-B",
        locks=("branch:feat/new",),
    )
    assert l2 is not None
    assert l2.port_base == 20010
    assert l2.port_end == 20019

    # Releasing w1 frees its lock files and returns slot 0 for reuse.
    assert reg.release("w1") is True
    assert reg.inspect_lock("branch:feat/cache") is None
    assert reg.inspect_lock("pr:42") is None

    l3 = reg.acquire(worker_id="w3", parent_session_id="sess-B", locks=("pr:42",))
    assert l3 is not None
    assert l3.worker_slot == 0
    assert l3.port_base == 20000

    # Session teardown releases all leases for sess-B.
    released = reg.release_session("sess-B")
    assert set(released) == {"w2", "w3"}
    assert reg.active_leases() == []


# ---------------------------------------------------------------------------
# 9. ReactiveNotificationRouter
# ---------------------------------------------------------------------------


def test_reactive_notification_router_coalesces_2s_bursts_and_blocks_exit() -> None:
    clock = _FakeClock(50.0)
    delivered = []
    router = ReactiveNotificationRouter(
        ReactiveNotificationConfig(coalesce_window_ms=2000, block_exit_while_tasks_running=True),
        clock=clock,
        on_batch=delivered.append,
    )

    router.register_task("t1", parent_session_id="coord-1", is_daemon=False)
    router.register_task("t2", parent_session_id="coord-1", is_daemon=False)
    router.register_task("t-bg", parent_session_id="coord-1", is_daemon=True)

    # Coordinator cannot cleanly exit while owned non-daemon tasks are running.
    gate = router.check_coordinator_exit("coord-1")
    assert not gate.allowed
    assert set(gate.running_task_ids) == {"t1", "t2"}
    assert "t-bg" not in gate.running_task_ids

    # Two completions arrive 500ms apart (inside 2000ms coalesce window).
    router.record_completion(
        task_id="t1",
        parent_session_id="coord-1",
        status="completed",
        summary="Built module A",
        artifact_path=".prometheus/handoffs/t1.md",
    )
    clock.advance(0.5)
    router.record_completion(
        task_id="t2",
        parent_session_id="coord-1",
        status="completed",
        summary="Built module B",
    )

    # Not flushed yet before 2.0s window elapses.
    assert router.flush_ready() == []
    assert delivered == []

    # After 2.0s window elapses, both coalesce into ONE BatchCompletionEvent.
    clock.advance(1.6)
    batches = router.flush_ready()
    assert len(batches) == 1
    batch = batches[0]
    assert batch.coalesced is True
    assert len(batch.events) == 2
    assert "| t1 | completed |" in batch.summary_table
    assert "| t2 | completed |" in batch.summary_table
    assert len(delivered) == 1

    # Now only the daemon task remains -> coordinator exit is allowed!
    gate_after = router.check_coordinator_exit("coord-1")
    assert gate_after.allowed is True


def test_subagent_spawner_p1_resource_lock_contention_and_shared_manifest(tmp_path: Path) -> None:
    src_file = tmp_path / "service.py"
    src_file.write_text("def run():\n    return True\n", encoding="utf-8")

    pipeline = OrchestrationMiddlewarePipeline(
        OrchestrationConfig(enabled=True),
        workspace_root=tmp_path,
    )
    # Seed coordinator read cache.
    pipeline.shared_read_cache.put_file("parent-p1", "service.py", cwd=str(tmp_path))

    # Hold lock externally to simulate contention.
    pipeline.resource_lease_registry.acquire(
        worker_id="external-worker",
        parent_session_id="other",
        locks=("branch:feat/shared",),
    )

    contract = WriteIntentContract(
        target_files=("service.py",),
        verification_cmd="pytest tests/test_service.py",
        done_criteria="All tests pass",
    )
    # Contended mutating spawn is rejected before running model.
    req_blocked = SpawnRequest(
        parent_session_id="parent-p1",
        task="Modify service.py",
        agent_type="worker",
        write_intent=contract,
        metadata={"resource_locks": ("branch:feat/shared",)},
    )
    dec_blocked = pipeline.pre_spawn(req_blocked, candidate_task_id="sub-blocked")
    assert not dec_blocked.allowed
    assert "lock contention" in dec_blocked.reason.lower()

    # Release external lock -> mutating spawn succeeds, receives manifest + port lease + binds verify cmd.
    pipeline.resource_lease_registry.release("external-worker")
    req_ok = SpawnRequest(
        parent_session_id="parent-p1",
        task="Modify service.py cleanly",
        agent_type="worker",
        write_intent=contract,
        target_files=("service.py",),
        metadata={"resource_locks": ("branch:feat/shared",)},
    )
    dec_ok = pipeline.pre_spawn(req_ok, candidate_task_id="sub-ok")
    assert dec_ok.allowed
    assert dec_ok.resource_lease is not None
    assert dec_ok.resource_lease.port_base == 20000
    assert dec_ok.shared_context_manifest is not None
    assert dec_ok.shared_context_manifest["files"][0]["path"] == "service.py"

    # End-to-end SubagentSpawner releases lease on completion and records notification.
    reg = ToolRegistry()
    reg.register(_CountingReadTool())
    provider = _ScriptedProvider(turns=[[TextBlock(text="finished")]])
    spawner = SubagentSpawner(
        provider=provider,
        parent_tool_registry=reg,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    res = asyncio.run(
        spawner.spawn(
            task="Explore service.py",
            agent_type="explorer",
            parent_session_id="parent-p1",
        )
    )
    assert res.success
    assert "shared_context_manifest" in res.metadata
    batch = pipeline.notification_router.flush_session("parent-p1")
    assert batch is not None
    assert len(batch.events) == 1
