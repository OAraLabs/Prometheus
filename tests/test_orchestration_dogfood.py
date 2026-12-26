"""End-to-end dogfood harness for Prometheus orchestration middleware (P0 + P1).

Exercises Prometheus's REAL ``build_tool_registry({})``, REAL builtin tools
(``read_file``, ``edit_file``, ``write_file``, ``bash``, ``agent``), REAL
``AgentLoop``, REAL ``SubagentSpawner``, REAL ``make_default_orchestration_pipeline``
(default-ON daemon configuration), and REAL files + git repo on disk — with zero
network or GPU dependency and zero side effects outside ``tmp_path``.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

from prometheus.coordinator.subagent import attach_subagent_spawner
from prometheus.daemon import build_tool_registry
from prometheus.engine.agent_loop import AgentLoop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.orchestration import (
    OrchestrationConfig,
    OrchestrationMiddlewarePipeline,
    make_default_orchestration_pipeline,
)
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ModelProvider,
)


class _ScriptedDogfoodProvider(ModelProvider):
    """Drives realistic multi-turn coordinator & subagent prompts deterministically."""

    def __init__(self, turns: list[list[Any]]) -> None:
        self._turns = list(turns)
        self.requests: list[ApiMessageRequest] = []
        self.tool_results_seen: list[tuple[str, bool]] = []

    async def stream_message(self, request: ApiMessageRequest):
        self.requests.append(request)
        # Capture tool results fed back to the model for assertion.
        if request.messages:
            last = request.messages[-1]
            for block in getattr(last, "content", ()):
                if getattr(block, "type", None) == "tool_result":
                    self.tool_results_seen.append(
                        (str(getattr(block, "content", "")), bool(getattr(block, "is_error", False)))
                    )
        blocks = self._turns.pop(0) if self._turns else [TextBlock(text="complete")]
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=blocks),
            usage=UsageSnapshot(input_tokens=32, output_tokens=16),
            stop_reason="stop",
        )


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "dev@example.test"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test Dev"], cwd=root, check=True)
    app = root / "app.py"
    app.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    test_file = root / "test_app.py"
    test_file.write_text("from app import add\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=root, check=True)


def test_dogfood_1_read_before_edit_mutation_budget_and_verify_reset(tmp_path: Path) -> None:
    """Real builtin read_file, edit_file, and bash tools inside a real git repo."""
    _init_git_repo(tmp_path)
    app = tmp_path / "app.py"

    # Opt-in via orchestration_middleware.enabled: true.
    pipeline = make_default_orchestration_pipeline(
        {"orchestration_middleware": {"enabled": True}}, workspace_root=tmp_path
    )
    assert pipeline is not None and pipeline.enabled

    registry = build_tool_registry({})
    provider = _ScriptedDogfoodProvider(
        turns=[
            # 1. Model attempts to edit existing app.py WITHOUT reading it -> BLOCKED.
            [
                ToolUseBlock(
                    id="c1",
                    name="edit_file",
                    input={"path": str(app), "old_str": "return a + b", "new_str": "return a + b + 0"},
                )
            ],
            # 2. Model follows hint and calls read_file -> SUCCEEDS & populates SharedReadCache.
            [ToolUseBlock(id="c2", name="read_file", input={"path": str(app)})],
            # 3-6. Model edits app.py 4 times without verifying -> 4th triggers MUTATION_BUDGET_PAUSE.
            [
                ToolUseBlock(
                    id="c3",
                    name="edit_file",
                    input={"path": str(app), "old_str": "return a + b", "new_str": "return a + b + 1"},
                )
            ],
            [
                ToolUseBlock(
                    id="c4",
                    name="edit_file",
                    input={"path": str(app), "old_str": "return a + b + 1", "new_str": "return a + b + 2"},
                )
            ],
            [
                ToolUseBlock(
                    id="c5",
                    name="edit_file",
                    input={"path": str(app), "old_str": "return a + b + 2", "new_str": "return a + b + 3"},
                )
            ],
            [
                ToolUseBlock(
                    id="c6",
                    name="edit_file",
                    input={"path": str(app), "old_str": "return a + b + 3", "new_str": "return a + b"},
                )
            ],
            # 7. 5th edit before running verification -> BLOCKED by FileMutationBudgetGuard.
            [
                ToolUseBlock(
                    id="c7",
                    name="edit_file",
                    input={"path": str(app), "old_str": "return a + b", "new_str": "return int(a + b)"},
                )
            ],
            # 8. Model runs real unittest + real git diff --stat via bash -> budget resets.
            [
                ToolUseBlock(
                    id="c8",
                    name="bash",
                    input={
                        "command": (
                            f"cd {tmp_path} && python3 -m unittest discover -s . -p 'test_*.py' "
                            f"&& git diff --no-index --stat {app} {app}"
                        )
                    },
                )
            ],
            # 9. Edit now succeeds cleanly!
            [
                ToolUseBlock(
                    id="c9",
                    name="edit_file",
                    input={"path": str(app), "old_str": "return a + b", "new_str": "return int(a + b)"},
                )
            ],
            [TextBlock(text="Edited and verified app.py")],
        ]
    )

    loop = AgentLoop(
        provider=provider,
        tool_registry=registry,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    result = asyncio.run(
        loop.run_async(
            system_prompt="You are a careful coding assistant.",
            user_message="Update app.py to return int(a + b).",
            session_id="dogfood-s1",
        )
    )

    assert result.text == "Edited and verified app.py"
    assert "return int(a + b)" in app.read_text(encoding="utf-8")
    # Verify ReadBeforeEdit blocked call 1, pause fired on call 6, budget blocked call 7.
    contents = [c for c, _ in provider.tool_results_seen]
    assert any("before reading it" in c for c in contents)
    assert any("MUTATION_BUDGET_PAUSE" in c for c in contents)
    assert any("without verification" in c for c in contents)


def test_dogfood_2_sleep_poll_blocked_and_circuit_breaker_halts_spiral(tmp_path: Path) -> None:
    """Real bash tool rejects sleep polling and circuit breaker halts after 2 hard errors."""
    pipeline = make_default_orchestration_pipeline(
        {"orchestration_middleware": {"enabled": True}}, workspace_root=tmp_path
    )
    assert pipeline is not None
    registry = build_tool_registry({})

    provider = _ScriptedDogfoodProvider(
        turns=[
            # 1. Busy-wait sleep poll in bash -> blocked by ZeroSleepPollingGuard.
            [ToolUseBlock(id="b1", name="bash", input={"command": "sleep 5 && echo ready"})],
            # 2. First hard error (nonexistent file read).
            [ToolUseBlock(id="b2", name="read_file", input={"path": str(tmp_path / "missing_1.py")})],
            # 3. Second consecutive hard error -> trips LoopCircuitBreakerMiddleware.
            [ToolUseBlock(id="b3", name="read_file", input={"path": str(tmp_path / "missing_2.py")})],
            # 4. Attempted 3rd retry -> blocked immediately by open circuit breaker.
            [ToolUseBlock(id="b4", name="read_file", input={"path": str(tmp_path / "missing_3.py")})],
            [TextBlock(text="Escalated error to coordinator")],
        ]
    )

    loop = AgentLoop(
        provider=provider,
        tool_registry=registry,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    res = asyncio.run(
        loop.run_async(
            system_prompt="Test assistant",
            user_message="Poll for job completion and read missing files",
            session_id="dogfood-s2",
        )
    )

    assert res.text == "Escalated error to coordinator"
    assert pipeline.circuit_breaker.is_tripped("dogfood-s2")
    contents = [c for c, _ in provider.tool_results_seen]
    assert any("sleep-polling" in c and "await_tasks" in c for c in contents)
    assert any("ORCHESTRATION_HALT" in c for c in contents)
    assert any("Circuit breaker tripped" in c for c in contents)


def test_dogfood_3_coordinator_spawns_subagent_tier_gate_dedup_handoff_and_cache(
    tmp_path: Path,
) -> None:
    """Coordinator uses real `agent` tool + SubagentSpawner: read-only downgrade, spill <= 4k, dedup, manifest, and WriteIntent unlock."""
    _init_git_repo(tmp_path)
    app = tmp_path / "app.py"
    pipeline = make_default_orchestration_pipeline(
        {"orchestration_middleware": {"enabled": True}}, workspace_root=tmp_path
    )
    assert pipeline is not None
    registry = build_tool_registry({})

    oversized_worker_report = (
        "- Audited app.py\n"
        "- 1 passed\n"
        + ("detailed audit trace line\n" * 300)
    )
    assert len(oversized_worker_report) > 7000

    # Scripted sequence across coordinator and subagent calls on shared provider:
    # Turn 1 (coord): read_file app.py -> populates SharedReadCache
    # Turn 2 (coord): agent(general-purpose) -> downgraded to explorer, spawns subagent 1
    # Turn 3 (subagent 1): returns oversized 7k report -> spilled to .prometheus/handoffs/<id>.md
    # Turn 4 (coord): duplicate agent(...) -> deduplicated immediately (no subagent turn!)
    # Turn 5 (coord): final summary
    # Followed by direct SubagentSpawner.spawn(write_intent=..., force_respawn=True) -> unlocks mutating_worker!
    provider = _ScriptedDogfoodProvider(
        turns=[
            [ToolUseBlock(id="a1", name="read_file", input={"path": str(app)})],
            [
                ToolUseBlock(
                    id="a2",
                    name="agent",
                    input={
                        "description": "Audit app",
                        "prompt": "Inspect app.py and report findings",
                        "subagent_type": "general-purpose",
                    },
                )
            ],
            [TextBlock(text=oversized_worker_report)],
            [
                ToolUseBlock(
                    id="a3",
                    name="agent",
                    input={
                        "description": "Audit app again",
                        "prompt": "Inspect app.py and report findings",
                        "subagent_type": "general-purpose",
                    },
                )
            ],
            [TextBlock(text="Coordinator finished read-only phase cleanly.")],
            [TextBlock(text="- Patched app.py\n- 1 passed")],
        ]
    )

    loop = AgentLoop(
        provider=provider,
        tool_registry=registry,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
    )
    spawner = attach_subagent_spawner(loop)

    res = asyncio.run(
        loop.run_async(
            system_prompt="You are a coordinator.",
            user_message="Audit app.py using subagents.",
            session_id="dogfood-coord",
        )
    )
    assert res.text == "Coordinator finished read-only phase cleanly."

    # Request index 2 was subagent 1 (downgraded to read_only_explore: only read_file/grep/glob).
    sub1_tools = {t["name"] for t in provider.requests[2].tools}
    assert sub1_tools == {"read_file", "grep", "glob"}

    # Mutating spawn with explicit WriteIntentContract + force_respawn unlocks mutating_worker.
    mut_res = asyncio.run(
        spawner.spawn(
            task="Update app.py safely",
            agent_type="worker",
            parent_session_id="dogfood-coord",
            force_respawn=True,
            write_intent={
                "target_files": ["app.py"],
                "verification_cmd": "pytest test_app.py",
                "done_criteria": "test_add passes",
            },
        )
    )
    assert mut_res.success
    sub2_tools = {t["name"] for t in provider.requests[-1].tools}
    assert {"read_file", "edit_file", "write_file", "bash"}.issubset(sub2_tools)

    # Check spilled handoff artifact exists on disk and inline envelope stayed <= 4,000 chars.
    handoff_dir = tmp_path / ".prometheus" / "handoffs"
    spilled_files = list(handoff_dir.glob("*.md"))
    assert len(spilled_files) == 1
    assert spilled_files[0].read_text(encoding="utf-8") == oversized_worker_report

    # First agent tool result returned to coordinator was valid JSON envelope <= 4000 chars.
    agent_result_1 = provider.tool_results_seen[1][0]
    assert len(agent_result_1) <= 4000
    parsed = json.loads(agent_result_1)
    assert parsed["status"] == "completed"
    assert parsed["artifact_path"].startswith(".prometheus/handoffs/")

    # ReactiveNotificationRouter received both subagent completions and coalesces them cleanly.
    batch = pipeline.notification_router.flush_session("dogfood-coord")
    assert batch is not None
    assert batch.coalesced is True
    assert len(batch.events) == 2

    # SharedReadCache captured app.py and can export a KV-Cartridge-ready manifest.
    cart = pipeline.shared_read_cache.export_cartridge_manifest("dogfood-coord")
    assert len(cart["entries"]) == 1
    assert cart["entries"][0]["repo_rel_path"] == "app.py"


def test_dogfood_4_sampler_guard_blocks_phantom_tools_on_inkling_2_mini(tmp_path: Path) -> None:
    """With opt-in pipeline, Inkling-2-Mini + P(__none__)>=0.90 strips tools and adds logit_bias."""
    pipeline = make_default_orchestration_pipeline(
        {"orchestration_middleware": {"enabled": True}}, workspace_root=tmp_path
    )
    assert pipeline is not None
    registry = build_tool_registry({})

    provider = _ScriptedDogfoodProvider(turns=[[TextBlock(text="Just a direct answer.")]])
    loop = AgentLoop(
        provider=provider,
        model="Inkling-2-Mini",
        tool_registry=registry,
        cwd=tmp_path,
        orchestration_pipeline=pipeline,
        tool_metadata={"instinct_p_none": 0.94},
    )
    res = asyncio.run(
        loop.run_async(
            system_prompt="Helpful assistant",
            user_message="What is the capital of France?",
            session_id="dogfood-sampler",
        )
    )
    assert res.text == "Just a direct answer."
    req = provider.requests[0]
    assert req.tools == []
    assert req.explicit_empty_tools is True
    assert req.logit_bias == {"151657": -100.0}


def test_dogfood_5_config_opt_in_default_off_in_daemon() -> None:
    """Confirm daemon defaults to OFF (zero drift) and opts in via orchestration_middleware.enabled: true."""
    assert make_default_orchestration_pipeline({}) is None
    assert make_default_orchestration_pipeline({"orchestration_middleware": {"enabled": False}}) is None
    active = make_default_orchestration_pipeline({"orchestration_middleware": {"enabled": True}})
    assert active is not None and active.enabled
    disabled = OrchestrationMiddlewarePipeline(OrchestrationConfig(enabled=False))
    assert not disabled.enabled
