"""Regression tests for unattended bot run reliability and web_fetch hardening.

Covers:
1. Request-only wrap-up notice on all unattended bot runs (routines, triggers,
   handoffs, unattended manual runs) on every remaining round once remaining
   turns/tool calls reach the threshold, with updated counts each round and no
   saved-history pollution (attended chat unchanged).
2. Distinct ``max_turns`` status & ``stop_reason`` in BotRunner run history,
   BotRoutineScheduler history, webhook/channel trigger dispatches,
   ``delegate_to_bot`` handoffs, and ``GET /api/bots`` / ``GET /api/bots/{id}``
   when hitting either ``MaxTurnsExhausted`` or ``max_tool_iterations``.
3. Explicit, unmistakable truncation footer on oversized ``web_fetch`` responses
   (leaving non-truncated responses byte-for-byte unchanged).
4. Offloading synchronous DNS resolution (``check_url`` / ``guard_request_hop``) and
   multi-pass HTML extraction (``_html_to_text``) off the main asyncio event loop.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from prometheus.bots.manifest import parse_bot_manifest
from prometheus.bots.runner import (
    BotRoutineScheduler,
    BotRunner,
    BotTurnExecution,
    _compute_wrap_up_threshold,
    build_bot_loop_context,
)
from prometheus.bots.runtime import BotRegistry, BotSpendLedger
from prometheus.bots.triggers import BotTriggerDispatcher
from prometheus.engine.agent_loop import LoopContext, MaxTurnsExhausted, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.tool_context import BotDelegationScope, bot_run_context
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
    ModelProvider,
)
from prometheus.security import url_guard
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolRegistry, ToolResult
from prometheus.tools.builtin import web_fetch as web_fetch_mod
from prometheus.tools.builtin.delegate_to_bot import DelegateToBotInput, DelegateToBotTool
from prometheus.tools.builtin.web_fetch import WebFetchInput, WebFetchTool, fetch_url_text


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _DummyToolInput(BaseModel):
    query: str = "ping"


class _DummyReadTool(BaseTool):
    name = "dummy_fetch"
    description = "Dummy read-only tool for loop tests."
    input_model = _DummyToolInput

    def is_read_only(self, arguments: _DummyToolInput) -> bool:
        return True

    async def execute(self, arguments: _DummyToolInput, context: ToolExecutionContext) -> ToolResult:
        return ToolResult(output=f"fetched:{arguments.query}")


class _ScriptedToolProvider(ModelProvider):
    """Provider that emits scripted tool-call rounds before optionally finishing."""

    provider_name = "ollama"
    model = "local-9b"
    base_url = "http://127.0.0.1:11434"

    def __init__(
        self,
        *,
        tool_rounds: int,
        calls_per_round: int = 1,
        final_text: str = "All done.",
        round_text: str = "",
    ) -> None:
        self._tool_rounds = tool_rounds
        self._calls_per_round = calls_per_round
        self._final_text = final_text
        self._round_text = round_text
        self.seen_system_prompts: list[str] = []
        self._round = 0

    async def stream_message(self, request: ApiMessageRequest) -> AsyncIterator[Any]:
        self.seen_system_prompts.append(request.system_prompt or "")
        idx = self._round
        self._round += 1
        if idx < self._tool_rounds:
            blocks: list[Any] = []
            if self._round_text:
                delta_text = f"{self._round_text} (round {idx})\n"
                yield ApiTextDeltaEvent(text=delta_text)
                blocks.append(TextBlock(text=delta_text))
            blocks.extend(
                ToolUseBlock(
                    id=f"tc-{idx}-{j}",
                    name="dummy_fetch",
                    input={"query": f"item-{idx}-{j}"},
                )
                for j in range(self._calls_per_round)
            )
            msg = ConversationMessage(role="assistant", content=blocks)
        else:
            msg = ConversationMessage(role="assistant", content=[TextBlock(text=self._final_text)])
        yield ApiMessageCompleteEvent(
            message=msg,
            usage=UsageSnapshot(input_tokens=50, output_tokens=20),
            stop_reason="tool_use" if idx < self._tool_rounds else "end_turn",
        )


def _write_local_bot_yaml(
    bots_dir: Path,
    bot_id: str,
    *,
    max_turns_per_run: int = 4,
    schedule: str = "0 9 * * *",
) -> Path:
    bot_dir = bots_dir / bot_id
    bot_dir.mkdir(parents=True, exist_ok=True)
    ws = bot_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    yaml_text = (
        f"id: {bot_id}\n"
        f"name: {bot_id.title()}\n"
        f"soul: You are a test bot.\n"
        f"deployment: light\n"
        f"exposure: internal\n"
        f"memory: isolated\n"
        f"profile: full\n"
        f"workspace: {ws}\n"
        f"model:\n"
        f"  backend: ollama\n"
        f"  model: local-9b\n"
        f"limits:\n"
        f"  spend_daily_usd: 5.0\n"
        f"  max_turns_per_run: {max_turns_per_run}\n"
        f"routines:\n"
        f"  - id: morning-digest\n"
        f'    schedule: "{schedule}"\n'
        f"    prompt: Collect updates and write digest.md.\n"
        f"    enabled: true\n"
    )
    path = bot_dir / "bot.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return path


async def _run_while_ticking(coro: Any, *, tick_s: float = 0.01) -> tuple[Any, int]:
    ticks = 0
    stop = False

    async def ticker() -> None:
        nonlocal ticks
        while not stop:
            ticks += 1
            await asyncio.sleep(tick_s)

    task = asyncio.create_task(ticker())
    await asyncio.sleep(0)
    try:
        result = await coro
    finally:
        stop = True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return result, ticks


# ---------------------------------------------------------------------------
# 1a. Wrap-up nudge tests
# ---------------------------------------------------------------------------


def test_wrap_up_threshold_scaling() -> None:
    assert _compute_wrap_up_threshold(0) is None
    assert _compute_wrap_up_threshold(1) is None
    assert _compute_wrap_up_threshold(2) == 1
    assert _compute_wrap_up_threshold(3) == 1
    assert _compute_wrap_up_threshold(4) == 1
    assert _compute_wrap_up_threshold(5) == 2
    assert _compute_wrap_up_threshold(6) == 2
    assert _compute_wrap_up_threshold(7) == 3
    assert _compute_wrap_up_threshold(30) == 3


@pytest.mark.asyncio
async def test_wrap_up_nudge_injects_on_every_remaining_round_with_updated_counts(tmp_path: Path) -> None:
    reg = ToolRegistry()
    reg.register(_DummyReadTool())
    provider = _ScriptedToolProvider(tool_rounds=7, final_text="Saved final deliverable.")
    ctx = LoopContext(
        provider=provider,
        model="local-9b",
        system_prompt="Base prompt.",
        max_tokens=512,
        tool_registry=reg,
        cwd=tmp_path,
        max_turns=8,
        max_tool_iterations=8,
        wrap_up_nudge_remaining=3,
    )
    messages = [ConversationMessage(role="user", content=[TextBlock(text="Run the morning routine.")])]
    async for _ev, _usage in run_loop(ctx, messages, mode="agent", surface="bot"):
        pass

    assert len(provider.seen_system_prompts) == 8  # turns 0..7
    nudge_rounds = [i for i, sp in enumerate(provider.seen_system_prompts) if "[WRAP-UP NOTICE:" in sp]
    # max_turns=8, threshold=3 -> fires on every remaining round: turns 5 (3 left), 6 (2 left), 7 (1 left).
    assert nudge_rounds == [5, 6, 7]
    assert "3 turn(s) remaining" in provider.seen_system_prompts[5]
    assert "unattended run" in provider.seen_system_prompts[5]
    assert "Stop gathering new data" in provider.seen_system_prompts[5]
    assert "2 turn(s) remaining" in provider.seen_system_prompts[6]
    assert "rounds left: 2, tool calls left: 2" in provider.seen_system_prompts[6]
    assert "1 turn(s) remaining" in provider.seen_system_prompts[7]
    assert "rounds left: 1, tool calls left: 1" in provider.seen_system_prompts[7]
    # Request-only channel: never written into conversation messages history.
    assert all("[WRAP-UP NOTICE:" not in m.text for m in messages)


@pytest.mark.asyncio
async def test_wrap_up_nudge_does_not_fire_when_completing_early(tmp_path: Path) -> None:
    reg = ToolRegistry()
    reg.register(_DummyReadTool())
    provider = _ScriptedToolProvider(tool_rounds=2, final_text="Done early.")
    ctx = LoopContext(
        provider=provider,
        model="local-9b",
        system_prompt="Base prompt.",
        max_tokens=512,
        tool_registry=reg,
        cwd=tmp_path,
        max_turns=10,
        max_tool_iterations=10,
        wrap_up_nudge_remaining=3,
    )
    messages = [ConversationMessage(role="user", content=[TextBlock(text="Quick task.")])]
    async for _ev, _usage in run_loop(ctx, messages, mode="agent", surface="bot"):
        pass

    assert len(provider.seen_system_prompts) == 3  # turns 0..2 (remaining: 10, 9, 8)
    assert not any("[WRAP-UP NOTICE:" in sp for sp in provider.seen_system_prompts)


@pytest.mark.asyncio
async def test_wrap_up_nudge_triggers_on_parallel_tool_iteration_budget(tmp_path: Path) -> None:
    reg = ToolRegistry()
    reg.register(_DummyReadTool())
    # Round 0 issues 4 parallel tool calls -> on round 1, iters_remaining = 6 - 4 = 2 <= threshold(2).
    provider = _ScriptedToolProvider(tool_rounds=1, calls_per_round=4, final_text="Wrapped up.")
    ctx = LoopContext(
        provider=provider,
        model="local-9b",
        system_prompt="Base prompt.",
        max_tokens=512,
        tool_registry=reg,
        cwd=tmp_path,
        max_turns=10,
        max_tool_iterations=6,
        wrap_up_nudge_remaining=2,
    )
    messages = [ConversationMessage(role="user", content=[TextBlock(text="Batch fetch.")])]
    async for _ev, _usage in run_loop(ctx, messages, mode="agent", surface="bot"):
        pass

    assert len(provider.seen_system_prompts) == 2
    assert "[WRAP-UP NOTICE:" not in provider.seen_system_prompts[0]
    assert "[WRAP-UP NOTICE:" in provider.seen_system_prompts[1]
    assert "tool calls left: 2" in provider.seen_system_prompts[1]


def test_build_bot_loop_context_enables_wrap_up_for_all_unattended_runs(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    manifest = parse_bot_manifest(
        {
            "id": "editor",
            "name": "Editor",
            "soul": "Write posts.",
            "deployment": "light",
            "exposure": "internal",
            "memory": "isolated",
            "profile": "full",
            "workspace": str(ws),
            "model": {"backend": "ollama", "model": "local-9b"},
            "limits": {"spend_daily_usd": 5.0, "max_turns_per_run": 30},
        }
    )
    provider = _ScriptedToolProvider(tool_rounds=0)
    base_ctx = LoopContext(
        provider=provider,
        model="local-9b",
        system_prompt="Base",
        max_tokens=512,
        cwd=tmp_path,
    )

    routine_ctx = build_bot_loop_context(
        base_ctx,
        manifest,
        session_id="bot:editor:routine-morning",
        effective_max_turns=30,
        soul_text="Write posts.",
        unattended=True,
        routine_id="morning",
    )
    assert routine_ctx.wrap_up_nudge_remaining == 3

    # Triggers, handoffs, and unattended manual runs (unattended=True, routine_id=None) also get it.
    manual_unattended_ctx = build_bot_loop_context(
        base_ctx,
        manifest,
        session_id="bot:editor:trigger-gh",
        effective_max_turns=30,
        soul_text="Write posts.",
        unattended=True,
        routine_id=None,
    )
    assert manual_unattended_ctx.wrap_up_nudge_remaining == 3

    # Attended owner chat stays unchanged (disabled).
    chat_ctx = build_bot_loop_context(
        base_ctx,
        manifest,
        session_id="bot:editor:main",
        effective_max_turns=30,
        soul_text="Write posts.",
        unattended=False,
        routine_id=None,
    )
    assert chat_ctx.wrap_up_nudge_remaining is None


# ---------------------------------------------------------------------------
# 1b. Distinct max_turns status in run history, scheduler & GET /api/bots
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bot_routine_max_turns_surfaces_distinct_status_in_history_and_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from prometheus.web.server import create_app

    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "config"))

    bots_dir = tmp_path / "bots"
    _write_local_bot_yaml(bots_dir, "editor", max_turns_per_run=4)

    api_token = "test-max-turns-status-token-123456"
    cfg: dict[str, Any] = {
        "web": {"api_token": api_token},
        "gateway": {"cron_timezone": "America/New_York"},
    }
    app = create_app(cfg)

    tool_reg = ToolRegistry()
    tool_reg.register(_DummyReadTool())
    # Always emits a tool call so the 4-turn routine hits MaxTurnsExhausted.
    provider = _ScriptedToolProvider(tool_rounds=10, calls_per_round=1)
    app.state.loop_context = LoopContext(
        provider=provider,
        model="local-9b",
        system_prompt="Daemon base.",
        max_tokens=512,
        tool_registry=tool_reg,
        cwd=tmp_path,
    )

    reg = BotRegistry(bots_dir=bots_dir, config=cfg, env={})
    ledger = BotSpendLedger(tmp_path / "data" / "spend.db")
    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        config_provider=lambda: cfg,
        env_provider=lambda: {},
        app=app,
    )
    sched = BotRoutineScheduler(runner)
    app.state.bot_registry = reg
    app.state.bot_spend_ledger = ledger
    app.state.bot_runner = runner
    app.state.bot_routine_scheduler = sched

    client = TestClient(app)
    hdr = {"Authorization": f"Bearer {api_token}"}

    try:
        t_seed = datetime(2026, 12, 16, 13, 50, 0, tzinfo=timezone.utc)
        t_fire = datetime(2026, 12, 16, 14, 0, 10, tzinfo=timezone.utc)
        await sched.tick(now=t_seed, seed_only=True)
        dispatched = await sched.tick(now=t_fire, wait=True)

        assert len(dispatched) == 1
        assert dispatched[0]["status"] == "max_turns"
        assert dispatched[0]["stop_reason"] == "max_turns"

        # Wrap-up nudge fired once on the final round (max_turns=4 -> threshold=1 -> turn index 3).
        nudge_rounds = [i for i, sp in enumerate(provider.seen_system_prompts) if "[WRAP-UP NOTICE:" in sp]
        assert nudge_rounds == [3]

        # BotRunner history and last_run reflect the distinct max_turns status.
        assert runner.run_history[-1]["status"] == "max_turns"
        assert runner.run_history[-1]["stop_reason"] == "max_turns"
        last = runner.last_run("editor")
        assert last is not None
        assert last["status"] == "max_turns"
        assert last["stop_reason"] == "max_turns"

        # GET /api/bots and GET /api/bots/{id} surface the distinct cutoff.
        r_list = client.get("/api/bots", headers=hdr)
        assert r_list.status_code == 200
        bot_row = next(b for b in r_list.json()["bots"] if b["id"] == "editor")
        assert bot_row["last_status"] == "max_turns"
        assert bot_row["last_stop_reason"] == "max_turns"
        assert bot_row["last_routine"] == "morning-digest"

        r_one = client.get("/api/bots/editor", headers=hdr)
        assert r_one.status_code == 200
        detail = r_one.json()["bot"]
        assert detail["last_status"] == "max_turns"
        assert detail["last_stop_reason"] == "max_turns"
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_bot_routine_hitting_tool_iteration_limit_records_max_turns(tmp_path: Path) -> None:
    bots_dir = tmp_path / "bots"
    _write_local_bot_yaml(bots_dir, "burst-bot", max_turns_per_run=4)

    tool_reg = ToolRegistry()
    tool_reg.register(_DummyReadTool())
    # Round 0 issues 5 parallel calls against max_tool_iterations=4 -> hits _StopReason.ITERATION_LIMIT.
    provider = _ScriptedToolProvider(tool_rounds=2, calls_per_round=5)
    fake_app = SimpleNamespace(
        state=SimpleNamespace(
            loop_context=LoopContext(
                provider=provider,
                model="local-9b",
                system_prompt="Daemon base.",
                max_tokens=512,
                tool_registry=tool_reg,
                cwd=tmp_path,
            )
        )
    )

    reg = BotRegistry(bots_dir=bots_dir, config={}, env={})
    ledger = BotSpendLedger(tmp_path / "spend.db")
    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        config_provider=lambda: {},
        env_provider=lambda: {},
        app=fake_app,
    )
    try:
        result = await runner.run_routine("burst-bot", "morning-digest")
        assert result.status == "max_turns"
        assert result.stop_reason == "max_turns"
        assert result.to_dict()["status"] == "max_turns"
        assert result.to_dict()["stop_reason"] == "max_turns"
        assert runner.run_history[-1]["status"] == "max_turns"
        assert runner.run_history[-1]["stop_reason"] == "max_turns"
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_custom_executor_raising_max_turns_exhausted_records_max_turns(tmp_path: Path) -> None:
    bots_dir = tmp_path / "bots"
    _write_local_bot_yaml(bots_dir, "custom-bot", max_turns_per_run=3)
    reg = BotRegistry(bots_dir=bots_dir, config={}, env={})
    ledger = BotSpendLedger(tmp_path / "spend.db")

    async def _raise_cap(_m: Any, _sid: str, _prompt: str, max_turns: int, _soul: str) -> BotTurnExecution:
        raise MaxTurnsExhausted(max_turns, [], "hit round cap")

    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        config_provider=lambda: {},
        env_provider=lambda: {},
        turn_executor=_raise_cap,
    )
    try:
        with pytest.raises(MaxTurnsExhausted):
            await runner.run_routine("custom-bot", "morning-digest")
        last = runner.last_run("custom-bot")
        assert last is not None
        assert last["status"] == "max_turns"
        assert last["stop_reason"] == "max_turns"
    finally:
        ledger.close()


# ---------------------------------------------------------------------------
# 1c. Triggers & delegate_to_bot handoffs preserve max_turns (both paths)
# ---------------------------------------------------------------------------


def _sign_webhook(secret: str, body: bytes, ts: str) -> str:
    payload = f"{ts}.".encode("utf-8") + body
    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _write_trigger_and_handoff_bots(bots_dir: Path, *, max_turns_per_run: int = 4) -> None:
    target_ws = bots_dir / "worker" / "workspace"
    target_ws.mkdir(parents=True, exist_ok=True)
    (bots_dir / "worker" / "bot.yaml").write_text(
        (
            "id: worker\n"
            "name: Worker\n"
            "soul: Process triggered work.\n"
            "deployment: light\n"
            "exposure: internal\n"
            "memory: isolated\n"
            "profile: full\n"
            f"workspace: {target_ws}\n"
            "model:\n"
            "  backend: ollama\n"
            "  model: local-9b\n"
            "limits:\n"
            "  spend_daily_usd: 5.0\n"
            f"  max_turns_per_run: {max_turns_per_run}\n"
            "triggers:\n"
            "  - id: gh-hook\n"
            "    kind: webhook\n"
            "    secret_env: TEST_HOOK_SECRET\n"
            "    signature_header: X-Hub-Signature-256\n"
            "    require_timestamp: true\n"
            "    rate_limit_per_minute: 30\n"
            "    prompt_template: Handle webhook event.\n"
            "  - id: ops-chan\n"
            "    kind: channel\n"
            "    platform: slack\n"
            "    channel_id: C123\n"
            "    rate_limit_per_minute: 30\n"
            "    prompt_template: Handle channel event.\n"
        ),
        encoding="utf-8",
    )

    caller_ws = bots_dir / "lead" / "workspace"
    caller_ws.mkdir(parents=True, exist_ok=True)
    (bots_dir / "lead" / "bot.yaml").write_text(
        (
            "id: lead\n"
            "name: Lead\n"
            "soul: Delegate subtasks.\n"
            "deployment: light\n"
            "exposure: internal\n"
            "memory: isolated\n"
            "profile: full\n"
            f"workspace: {caller_ws}\n"
            "delegates_to:\n"
            "  - worker\n"
            "model:\n"
            "  backend: ollama\n"
            "  model: local-9b\n"
            "limits:\n"
            "  spend_daily_usd: 5.0\n"
            "  max_turns_per_run: 6\n"
        ),
        encoding="utf-8",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario,tool_rounds,calls_per_round",
    [
        ("max_turns_exhausted", 10, 1),
        ("iteration_limit", 2, 5),
    ],
)
async def test_webhook_and_channel_triggers_record_max_turns_outcome(
    tmp_path: Path,
    scenario: str,
    tool_rounds: int,
    calls_per_round: int,
) -> None:
    bots_dir = tmp_path / "bots"
    _write_trigger_and_handoff_bots(bots_dir, max_turns_per_run=4)
    env = {"TEST_HOOK_SECRET": "super-secret-webhook-key-12345"}

    def _make_runner() -> tuple[BotRunner, BotRegistry, BotSpendLedger, _ScriptedToolProvider]:
        tool_reg = ToolRegistry()
        tool_reg.register(_DummyReadTool())
        provider = _ScriptedToolProvider(
            tool_rounds=tool_rounds,
            calls_per_round=calls_per_round,
            round_text="Partial trigger progress",
        )
        fake_app = SimpleNamespace(
            state=SimpleNamespace(
                loop_context=LoopContext(
                    provider=provider,
                    model="local-9b",
                    system_prompt="Base",
                    max_tokens=512,
                    tool_registry=tool_reg,
                    cwd=tmp_path,
                )
            )
        )
        reg = BotRegistry(bots_dir=bots_dir, config={}, env=env)
        reg.reload(config={}, env=env)
        ledger = BotSpendLedger(tmp_path / f"spend-{scenario}.db")
        runner = BotRunner(
            registry=reg,
            spend_ledger=ledger,
            config_provider=lambda: {},
            env_provider=lambda: env,
            app=fake_app,
        )
        return runner, reg, ledger, provider

    # 1) Webhook trigger
    runner, reg, ledger, wh_provider = _make_runner()
    dispatcher = BotTriggerDispatcher(env_provider=lambda: env)
    try:
        manifest = reg.get("worker")
        assert manifest is not None
        body = b'{"event":"issues.opened"}'
        ts = str(int(time.time()))
        headers = {
            "X-Hub-Signature-256": _sign_webhook(env["TEST_HOOK_SECRET"], body, ts),
            "X-Prometheus-Timestamp": ts,
            "X-GitHub-Delivery": f"deliv-{scenario}",
        }
        code, payload = await dispatcher.dispatch_webhook(
            manifest=manifest,
            trigger_id="gh-hook",
            raw_body=body,
            headers=headers,
            client_ip="127.0.0.1",
            runner=runner,
            wait_for_completion=True,
        )
        assert code == 202
        assert payload["status"] == "max_turns"
        assert payload["stop_reason"] == "max_turns"
        rec = dispatcher.recent_for_bot("worker")[0]
        assert rec["status"] == "max_turns"
        assert rec["stop_reason"] == "max_turns"
        if scenario == "max_turns_exhausted":
            assert any("[WRAP-UP NOTICE:" in sp for sp in wh_provider.seen_system_prompts)
    finally:
        ledger.close()

    # 2) Channel trigger
    runner2, reg2, ledger2, _ch_provider = _make_runner()
    dispatcher2 = BotTriggerDispatcher()
    try:
        dispatched = await dispatcher2.dispatch_channel_event(
            manifests=reg2.list_manifests(),
            platform="slack",
            channel_id="C123",
            sender_id="U1",
            text="Please triage this alert",
            runner=runner2,
            mentioned=True,
            wait_for_completion=True,
        )
        assert len(dispatched) == 1
        assert dispatched[0]["status"] == "max_turns"
        assert dispatched[0]["stop_reason"] == "max_turns"
        rec2 = dispatcher2.recent_for_bot("worker")[0]
        assert rec2["status"] == "max_turns"
        assert rec2["stop_reason"] == "max_turns"
    finally:
        ledger2.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario,tool_rounds,calls_per_round",
    [
        ("max_turns_exhausted", 10, 1),
        ("iteration_limit", 2, 5),
    ],
)
async def test_delegate_to_bot_warns_when_target_hits_turn_limit(
    tmp_path: Path,
    scenario: str,
    tool_rounds: int,
    calls_per_round: int,
) -> None:
    bots_dir = tmp_path / "bots"
    _write_trigger_and_handoff_bots(bots_dir, max_turns_per_run=4)
    env = {"TEST_HOOK_SECRET": "super-secret-webhook-key-12345"}

    tool_reg = ToolRegistry()
    tool_reg.register(_DummyReadTool())
    provider = _ScriptedToolProvider(
        tool_rounds=tool_rounds,
        calls_per_round=calls_per_round,
        round_text="Partial handoff notes",
    )
    fake_app = SimpleNamespace(
        state=SimpleNamespace(
            loop_context=LoopContext(
                provider=provider,
                model="local-9b",
                system_prompt="Base",
                max_tokens=512,
                tool_registry=tool_reg,
                cwd=tmp_path,
            )
        )
    )
    reg = BotRegistry(bots_dir=bots_dir, config={}, env=env)
    reg.reload(config={}, env=env)
    ledger = BotSpendLedger(tmp_path / f"handoff-{scenario}.db")
    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        config_provider=lambda: {},
        env_provider=lambda: env,
        app=fake_app,
    )
    try:
        lead_manifest = reg.get("lead")
        assert lead_manifest is not None
        tool = DelegateToBotTool(runner=runner)
        with bot_run_context(
            "lead",
            unattended=True,
            delegation_scope=BotDelegationScope(bot_id="lead", allowed_targets=lead_manifest.delegates_to),
        ):
            res = await tool.execute(
                DelegateToBotInput(target_bot_id="worker", task="Gather status and report back."),
                ToolExecutionContext(cwd=lead_manifest.workspace, metadata={"session_id": "bot:lead:main"}),
            )
        assert not res.is_error
        assert "status=max_turns" in res.output
        assert "stop_reason=max_turns" in res.output
        assert "stopped at its turn limit" in res.output
        assert "may be incomplete" in res.output
        if scenario == "max_turns_exhausted":
            assert "Partial handoff notes" in res.output
            assert any("[WRAP-UP NOTICE:" in sp for sp in provider.seen_system_prompts)
        else:
            assert "Tool iteration limit reached" in res.output
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_delegate_to_bot_normal_completion_has_no_turn_limit_warning(tmp_path: Path) -> None:
    bots_dir = tmp_path / "bots"
    _write_trigger_and_handoff_bots(bots_dir, max_turns_per_run=4)
    env = {"TEST_HOOK_SECRET": "super-secret-webhook-key-12345"}

    tool_reg = ToolRegistry()
    tool_reg.register(_DummyReadTool())
    provider = _ScriptedToolProvider(tool_rounds=1, calls_per_round=1, final_text="Complete handoff answer.")
    fake_app = SimpleNamespace(
        state=SimpleNamespace(
            loop_context=LoopContext(
                provider=provider,
                model="local-9b",
                system_prompt="Base",
                max_tokens=512,
                tool_registry=tool_reg,
                cwd=tmp_path,
            )
        )
    )
    reg = BotRegistry(bots_dir=bots_dir, config={}, env=env)
    reg.reload(config={}, env=env)
    ledger = BotSpendLedger(tmp_path / "handoff-ok.db")
    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        config_provider=lambda: {},
        env_provider=lambda: env,
        app=fake_app,
    )
    try:
        lead_manifest = reg.get("lead")
        assert lead_manifest is not None
        tool = DelegateToBotTool(runner=runner)
        with bot_run_context(
            "lead",
            unattended=True,
            delegation_scope=BotDelegationScope(bot_id="lead", allowed_targets=lead_manifest.delegates_to),
        ):
            res = await tool.execute(
                DelegateToBotInput(target_bot_id="worker", task="Quick check."),
                ToolExecutionContext(cwd=lead_manifest.workspace, metadata={"session_id": "bot:lead:main"}),
            )
        assert not res.is_error
        assert "Complete handoff answer." in res.output
        assert "stopped at its turn limit" not in res.output
        assert "status=max_turns" not in res.output
    finally:
        ledger.close()


# ---------------------------------------------------------------------------
# 2. web_fetch clear truncation notice tests
# ---------------------------------------------------------------------------


def _patch_httpx_mock(monkeypatch: pytest.MonkeyPatch, body: str, content_type: str = "application/json") -> None:
    """Route httpx.AsyncClient through a deterministic MockTransport with public IP pinning."""
    monkeypatch.setattr(
        url_guard,
        "resolve_pinned",
        lambda url, *, block_tailnet=None: (
            url_guard.PinnedTarget("pypi.org", "151.101.0.223", 2, False),
            "",
        ),
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-type": content_type},
            content=body.encode("utf-8"),
            request=request,
        )
    )
    real_client = httpx.AsyncClient

    def _mock_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(web_fetch_mod.httpx, "AsyncClient", _mock_client)


@pytest.mark.asyncio
async def test_web_fetch_oversized_response_includes_clear_truncation_notice(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = '{"releases": {"0.1.0": "' + ("x" * 4900) + '", "0.10.6": "latest"}}'
    total = len(payload)
    assert total > 1000
    _patch_httpx_mock(monkeypatch, payload, content_type="application/json")

    page = await fetch_url_text("https://pypi.org/pypi/oara-prometheus/json", max_chars=1000)
    assert page.truncated is True
    assert page.total_chars == total
    assert page.kept_chars == 1000
    assert "...[truncated]" in page.body
    assert f"1,000 of {total:,} chars" in page.body
    assert f"{total - 1000:,} chars omitted" in page.body
    assert "NOT fetched" in page.body
    assert "do NOT infer" in page.body
    assert '"0.10.6"' not in page.body

    # Also verify through WebFetchTool.execute
    tool = WebFetchTool()
    res = await tool.execute(
        WebFetchInput(url="https://pypi.org/pypi/oara-prometheus/json", max_chars=1000),
        ToolExecutionContext(cwd=tmp_path),
    )
    assert not res.is_error
    assert "...[truncated]" in res.output
    assert "NOT fetched" in res.output


@pytest.mark.asyncio
async def test_web_fetch_non_truncated_response_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = '{"info": {"version": "0.10.6"}}'
    _patch_httpx_mock(monkeypatch, payload, content_type="application/json")

    page = await fetch_url_text("https://pypi.org/pypi/oara-prometheus/json", max_chars=1000)
    assert page.truncated is False
    assert page.total_chars == len(payload)
    assert page.kept_chars == len(payload)
    assert page.body == payload
    assert "truncated" not in page.body.lower()

    tool = WebFetchTool()
    res = await tool.execute(
        WebFetchInput(url="https://pypi.org/pypi/oara-prometheus/json", max_chars=1000),
        ToolExecutionContext(cwd=tmp_path),
    )
    assert not res.is_error
    assert res.output.endswith(f"\n\n{payload}")
    assert "truncated" not in res.output.lower()


# ---------------------------------------------------------------------------
# 3. Event-loop non-blocking tests for web_fetch HTML extraction & DNS guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_fetch_html_extraction_does_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html = "<html><body><article><p>" + ("Prometheus bot telemetry " * 40) + "</p></article></body></html>"
    _patch_httpx_mock(monkeypatch, html, content_type="text/html; charset=utf-8")

    orig_html_to_text = web_fetch_mod._html_to_text

    def slow_html_to_text(raw: str) -> str:
        time.sleep(0.25)
        return orig_html_to_text(raw)

    monkeypatch.setattr(web_fetch_mod, "_html_to_text", slow_html_to_text)

    page, ticks = await _run_while_ticking(
        fetch_url_text("https://example.com/docs", max_chars=5000)
    )
    assert "Prometheus bot telemetry" in page.body
    assert ticks >= 5, f"event loop ticked only {ticks} time(s) during HTML extraction"


@pytest.mark.asyncio
async def test_web_fetch_dns_guard_does_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = '{"ok": true}'
    _patch_httpx_mock(monkeypatch, payload, content_type="application/json")

    def slow_resolve(url: str, *, block_tailnet: bool | None = None) -> tuple[url_guard.PinnedTarget, str]:
        time.sleep(0.15)
        return url_guard.PinnedTarget("example.com", "93.184.216.34", 2, False), ""

    monkeypatch.setattr(url_guard, "resolve_pinned", slow_resolve)

    tool = WebFetchTool()
    res, ticks = await _run_while_ticking(
        tool.execute(
            WebFetchInput(url="https://example.com/api", max_chars=2000),
            ToolExecutionContext(cwd=tmp_path),
        )
    )
    assert not res.is_error
    assert '{"ok": true}' in res.output
    # Both pre-flight check_url and per-hop guard_request_hop (~0.30s total) ran off-loop.
    assert ticks >= 5, f"event loop ticked only {ticks} time(s) during DNS SSRF resolution"
