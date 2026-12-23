"""Tests for local-inference priority queueing, laptop sleep/wake routine catch-up, and bot run summaries."""

from __future__ import annotations

import asyncio
import os
import stat
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from prometheus.bots import (
    BotManifestError,
    BotRegistry,
    BotRoutineScheduler,
    BotRunner,
    BotSpendLedger,
    BotTurnExecution,
    LocalInferenceGate,
    create_bot,
    detect_power_widening,
    is_local_bot_backend,
    parse_bot_manifest,
    serialize_manifest_yaml,
    update_bot,
)
from prometheus.bots.runner import _BotBudgetProviderProxy
from prometheus.engine import pause as _pause
from prometheus.tools.base import ToolExecutionContext
from prometheus.tools.builtin.delegate_to_bot import DelegateToBotInput, DelegateToBotTool


def _local_bot_payload(
    bot_id: str,
    *,
    routines: list[dict[str, Any]] | None = None,
    backend: str = "local",
    plan: str = "local",
    model: str = "qwen-local",
) -> dict[str, Any]:
    return {
        "id": bot_id,
        "name": f"Bot {bot_id}",
        "deployment": "light",
        "exposure": "internal",
        "memory": "isolated",
        "profile": "minimal",
        "enabled": True,
        "soul_text": f"You are {bot_id}.",
        "model": {"backend": backend, "plan": plan, "model": model},
        "limits": {"spend_daily_usd": 5.0, "max_turns_per_run": 10},
        "routines": routines or [],
    }


def test_is_local_bot_backend_classification() -> None:
    assert is_local_bot_backend("local", "local") is True
    assert is_local_bot_backend("ollama", None) is True
    assert is_local_bot_backend("llama_cpp", None) is True
    assert is_local_bot_backend("mlx", None) is True
    assert is_local_bot_backend("custom-box", "local") is True
    assert is_local_bot_backend("anthropic", "api") is False
    assert is_local_bot_backend("openai", "api") is False
    assert is_local_bot_backend("glm", "coding") is False


@pytest.mark.asyncio
async def test_local_gate_prioritizes_interactive_and_serializes_background() -> None:
    gate = LocalInferenceGate(max_concurrent_bg=1)
    events: list[str] = []
    bg1_entered = asyncio.Event()
    bg1_release = asyncio.Event()
    bg2_entered = asyncio.Event()

    async def bg_worker(name: str, entered: asyncio.Event, release: asyncio.Event | None = None) -> None:
        async with gate.background():
            events.append(f"{name}:enter")
            entered.set()
            if release is not None:
                await release.wait()
            events.append(f"{name}:exit")

    # 1. Interactive active blocks background until interactive completes
    async with gate.interactive():
        t1 = asyncio.create_task(bg_worker("bg1", bg1_entered, bg1_release))
        t2 = asyncio.create_task(bg_worker("bg2", bg2_entered))
        await asyncio.sleep(0.03)
        assert not bg1_entered.is_set()
        assert not bg2_entered.is_set()
        snap = gate.snapshot()
        assert snap["interactive_active"] == 1
        assert snap["background_active"] == 0
        assert snap["background_waiting"] == 2

    # Interactive ended -> bg1 enters FIFO, bg2 waits behind bg1
    await asyncio.wait_for(bg1_entered.wait(), timeout=2.0)
    await asyncio.sleep(0.02)
    assert not bg2_entered.is_set()
    assert gate.snapshot()["background_active"] == 1
    assert gate.snapshot()["background_waiting"] == 1

    # Interactive entering while bg1 is running does NOT block interactive
    async with gate.interactive():
        events.append("interactive2:ran")

    # Releasing bg1 lets bg2 run next
    bg1_release.set()
    await asyncio.wait_for(asyncio.gather(t1, t2), timeout=2.0)
    assert events == [
        "bg1:enter",
        "interactive2:ran",
        "bg1:exit",
        "bg2:enter",
        "bg2:exit",
    ]
    assert gate.snapshot() == {
        "interactive_active": 0,
        "background_active": 0,
        "background_waiting": 0,
        "max_concurrent_bg": 1,
    }


@pytest.mark.asyncio
async def test_local_gate_cancellation_wakes_next_waiter_without_leaking() -> None:
    gate = LocalInferenceGate(max_concurrent_bg=1)
    bg2_done = asyncio.Event()
    bg1_queued = asyncio.Event()

    async def bg1() -> None:
        bg1_queued.set()
        async with gate.background():
            await asyncio.sleep(5)

    async def bg2() -> None:
        async with gate.background():
            bg2_done.set()

    async with gate.interactive():
        t1 = asyncio.create_task(bg1())
        await bg1_queued.wait()
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(bg2())
        await asyncio.sleep(0.02)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

    await asyncio.wait_for(bg2_done.wait(), timeout=2.0)
    await t2
    assert gate.snapshot()["background_active"] == 0
    assert gate.snapshot()["background_waiting"] == 0


@pytest.mark.asyncio
async def test_local_gate_wakes_multiple_slots_when_max_concurrent_bg_gt_1() -> None:
    gate = LocalInferenceGate(max_concurrent_bg=2)
    entered_1 = asyncio.Event()
    entered_2 = asyncio.Event()
    release = asyncio.Event()

    async def worker(ev: asyncio.Event) -> None:
        async with gate.background():
            ev.set()
            await release.wait()

    async with gate.interactive():
        t1 = asyncio.create_task(worker(entered_1))
        t2 = asyncio.create_task(worker(entered_2))
        await asyncio.sleep(0.02)
        assert not entered_1.is_set() and not entered_2.is_set()

    # Both workers MUST wake concurrently when interactive exits (no lost wakeup on slot 2).
    await asyncio.wait_for(asyncio.gather(entered_1.wait(), entered_2.wait()), timeout=2.0)
    assert gate.snapshot()["background_active"] == 2
    assert gate.snapshot()["background_waiting"] == 0
    release.set()
    await asyncio.gather(t1, t2)
    assert gate.snapshot()["background_active"] == 0


@pytest.mark.asyncio
async def test_runner_serializes_local_bg_but_not_cloud_bots(tmp_path: Path) -> None:
    bots_dir = tmp_path / "bots"
    create_bot(bots_dir, _local_bot_payload("local-a"))
    create_bot(bots_dir, _local_bot_payload("local-b"))
    create_bot(
        bots_dir,
        _local_bot_payload("cloud-c", backend="anthropic", plan="api", model="claude-sonnet-4-6"),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    reg = BotRegistry(bots_dir)
    ledger = BotSpendLedger(tmp_path / "spend.db")
    gate = LocalInferenceGate(max_concurrent_bg=1)

    active_local = 0
    max_active_local = 0
    cloud_ran_while_interactive = False

    async def _exec(manifest: Any, _sid: str, _prompt: str, _turns: int, _soul: str) -> BotTurnExecution:
        nonlocal active_local, max_active_local, cloud_ran_while_interactive
        if manifest.id == "cloud-c":
            cloud_ran_while_interactive = gate.snapshot()["interactive_active"] > 0
            return BotTurnExecution(reply="cloud ok", model="claude-sonnet-4-6")
        active_local += 1
        max_active_local = max(max_active_local, active_local)
        await asyncio.sleep(0.04)
        active_local -= 1
        return BotTurnExecution(reply="local ok", model="qwen-local")

    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
        turn_executor=_exec,
        local_gate=gate,
    )

    # Cloud bot runs immediately even while an interactive turn holds the local gate
    async with gate.interactive():
        res_cloud = await asyncio.wait_for(runner.run_turn("cloud-c", "ping", unattended=True), timeout=2.0)
        assert res_cloud.reply == "cloud ok"
        assert cloud_ran_while_interactive is True

    # Two local background bots serialize through the local gate
    r_a, r_b = await asyncio.wait_for(
        asyncio.gather(
            runner.run_turn("local-a", "job a", unattended=True),
            runner.run_turn("local-b", "job b", unattended=True),
        ),
        timeout=3.0,
    )
    assert r_a.reply == "local ok"
    assert r_b.reply == "local ok"
    assert max_active_local == 1

    summary = runner.run_summary()
    assert summary["total"] == 3
    assert summary["completed"] == 3
    assert len(runner.recent_runs("local-a")) == 1
    ledger.close()


@pytest.mark.asyncio
async def test_run_summary_counts_max_turns_runs(tmp_path: Path) -> None:
    """A run that stopped at its turn cap (status ``max_turns``) has its own bucket in runs_summary,
    whether the executor reported the stop or raised MaxTurnsExhausted."""
    from prometheus.engine.agent_loop import MaxTurnsExhausted

    bots_dir = tmp_path / "bots"
    create_bot(bots_dir, _local_bot_payload("capped"))
    ledger = BotSpendLedger(tmp_path / "spend.db")
    outcomes = iter(["reported", "raised", "done"])

    async def _exec(_manifest: Any, _sid: str, _prompt: str, _turns: int, _soul: str) -> BotTurnExecution:
        outcome = next(outcomes)
        if outcome == "reported":
            return BotTurnExecution(reply="partial", model="qwen-local", stop_reason="max_turns")
        if outcome == "raised":
            raise MaxTurnsExhausted(4, [], "hit round cap")
        return BotTurnExecution(reply="done", model="qwen-local")

    runner = BotRunner(
        registry=BotRegistry(bots_dir),
        spend_ledger=ledger,
        env_provider=lambda: {},
        turn_executor=_exec,
        local_gate=LocalInferenceGate(max_concurrent_bg=1),
    )
    first = await runner.run_turn("capped", "one", unattended=True)
    assert first.status == "max_turns"
    with pytest.raises(MaxTurnsExhausted):
        await runner.run_turn("capped", "two", unattended=True)
    third = await runner.run_turn("capped", "three", unattended=True)
    assert third.status == "completed"

    summary = runner.run_summary()
    assert summary["total"] == 3
    assert summary["max_turns"] == 2
    assert summary["completed"] == 1
    assert summary["failed"] == 0
    ledger.close()


@pytest.mark.asyncio
async def test_budget_proxy_yields_between_local_bg_calls_for_interactive(tmp_path: Path) -> None:
    bots_dir = tmp_path / "bots"
    manifest = create_bot(bots_dir, _local_bot_payload("yieldbot"))
    ledger = BotSpendLedger(tmp_path / "spend.db")
    gate = LocalInferenceGate(max_concurrent_bg=1)
    called = asyncio.Event()

    class _FakeLocalProvider:
        billing_mode = "local"

        async def stream_message(self, _req: Any):
            called.set()
            yield SimpleNamespace(text="hello", usage={"input_tokens": 10, "output_tokens": 5}, model="qwen-local")

    proxy = _BotBudgetProviderProxy(
        _FakeLocalProvider(),
        manifest=manifest,
        spend_ledger=ledger,
        run_id="r1",
        local_priority_gate=gate,
    )

    async def _consume() -> str:
        out = []
        async for ev in proxy.stream_message(SimpleNamespace(model="qwen-local")):
            out.append(ev.text)
        return "".join(out)

    async with gate.interactive():
        task = asyncio.create_task(_consume())
        await asyncio.sleep(0.03)
        assert not called.is_set()

    result = await asyncio.wait_for(task, timeout=2.0)
    assert result == "hello"
    ledger.close()


def _manifest_payload(
    bot_id: str,
    *,
    workspace: Path,
    routines: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": bot_id,
        "name": f"Bot {bot_id}",
        "deployment": "light",
        "exposure": "internal",
        "memory": "isolated",
        "profile": "minimal",
        "enabled": True,
        "soul": "SOUL.md",
        "workspace": str(workspace),
        "model": {"backend": "local", "plan": "local", "model": "qwen-local"},
        "limits": {"spend_daily_usd": 5.0, "max_turns_per_run": 10},
        "routines": routines or [],
    }


def test_manifest_missed_policy_validation_and_widening(tmp_path: Path) -> None:
    ws = tmp_path / "wakebot" / "workspace"
    # Valid round-trip
    m = parse_bot_manifest(
        _manifest_payload(
            "wakebot",
            workspace=ws,
            routines=[
                {
                    "id": "morning",
                    "schedule": "0 8 * * *",
                    "prompt": "Morning check",
                    "enabled": True,
                    "missed_policy": "run_once",
                    "missed_window_hours": 12,
                }
            ],
        ),
        bots_dir=tmp_path,
    )
    assert m.routines[0].missed_policy == "run_once"
    assert m.routines[0].missed_window_hours == 12
    dumped = serialize_manifest_yaml(m)
    assert "missed_policy: run_once" in dumped
    assert "missed_window_hours: 12" in dumped

    # Invalid missed_policy / missed_window_hours rejected fail-closed
    for bad in (
        {"missed_policy": "replay_all"},
        {"missed_window_hours": 0},
        {"missed_window_hours": 73},
        {"missed_window_hours": True},
    ):
        with pytest.raises(BotManifestError):
            parse_bot_manifest(
                _manifest_payload(
                    "badbot",
                    workspace=tmp_path / "badbot" / "workspace",
                    routines=[{"id": "r1", "schedule": "0 8 * * *", "prompt": "hi", **bad}],
                ),
                bots_dir=tmp_path,
            )

    # Power-widening flags skip -> run_once and widening missed_window_hours
    old_skip = parse_bot_manifest(
        _manifest_payload(
            "wakebot",
            workspace=ws,
            routines=[{"id": "morning", "schedule": "0 8 * * *", "prompt": "Morning check", "enabled": True}],
        ),
        bots_dir=tmp_path,
    )
    assert detect_power_widening(old_skip, m)


@pytest.mark.asyncio
async def test_scheduler_sleep_wake_skip_vs_run_once_and_restart_persistence(
    tmp_path: Path,
) -> None:
    prev_pause = _pause.installed()
    pause_state = _pause.PauseState(tmp_path / "pause.json")
    _pause.install(pause_state)
    ledger = BotSpendLedger(tmp_path / "spend.db")
    try:
        bots_dir = tmp_path / "bots"
        create_bot(
            bots_dir,
            _local_bot_payload(
                "laptop-bot",
                routines=[
                    {
                        "id": "skip-routine",
                        "schedule": "0 8 * * *",
                        "prompt": "Skip if asleep",
                        "enabled": True,
                        "missed_policy": "skip",
                    },
                    {
                        "id": "wake-routine",
                        "schedule": "0 8 * * *",
                        "prompt": "Catch up on wake",
                        "enabled": True,
                        "missed_policy": "run_once",
                        "missed_window_hours": 6,
                    },
                    {
                        "id": "short-window",
                        "schedule": "0 8 * * *",
                        "prompt": "Short catch-up window",
                        "enabled": True,
                        "missed_policy": "run_once",
                        "missed_window_hours": 2,
                    },
                ],
            ),
        )

        calls: list[tuple[str, str]] = []

        async def _exec(_m: Any, sid: str, prompt: str, _turns: int, _soul: str) -> BotTurnExecution:
            calls.append((sid, prompt))
            return BotTurnExecution(reply="ok", model="qwen-local")

        reg = BotRegistry(bots_dir)
        runner = BotRunner(registry=reg, spend_ledger=ledger, turn_executor=_exec)

        # Seed on Day 1 at 07:30 UTC (persists watermarks inside floored bot_spend_ledger.db at 0600)
        sched1 = BotRoutineScheduler(runner, watermark_ledger=ledger, tz=timezone.utc)
        t_seed = datetime(2026, 6, 1, 7, 30, 0, tzinfo=timezone.utc)
        assert await sched1.tick(now=t_seed, seed_only=True) == []
        ledger_path = tmp_path / "spend.db"
        assert ledger_path.exists()
        assert stat.S_IMODE(os.stat(ledger_path).st_mode) == 0o600

        # Simulate laptop sleep + daemon restart; wakes 3 hours late at 11:00 UTC
        # - skip-routine: skipped (age 3h > 120s grace)
        # - wake-routine (6h window): fires ONCE as catch_up
        # - short-window (2h window): skipped (age 3h > 2h window)
        sched2 = BotRoutineScheduler(runner, watermark_ledger=ledger, tz=timezone.utc)
        t_wake = datetime(2026, 6, 1, 11, 0, 0, tzinfo=timezone.utc)
        assert await sched2.tick(now=t_wake, seed_only=True) == []
        receipts = await sched2.tick(now=t_wake + timedelta(seconds=5), wait=True)
        assert len(receipts) == 1
        assert receipts[0]["routine_id"] == "wake-routine"
        assert receipts[0].get("catch_up") is True
        assert len(calls) == 1
        assert calls[0][0] == "bot:laptop-bot:routine-wake-routine"
        assert "Catch-up run" in calls[0][1]

        # A second tick right after does NOT double-fire
        assert await sched2.tick(now=t_wake + timedelta(seconds=35), wait=True) == []

        # Disabled bot advances watermarks so re-enabling later NEVER replays skipped slots
        from prometheus.bots import set_bot_enabled

        set_bot_enabled(bots_dir, "laptop-bot", enabled=False)
        t_disabled_tick = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        assert await sched2.tick(now=t_disabled_tick, wait=True) == []
        # Next day 09:00 while disabled: watermark advances past 08:00 without firing
        t_day2_disabled = datetime(2026, 6, 2, 9, 0, 0, tzinfo=timezone.utc)
        assert await sched2.tick(now=t_day2_disabled, wait=True) == []
        # Re-enable at 09:30: MUST NOT replay Day 2 08:00 as catch-up
        set_bot_enabled(bots_dir, "laptop-bot", enabled=True, confirm=True)
        assert await sched2.tick(now=datetime(2026, 6, 2, 9, 30, 0, tzinfo=timezone.utc), wait=True) == []
        assert len(calls) == 1

        # Pause Everything STILL wins over run_once catch-up:
        # Day 3: pause at 07:50, resume at 08:30, tick at 09:00 -> MUST NOT replay 08:00
        t_pause = datetime(2026, 6, 3, 7, 50, 0, tzinfo=timezone.utc)
        pause_state.pause(by="owner", reason="maintenance")
        assert await sched2.tick(now=t_pause) == []
        pause_state.resume(by="owner")
        # Stamp resumed_at at 08:30 UTC in pause file so 08:00 is before resumed_at
        import json

        parsed_pause = json.loads(pause_state.path.read_text(encoding="utf-8"))
        parsed_pause["resumed_at"] = datetime(2026, 6, 3, 8, 30, 0, tzinfo=timezone.utc).timestamp()
        pause_state.path.write_text(json.dumps(parsed_pause), encoding="utf-8")

        t_after_pause = datetime(2026, 6, 3, 9, 0, 0, tzinfo=timezone.utc)
        assert await sched2.tick(now=t_after_pause, wait=True) == []
        assert len(calls) == 1

        # Day 4: on-time slot at 08:00:30 UTC fires ALL 3 routines normally (no catch_up flag)
        t_ontime = datetime(2026, 6, 4, 8, 0, 30, tzinfo=timezone.utc)
        on_time_res = await sched2.tick(now=t_ontime, wait=True)
        assert {r["routine_id"] for r in on_time_res} == {"skip-routine", "wake-routine", "short-window"}
        assert all("catch_up" not in r for r in on_time_res)

        summary = runner.run_summary(now=t_ontime.timestamp())
        assert summary["total"] == 3  # Day 1 catch-up is >24h old vs Day 4
        assert summary["completed"] == 3
        assert summary["paused"] == 0
    finally:
        ledger.close()
        _pause.install(prev_pause)


def test_bots_routes_expose_local_queue_runs_summary_and_missed_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from prometheus.web.bots_routes import register_bots_routes

    bots_dir = tmp_path / "bots"
    create_bot(
        bots_dir,
        _local_bot_payload(
            "ops",
            routines=[
                {
                    "id": "daily",
                    "schedule": "0 8 * * *",
                    "prompt": "Daily check",
                    "enabled": True,
                    "missed_policy": "run_once",
                    "missed_window_hours": 8,
                }
            ],
        ),
    )
    app = FastAPI()
    monkeypatch.setattr("prometheus.config.paths.data_dir_path", lambda: tmp_path / "data")
    monkeypatch.setattr("prometheus.bots.runtime.default_spend_ledger_path", lambda: tmp_path / "data" / "bot_spend_ledger.db")
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    client = TestClient(app)

    res = client.get("/api/bots")
    assert res.status_code == 200
    body = res.json()
    assert "local_queue" in body
    assert body["local_queue"]["max_concurrent_bg"] >= 1
    assert "runs_summary" in body
    assert body["runs_summary"]["total"] == 0
    assert body["runs_summary"]["max_turns"] == 0
    assert body["bots"][0]["routines"][0]["missed_policy"] == "run_once"
    assert body["bots"][0]["routines"][0]["missed_window_hours"] == 8

    det = client.get("/api/bots/ops")
    assert det.status_code == 200
    det_body = det.json()
    assert det_body["recent_runs"] == []
    assert det_body["bot"]["routines"][0]["missed_policy"] == "run_once"
    assert det_body["bot"]["routines"][0]["missed_window_hours"] == 8


@pytest.mark.asyncio
async def test_delegated_local_bot_chains_reenter_slot_without_deadlock(
    tmp_path: Path,
) -> None:
    """Option A regression (#1092 + #1094): with max_concurrent_local_background=1,
    A -> B, A -> B -> C, and A(local) -> B(cloud) -> C(local) all re-enter the
    caller's held background slot instead of deadlocking, while non-delegated runs
    cannot bypass the gate."""
    bots_dir = tmp_path / "bots"
    create_bot(
        bots_dir,
        {**_local_bot_payload("bot-a"), "delegates_to": ["bot-b", "bot-cloud"]},
    )
    create_bot(
        bots_dir,
        {**_local_bot_payload("bot-b"), "delegates_to": ["bot-c"]},
    )
    create_bot(
        bots_dir,
        _local_bot_payload("bot-c"),
    )
    create_bot(
        bots_dir,
        {
            "id": "bot-cloud",
            "name": "Bot Cloud",
            "soul": "Cloud relay.",
            "profile": "minimal",
            "exposure": "internal",
            "memory": "isolated",
            "model": {"backend": "openai", "model": "gpt-5.6-luna"},
            "delegates_to": ["bot-c"],
        },
    )

    reg = BotRegistry(bots_dir)
    reg.reload()

    gate = LocalInferenceGate(max_concurrent_bg=1)
    observed_active: list[tuple[str, int, bool]] = []
    runner_ref: list[BotRunner] = []

    async def _exec(
        manifest: Any, session_id: str, prompt: str, _mt: int, _soul: str
    ) -> BotTurnExecution:
        snap = gate.snapshot()
        observed_active.append(
            (manifest.id, snap["background_active"], runner_ref[0].bot_holds_local_slot(manifest.id))
        )
        tool = DelegateToBotTool(
            runner=runner_ref[0],
            caller_holds_local_slot=runner_ref[0].bot_holds_local_slot(manifest.id),
        )
        ctx = ToolExecutionContext(cwd=tmp_path, metadata={"session_id": session_id})

        if manifest.id == "bot-a" and "hop_three_step" in prompt:
            res = await tool.execute(DelegateToBotInput(target_bot_id="bot-b", task="to_c"), ctx)
            assert res.is_error is False, res.output
            return BotTurnExecution(reply=f"A->{res.output}", model="local")

        if manifest.id == "bot-a" and "hop_two_step" in prompt:
            res = await tool.execute(DelegateToBotInput(target_bot_id="bot-b", task="leaf"), ctx)
            assert res.is_error is False, res.output
            return BotTurnExecution(reply=f"A->{res.output}", model="local")

        if manifest.id == "bot-b" and "to_c" in prompt:
            res = await tool.execute(DelegateToBotInput(target_bot_id="bot-c", task="leaf"), ctx)
            assert res.is_error is False, res.output
            return BotTurnExecution(reply=f"B->{res.output}", model="local")

        if manifest.id == "bot-a" and "hop_cloud_c" in prompt:
            res = await tool.execute(DelegateToBotInput(target_bot_id="bot-cloud", task="to_c"), ctx)
            assert res.is_error is False, res.output
            return BotTurnExecution(reply=f"A->{res.output}", model="local")

        if manifest.id == "bot-cloud" and "to_c" in prompt:
            res = await tool.execute(DelegateToBotInput(target_bot_id="bot-c", task="leaf"), ctx)
            assert res.is_error is False, res.output
            return BotTurnExecution(reply=f"CLOUD->{res.output}", model="gpt-5.6-luna")

        return BotTurnExecution(reply=f"done:{manifest.id}", model="local")

    runner = BotRunner(
        registry=reg,
        spend_ledger=BotSpendLedger(),
        config_provider=lambda: {"bots": {"max_concurrent_local_background": 1}},
        turn_executor=_exec,
        local_gate=gate,
    )
    runner_ref.append(runner)

    # 1. A -> B with max_concurrent_local_background=1 finishes without timeout.
    res_ab = await asyncio.wait_for(
        runner.run_turn("bot-a", "hop_two_step", unattended=True, timeout_seconds=5.0),
        timeout=5.0,
    )
    assert "done:bot-b" in res_ab.reply
    assert gate.snapshot()["background_active"] == 0
    assert not runner.bot_holds_local_slot("bot-a")
    assert not runner.bot_holds_local_slot("bot-b")

    # 2. A -> B -> C with max_concurrent_local_background=1 finishes without timeout.
    observed_active.clear()
    res_abc = await asyncio.wait_for(
        runner.run_turn("bot-a", "hop_three_step", unattended=True, timeout_seconds=5.0),
        timeout=5.0,
    )
    assert "done:bot-c" in res_abc.reply
    assert [(b, active) for b, active, _ in observed_active] == [
        ("bot-a", 1),
        ("bot-b", 1),
        ("bot-c", 1),
    ]
    assert all(held for _, _, held in observed_active)
    assert gate.snapshot()["background_active"] == 0

    # 3. A(local) -> B(cloud) -> C(local) preserves the caller's held slot across cloud hop.
    observed_active.clear()
    res_mixed = await asyncio.wait_for(
        runner.run_turn("bot-a", "hop_cloud_c", unattended=True, timeout_seconds=5.0),
        timeout=5.0,
    )
    assert "done:bot-c" in res_mixed.reply
    assert [(b, active) for b, active, _ in observed_active] == [
        ("bot-a", 1),
        ("bot-cloud", 1),
        ("bot-c", 1),
    ]
    assert gate.snapshot()["background_active"] == 0

    # 4. Non-delegated calls CANNOT spoof caller_holds_local_slot=True to bypass the gate.
    observed_active.clear()
    await asyncio.wait_for(
        runner.run_turn("bot-c", "direct", unattended=True, caller_holds_local_slot=True),
        timeout=5.0,
    )
    assert observed_active == [("bot-c", 1, True)]
    assert gate.snapshot()["background_active"] == 0


def test_server_capabilities_lists_bot_wake_and_run_summaries() -> None:
    from prometheus.web.ws_server import WebSocketBridge

    bridge = WebSocketBridge.__new__(WebSocketBridge)
    bridge.config = {}
    caps = bridge._server_capabilities()
    assert "bot_wake_catchup" in caps
    assert "bot_run_summaries" in caps


# ── Review #2 of #1094 (2026-12-23) ─────────────────────────────────────────────────────────────
# Each of the next seven tests failed at 8feb0fc (moved here from Review #2's test file).

_R2_CLOUD = {"backend": "openai", "model": "gpt-5.6-luna"}


def _r2_runner(
    tmp_path: Path, payloads: list[dict[str, Any]], execu: Any, limit: int = 1, timeout: float = 3.0
) -> tuple[BotRunner, LocalInferenceGate]:
    d = tmp_path / "bots"
    for p in payloads:
        create_bot(d, p)
    reg = BotRegistry(d)
    reg.reload()
    gate = LocalInferenceGate(max_concurrent_bg=limit)
    r = BotRunner(
        registry=reg,
        spend_ledger=BotSpendLedger(),
        config_provider=lambda: {
            "bots": {"max_concurrent_local_background": limit, "unattended_run_timeout_seconds": timeout}
        },
        turn_executor=execu,
        local_gate=gate,
    )
    return r, gate


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_model", ["local", "cloud"])
async def test_r1_chat_with_bot_delegates_to_local_bot(tmp_path: Path, chat_model: str) -> None:
    """Owner chats with bot-a (interactive); it hands a task to local bot-b."""

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        return BotTurnExecution(reply=f"done:{m.id}", model="local")

    a = {**_local_bot_payload("bot-a"), "delegates_to": ["bot-b"]}
    if chat_model == "cloud":
        a["model"] = _R2_CLOUD
    r, gate = _r2_runner(tmp_path, [a, _local_bot_payload("bot-b")], _exec)
    out: dict[str, Any] = {}

    async def _factory(manifest: Any, soul: str, turns: int, sid: str, usage: Any) -> Any:
        async with gate.interactive():  # what ws_server does around the owner's turn
            tool = DelegateToBotTool(runner=r)  # what build_bot_loop_context registers for attended chats
            res = await tool.execute(
                DelegateToBotInput(target_bot_id="bot-b", task="leaf"),
                ToolExecutionContext(cwd=tmp_path, metadata={"session_id": sid}),
            )
            out["res"] = res
            return ("x", None), BotTurnExecution(reply="x", model="local")

    t0 = time.monotonic()
    await r.run_guarded_session_turn("bot-a", "bot:bot-a:main", _factory)
    print("took", round(time.monotonic() - t0, 2), out["res"].is_error, repr(out["res"].output))
    assert not out["res"].is_error, out["res"].output


@pytest.mark.asyncio
async def test_r4_queue_time_counts_against_run_timeout(tmp_path: Path) -> None:
    ran = []

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        ran.append(m.id)
        await asyncio.sleep(0.7)
        return BotTurnExecution(reply="ok", model="local")

    ids = ["bot-a", "bot-b", "bot-c"]
    r, gate = _r2_runner(tmp_path, [_local_bot_payload(i) for i in ids], _exec, timeout=1.0)
    await asyncio.gather(*(r.run_turn(i, "go") for i in ids), return_exceptions=True)
    st = {i: r.last_run(i)["status"] for i in ids}  # type: ignore[index]
    print(st, "ran:", ran)
    assert set(st.values()) == {"completed"}, st


@pytest.mark.asyncio
async def test_r4b_long_chat_times_out_queued_bot(tmp_path: Path) -> None:
    ran = []

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        ran.append(m.id)
        return BotTurnExecution(reply="ok", model="local")

    r, gate = _r2_runner(tmp_path, [_local_bot_payload("bot-a")], _exec, timeout=0.5)
    async with gate.interactive():
        t = asyncio.create_task(r.run_turn("bot-a", "go"))
        await asyncio.sleep(0.8)
    await asyncio.gather(t, return_exceptions=True)
    print(r.last_run("bot-a"), ran)
    assert r.last_run("bot-a")["status"] == "completed"  # type: ignore[index]


@pytest.mark.asyncio
async def test_r2_lock_slot_inversion(tmp_path: Path) -> None:
    """bot-a routine delegates to bot-b while bot-b's own routine is queued behind bot-a."""
    out: dict[str, Any] = {}
    started = asyncio.Event()
    ref: list[BotRunner] = []

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        if m.id == "bot-a":
            started.set()
            await asyncio.sleep(0.2)
            tool = DelegateToBotTool(runner=ref[0], caller_holds_local_slot=True)
            t0 = time.monotonic()
            res = await tool.execute(
                DelegateToBotInput(target_bot_id="bot-b", task="leaf"),
                ToolExecutionContext(cwd=tmp_path, metadata={"session_id": sid}),
            )
            out["res"] = (round(time.monotonic() - t0, 2), res.is_error, res.output)
        else:
            await asyncio.sleep(0.1)
        return BotTurnExecution(reply="ok", model="local")

    r, gate = _r2_runner(
        tmp_path,
        [{**_local_bot_payload("bot-a"), "delegates_to": ["bot-b"]}, _local_bot_payload("bot-b")],
        _exec,
        timeout=60.0,
    )
    ref.append(r)
    ta = asyncio.create_task(r.run_turn("bot-a", "go"))
    await started.wait()
    tb = asyncio.create_task(r.run_turn("bot-b", "routine"))
    await asyncio.gather(ta, tb, return_exceptions=True)
    print(out, r.last_run("bot-a")["status"], r.last_run("bot-b")["status"])  # type: ignore[index]
    assert not out["res"][1], out


@pytest.mark.asyncio
async def test_r9_stale_persisted_watermark(tmp_path: Path) -> None:
    calls = []

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        calls.append(prompt)
        return BotTurnExecution(reply="ok", model="local")

    d = tmp_path / "bots"

    def rt(p: str) -> list[dict[str, Any]]:
        return [
            {"id": "r", "schedule": "0 9 * * *", "prompt": "p", "enabled": True,
             "missed_policy": p, "missed_window_hours": 6}
        ]

    create_bot(d, _local_bot_payload("bot-a", routines=rt("run_once")))
    reg = BotRegistry(d)
    reg.reload()
    led = BotSpendLedger(tmp_path / "s.db")
    r = BotRunner(registry=reg, spend_ledger=led, turn_executor=_exec, local_gate=LocalInferenceGate())
    s = BotRoutineScheduler(r, watermark_ledger=led, tz=timezone.utc)

    def D(day: int, h: int, m: int = 0) -> datetime:
        return datetime(2026, 6, day, h, m, 5, tzinfo=timezone.utc)

    await s.tick(now=D(1, 8), seed_only=True)
    await s.tick(now=D(1, 9), wait=True)
    assert len(calls) == 1
    # owner switches to skip; day 2 runs on time; then back to run_once at 10:00
    update_bot(d, "bot-a", {"routines": rt("skip")})
    reg.reload()
    await s.tick(now=D(2, 9), wait=True)
    assert len(calls) == 2
    update_bot(d, "bot-a", {"routines": rt("run_once")}, confirm=True)
    reg.reload()
    await s.tick(now=D(2, 10), wait=True)
    s2 = BotRoutineScheduler(r, watermark_ledger=led, tz=timezone.utc)
    await s2.tick(now=D(2, 11), seed_only=True)
    rec = await s2.tick(now=D(2, 11, 1), wait=True)
    print("runs", len(calls), rec)
    assert len(calls) == 2, "day-2 run replayed after a restart"
    led.close()


@pytest.mark.asyncio
async def test_r6_owner_chat_waits_behind_queue(tmp_path: Path) -> None:
    """bot-b's routine is queued behind bot-a; the owner opens a chat with bot-b."""

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        await asyncio.sleep(2.0)
        return BotTurnExecution(reply="ok", model="local")

    r, gate = _r2_runner(tmp_path, [_local_bot_payload("bot-a"), _local_bot_payload("bot-b")], _exec, timeout=30)
    ta = asyncio.create_task(r.run_turn("bot-a", "go"))
    await asyncio.sleep(0.1)
    tb = asyncio.create_task(r.run_turn("bot-b", "routine"))
    await asyncio.sleep(0.1)

    async def _f(manifest: Any, soul: str, turns: int, sid: str, usage: Any) -> Any:
        async with gate.interactive():
            return ("hi", None), BotTurnExecution(reply="hi", model="local")

    t0 = time.monotonic()
    await r.run_guarded_session_turn("bot-b", "bot:bot-b:main", _f)
    w = time.monotonic() - t0
    print("owner waited", round(w, 2))
    await asyncio.gather(ta, tb)
    assert w < 1.0, w


# ── The rest of Review #2's list: queued runs, the queue cap, the owner chain, defaults ───────────


async def _until(pred: Any, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.005)


def _queued_behind_bot_a(
    tmp_path: Path, extra: list[str], *, timeout: float = 30.0
) -> tuple[BotRunner, LocalInferenceGate, asyncio.Event, list[str]]:
    """Runner where bot-a's run holds the single local slot until the returned event is set."""
    release = asyncio.Event()
    ran: list[str] = []

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        ran.append(m.id)
        if m.id == "bot-a":
            await release.wait()
        return BotTurnExecution(reply="ok", model="local")

    r, gate = _r2_runner(
        tmp_path, [_local_bot_payload(b) for b in ["bot-a", *extra]], _exec, timeout=timeout
    )
    return r, gate, release, ran


@pytest.mark.asyncio
async def test_queued_run_is_dropped_by_pause_everything(tmp_path: Path) -> None:
    prev_pause = _pause.installed()
    state = _pause.PauseState(tmp_path / "pause.json")
    _pause.install(state)
    try:
        r, gate, release, ran = _queued_behind_bot_a(tmp_path, ["bot-b"])
        ta = asyncio.create_task(r.run_turn("bot-a", "go"))
        await _until(lambda: ran == ["bot-a"])
        tb = asyncio.create_task(r.run_turn("bot-b", "queued"))
        await _until(lambda: gate.snapshot()["background_waiting"] == 1)
        # What Pause Everything does (web/pause_routes.py): pause, then cancel every running turn.
        state.pause(by="owner", reason="test")
        for task in _pause.running_turn_tasks():
            task.cancel()
        results = await asyncio.gather(ta, tb, return_exceptions=True)
        assert all(isinstance(x, _pause.Paused) for x in results), results
        assert r.last_run("bot-b")["status"] == "paused"  # type: ignore[index]
        state.resume(by="owner")
        release.set()
        await asyncio.sleep(0.05)
        assert ran == ["bot-a"]
        snap = gate.snapshot()
        assert snap["background_active"] == 0 and snap["background_waiting"] == 0
    finally:
        _pause.install(prev_pause)


@pytest.mark.asyncio
async def test_run_queued_across_a_pause_and_resume_never_starts(tmp_path: Path) -> None:
    """Even if a queued run escaped the pause's sweep, it must not start after the resume."""
    prev_pause = _pause.installed()
    state = _pause.PauseState(tmp_path / "pause.json")
    _pause.install(state)
    try:
        r, gate, release, ran = _queued_behind_bot_a(tmp_path, ["bot-b"])
        ta = asyncio.create_task(r.run_turn("bot-a", "go"))
        await _until(lambda: ran == ["bot-a"])
        tb = asyncio.create_task(r.run_turn("bot-b", "queued"))
        await _until(lambda: gate.snapshot()["background_waiting"] == 1)
        state.pause(by="owner", reason="test")  # no sweep: simulates a run the sweep missed
        state.resume(by="owner")
        release.set()
        await ta
        with pytest.raises(_pause.Paused):
            await tb
        assert ran == ["bot-a"]
        assert r.last_run("bot-b")["status"] == "paused"  # type: ignore[index]
        assert gate.snapshot()["background_active"] == 0
    finally:
        _pause.install(prev_pause)


@pytest.mark.asyncio
async def test_queued_run_is_dropped_on_disable_and_delete(tmp_path: Path) -> None:
    from prometheus.bots import delete_bot, set_bot_enabled

    r, gate, release, ran = _queued_behind_bot_a(tmp_path, ["bot-b", "bot-c", "bot-d", "bot-e"])
    bots_dir = tmp_path / "bots"
    ta = asyncio.create_task(r.run_turn("bot-a", "go"))
    await _until(lambda: ran == ["bot-a"])
    queued = {b: asyncio.create_task(r.run_turn(b, "queued")) for b in ["bot-b", "bot-c", "bot-d", "bot-e"]}
    await _until(lambda: gate.snapshot()["background_waiting"] == 4)
    # What the disable and delete routes do: change the manifest, then cancel the bot's runs.
    set_bot_enabled(bots_dir, "bot-b", enabled=False)
    assert r.cancel_bot("bot-b") == 1
    delete_bot(bots_dir, "bot-c")
    assert r.cancel_bot("bot-c") == 1
    # Changed on disk only (no cancel): the run is refused when its turn comes.
    set_bot_enabled(bots_dir, "bot-d", enabled=False)
    delete_bot(bots_dir, "bot-e")
    release.set()
    await ta
    results = {b: (await asyncio.gather(t, return_exceptions=True))[0] for b, t in queued.items()}
    assert isinstance(results["bot-b"], asyncio.CancelledError)
    assert isinstance(results["bot-c"], asyncio.CancelledError)
    assert isinstance(results["bot-d"], BotManifestError) and "disabled" in str(results["bot-d"])
    assert isinstance(results["bot-e"], LookupError)
    assert ran == ["bot-a"]
    assert r.last_run("bot-b")["status"] == "cancelled"  # type: ignore[index]
    assert r.last_run("bot-c")["status"] == "cancelled"  # type: ignore[index]
    assert r.last_run("bot-d")["status"] == "failed"  # type: ignore[index]
    snap = gate.snapshot()
    assert snap["background_active"] == 0 and snap["background_waiting"] == 0


@pytest.mark.asyncio
async def test_local_queue_cap_gives_up_with_a_local_model_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import prometheus.bots.runner as runner_mod
    from prometheus.bots.local_queue import LocalModelQueueTimeout

    monkeypatch.setattr(runner_mod, "_MIN_LOCAL_QUEUE_TIMEOUT_SECONDS", 0.0)
    r, gate, release, ran = _queued_behind_bot_a(tmp_path, ["bot-b"])
    r._config_provider = lambda: {"bots": {"local_queue_timeout_seconds": 0.3}}
    ta = asyncio.create_task(r.run_turn("bot-a", "go"))
    await _until(lambda: ran == ["bot-a"])
    t0 = time.monotonic()
    with pytest.raises(LocalModelQueueTimeout) as exc_info:
        await r.run_turn("bot-b", "queued")
    assert 0.25 <= time.monotonic() - t0 < 2.0
    assert "waiting" in str(exc_info.value) and "local model" in str(exc_info.value)
    last = r.last_run("bot-b")
    assert last is not None and last["status"] == "timed_out" and "local model" in last["error"]
    assert ran == ["bot-a"]
    assert gate.snapshot()["background_waiting"] == 0
    release.set()
    await ta


@pytest.mark.asyncio
async def test_time_yielding_to_a_chat_is_not_run_time(tmp_path: Path) -> None:
    """A running local bot yields between model calls while the owner chats; that wait is not
    counted in its run timeout (the budget proxy calls wait_for_interactive_idle before each call)."""
    working = asyncio.Event()
    ref: list[LocalInferenceGate] = []

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        working.set()
        await asyncio.sleep(0.05)
        await ref[0].wait_for_interactive_idle()
        return BotTurnExecution(reply="ok", model="local")

    r, gate = _r2_runner(tmp_path, [_local_bot_payload("bot-a")], _exec, timeout=0.5)
    ref.append(gate)
    task = asyncio.create_task(r.run_turn("bot-a", "go"))
    await working.wait()
    async with gate.interactive():
        await asyncio.sleep(0.8)
    res = await task
    assert res.status == "completed"


@pytest.mark.asyncio
async def test_delegate_waiting_for_the_local_model_pauses_its_callers_run_clock(tmp_path: Path) -> None:
    """A cloud bot hands off to a local bot that queues behind another run: the caller only waits for
    its delegate, so the delegate's queue time is not counted in the caller's run timeout either."""
    hold = asyncio.Event()
    ran: list[str] = []
    ref: list[BotRunner] = []

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        ran.append(m.id)
        if m.id == "bot-hold":
            await hold.wait()
        if m.id == "bot-cloud":
            res = await DelegateToBotTool(runner=ref[0]).execute(
                DelegateToBotInput(target_bot_id="bot-b", task="leaf"),
                ToolExecutionContext(cwd=tmp_path, metadata={"session_id": sid}),
            )
            assert not res.is_error, res.output
        return BotTurnExecution(reply=f"done:{m.id}", model="x")

    cloud = {**_local_bot_payload("bot-cloud"), "model": _R2_CLOUD, "delegates_to": ["bot-b"]}
    r, gate = _r2_runner(
        tmp_path, [_local_bot_payload("bot-hold"), cloud, _local_bot_payload("bot-b")], _exec, timeout=0.5
    )
    ref.append(r)
    th = asyncio.create_task(r.run_turn("bot-hold", "hold the slot", timeout_seconds=30))
    await _until(lambda: ran == ["bot-hold"])
    tc = asyncio.create_task(r.run_turn("bot-cloud", "go"))
    await _until(lambda: gate.snapshot()["background_waiting"] == 1)
    await asyncio.sleep(0.8)  # longer than both run timeouts
    hold.set()
    await th
    res = await tc
    assert res.status == "completed"
    assert ran == ["bot-hold", "bot-cloud", "bot-b"]


@pytest.mark.asyncio
async def test_owner_chat_handoff_chain_skips_queue_and_stays_unattended(tmp_path: Path) -> None:
    """Work handed off from the owner's live chat is part of it through the whole chain: no
    background slot and no yielding, even while a background run holds the only slot; on a local
    model it counts as interactive work. It stays unattended for approvals."""
    from prometheus.engine.tool_context import RUN_UNATTENDED

    hold = asyncio.Event()
    seen: dict[str, tuple[bool, int, int]] = {}
    ref: list[BotRunner] = []

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        if m.id == "bot-hold":
            await hold.wait()
            return BotTurnExecution(reply="held", model="local")
        snap = ref_gate[0].snapshot()
        seen[m.id] = (RUN_UNATTENDED.get(), snap["interactive_active"], snap["background_active"])
        if m.id == "bot-b":
            res = await DelegateToBotTool(runner=ref[0]).execute(
                DelegateToBotInput(target_bot_id="bot-c", task="leaf"),
                ToolExecutionContext(cwd=tmp_path, metadata={"session_id": sid}),
            )
            assert not res.is_error, res.output
        return BotTurnExecution(reply=f"done:{m.id}", model="local")

    ref_gate: list[LocalInferenceGate] = []
    a = {**_local_bot_payload("bot-a"), "model": _R2_CLOUD, "delegates_to": ["bot-b"]}
    b = {**_local_bot_payload("bot-b"), "delegates_to": ["bot-c"]}
    r, gate = _r2_runner(
        tmp_path, [_local_bot_payload("bot-hold"), a, b, _local_bot_payload("bot-c")], _exec, timeout=30
    )
    ref.append(r)
    ref_gate.append(gate)
    th = asyncio.create_task(r.run_turn("bot-hold", "hold the slot"))
    await _until(lambda: gate.snapshot()["background_active"] == 1)

    async def _factory(manifest: Any, soul: str, turns: int, sid: str, usage: Any) -> Any:
        # A chat on a cloud model: no interactive() around it (see the routes test below).
        res = await DelegateToBotTool(runner=r).execute(
            DelegateToBotInput(target_bot_id="bot-b", task="to_c"),
            ToolExecutionContext(cwd=tmp_path, metadata={"session_id": sid}),
        )
        return (res, None), BotTurnExecution(reply="x", model="gpt")

    res, _usage = await asyncio.wait_for(
        r.run_guarded_session_turn("bot-a", "bot:bot-a:main", _factory), timeout=5.0
    )
    assert not res.is_error, res.output
    # Both hops ran while bot-hold kept the only slot: unattended, interactive, no new slot.
    assert seen == {"bot-b": (True, 1, 1), "bot-c": (True, 2, 1)}
    assert not r.bot_serves_owner_chat("bot-a") and not r.bot_serves_owner_chat("bot-b")
    assert gate.snapshot()["interactive_active"] == 0
    hold.set()
    await th


def test_bot_chat_holds_local_model_priority_only_on_a_local_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI

    from prometheus.bots import reset_local_inference_gate
    from prometheus.web.bots_routes import register_bots_routes

    bots_dir = tmp_path / "bots"
    create_bot(bots_dir, _local_bot_payload("on-local"))
    create_bot(bots_dir, {**_local_bot_payload("on-cloud"), "model": _R2_CLOUD})
    app = FastAPI()
    monkeypatch.setattr("prometheus.config.paths.data_dir_path", lambda: tmp_path / "data")
    monkeypatch.setattr(
        "prometheus.bots.runtime.default_spend_ledger_path", lambda: tmp_path / "data" / "bot_spend_ledger.db"
    )
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    gate = reset_local_inference_gate()
    seen: dict[str, int] = {}

    async def _chat(session_id: str) -> None:
        async def _turn(bot_ctx: Any, usage: dict[str, Any]) -> tuple[str, Any]:
            seen[session_id] = gate.snapshot()["interactive_active"]
            return "hi", None

        await app.state.run_bot_session_turn(session_id, None, _turn)

    try:
        asyncio.run(_chat("bot:on-local:main"))
        asyncio.run(_chat("bot:on-cloud:main"))
    finally:
        reset_local_inference_gate()
    assert seen == {"bot:on-local:main": 1, "bot:on-cloud:main": 0}


def test_missed_policy_defaults_to_run_once_and_skip_is_written_out(tmp_path: Path) -> None:
    ws = tmp_path / "defaults" / "workspace"
    routine = {"id": "daily", "schedule": "0 8 * * *", "prompt": "Daily check", "enabled": True}
    m = parse_bot_manifest(_manifest_payload("defaults", workspace=ws, routines=[routine]), bots_dir=tmp_path)
    assert (m.routines[0].missed_policy, m.routines[0].missed_window_hours) == ("run_once", 6)
    assert "missed_policy:" not in serialize_manifest_yaml(m)

    skip = parse_bot_manifest(
        _manifest_payload("defaults", workspace=ws, routines=[{**routine, "missed_policy": "skip"}]),
        bots_dir=tmp_path,
    )
    assert "missed_policy: skip" in serialize_manifest_yaml(skip)
    again = parse_bot_manifest(
        _manifest_payload("defaults", workspace=ws, routines=[{**routine, "missed_policy": None}]),
        bots_dir=tmp_path,
    )
    assert again.routines[0].missed_policy == "run_once"


def test_routine_edit_without_missed_fields_keeps_current_values(tmp_path: Path) -> None:
    bots_dir = tmp_path / "bots"

    def rt(**extra: Any) -> dict[str, Any]:
        return {"id": "daily", "schedule": "0 8 * * *", "prompt": "Daily check", "enabled": True, **extra}

    create_bot(
        bots_dir,
        _local_bot_payload(
            "keeper",
            routines=[rt(missed_policy="run_once", missed_window_hours=12), {**rt(missed_policy="skip"), "id": "quiet"}],
        ),
    )
    # A client that does not know the fields edits both prompts (absent, and null).
    m, widening = update_bot(
        bots_dir,
        "keeper",
        {
            "routines": [
                {**rt(), "prompt": "Daily check, edited"},
                {**rt(missed_policy=None, missed_window_hours=None), "id": "quiet", "prompt": "Quiet, edited"},
            ]
        },
        confirm=True,
    )
    got = {r.id: (r.missed_policy, r.missed_window_hours, r.prompt) for r in m.routines}
    assert got == {
        "daily": ("run_once", 12, "Daily check, edited"),
        "quiet": ("skip", 6, "Quiet, edited"),
    }
    # An explicit value still changes it.
    m2, _ = update_bot(
        bots_dir, "keeper", {"routines": [rt(missed_window_hours=2), {**rt(), "id": "quiet"}]}, confirm=True
    )
    got2 = {r.id: (r.missed_policy, r.missed_window_hours) for r in m2.routines}
    assert got2 == {"daily": ("run_once", 2), "quiet": ("skip", 6)}


@pytest.mark.asyncio
async def test_first_start_after_upgrade_replays_nothing_and_skips_are_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    calls: list[str] = []

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        calls.append(sid)
        return BotTurnExecution(reply="ok", model="local")

    bots_dir = tmp_path / "bots"
    base = {"schedule": "0 8 * * *", "prompt": "p", "enabled": True}
    create_bot(
        bots_dir,
        _local_bot_payload(
            "laptop", routines=[{**base, "id": "default"}, {**base, "id": "quiet", "missed_policy": "skip"}]
        ),
    )
    reg = BotRegistry(bots_dir)
    ledger = BotSpendLedger(tmp_path / "spend.db")
    runner = BotRunner(registry=reg, spend_ledger=ledger, turn_executor=_exec, local_gate=LocalInferenceGate())

    # First start after the upgrade, three hours after today's 08:00: no saved rows, nothing replays.
    s1 = BotRoutineScheduler(runner, watermark_ledger=ledger, tz=timezone.utc)
    await s1.tick(now=datetime(2026, 6, 1, 11, 0, tzinfo=timezone.utc), seed_only=True)
    assert await s1.tick(now=datetime(2026, 6, 1, 11, 0, 30, tzinfo=timezone.utc), wait=True) == []
    assert calls == []
    saved = ledger.load_routine_watermarks()
    assert set(saved) == {("laptop", "default"), ("laptop", "quiet")}  # rows for every policy

    # The daemon stays up; the laptop sleeps through day 2's 08:00 and wakes at 10:00.
    caplog.set_level(logging.INFO, logger="prometheus.bots.runner")
    receipts = await s1.tick(now=datetime(2026, 6, 2, 10, 0, tzinfo=timezone.utc), wait=True)
    assert [x["routine_id"] for x in receipts] == ["default"] and receipts[0].get("catch_up") is True
    skipped = [rec.getMessage() for rec in caplog.records if "is skipped" in rec.getMessage()]
    assert len(skipped) == 1 and "laptop/quiet" in skipped[0] and "missed_policy=skip" in skipped[0]
    assert ledger.load_routine_watermarks()[("laptop", "quiet")].startswith("2026-06-02T08:00")
    ledger.close()


@pytest.mark.asyncio
async def test_watermarks_are_cleared_when_a_bot_or_routine_is_deleted(tmp_path: Path) -> None:
    from prometheus.bots import delete_bot

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        return BotTurnExecution(reply="ok", model="local")

    bots_dir = tmp_path / "bots"
    base = {"schedule": "0 8 * * *", "prompt": "p", "enabled": True}
    create_bot(bots_dir, _local_bot_payload("one", routines=[{**base, "id": "a"}, {**base, "id": "b"}]))
    create_bot(bots_dir, _local_bot_payload("two", routines=[{**base, "id": "c"}]))
    reg = BotRegistry(bots_dir)
    ledger = BotSpendLedger(tmp_path / "spend.db")
    runner = BotRunner(registry=reg, spend_ledger=ledger, turn_executor=_exec, local_gate=LocalInferenceGate())
    sched = BotRoutineScheduler(runner, watermark_ledger=ledger, tz=timezone.utc)
    await sched.tick(now=datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc), seed_only=True)
    assert set(ledger.load_routine_watermarks()) == {("one", "a"), ("one", "b"), ("two", "c")}

    # Deleted through the routes: they call forget_routines at once.
    update_bot(bots_dir, "one", {"routines": [{**base, "id": "a"}]})
    sched.forget_routines("one", ["b"])
    assert set(ledger.load_routine_watermarks()) == {("one", "a"), ("two", "c")}
    # Deleted any other way (by hand, or while no scheduler was running): pruned on the next tick.
    delete_bot(bots_dir, "two")
    await sched.tick(now=datetime(2026, 6, 1, 9, 1, tzinfo=timezone.utc), wait=True)
    assert set(ledger.load_routine_watermarks()) == {("one", "a")}
    # Deleting the whole bot clears all of its rows.
    sched.forget_routines("one")
    assert ledger.load_routine_watermarks() == {}
    ledger.close()


def test_update_route_clears_the_watermark_of_a_removed_routine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from prometheus.web.bots_routes import register_bots_routes

    bots_dir = tmp_path / "bots"
    base = {"schedule": "0 8 * * *", "prompt": "p", "enabled": True}
    create_bot(bots_dir, _local_bot_payload("ops", routines=[{**base, "id": "keep"}, {**base, "id": "drop"}]))
    ledger_path = tmp_path / "data" / "bot_spend_ledger.db"
    ledger = BotSpendLedger(ledger_path)
    ledger.save_routine_watermarks(
        {("ops", "keep"): "2026-06-01T08:00:00+00:00", ("ops", "drop"): "2026-06-01T08:00:00+00:00"}
    )
    ledger.close()
    app = FastAPI()
    monkeypatch.setattr("prometheus.config.paths.data_dir_path", lambda: tmp_path / "data")
    monkeypatch.setattr("prometheus.bots.runtime.default_spend_ledger_path", lambda: ledger_path)
    monkeypatch.setattr("prometheus.bots.default_spend_ledger_path", lambda: ledger_path)
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    client = TestClient(app)
    res = client.put("/api/bots/ops", json={"routines": [{**base, "id": "keep"}]})
    assert res.status_code == 200, res.text
    check = BotSpendLedger(ledger_path)
    assert set(check.load_routine_watermarks()) == {("ops", "keep")}
    check.close()


@pytest.mark.asyncio
async def test_queued_run_never_holds_the_slot_while_its_bot_is_busy(tmp_path: Path) -> None:
    """An attended run of local bot X holds X's lock without a slot. X's routine fires and must not
    take the slot while it waits for X: X's run hands off to local bot Z, which needs that slot, and
    other bots' background runs must not sit behind an idle slot either."""
    ran: list[str] = []
    ref: list[BotRunner] = []
    z_done = asyncio.Event()

    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        ran.append(f"{m.id}:{prompt}")
        if m.id == "bot-x" and prompt == "attended":
            await asyncio.sleep(0.1)  # the routine below is queued by now
            res = await DelegateToBotTool(runner=ref[0]).execute(
                DelegateToBotInput(target_bot_id="bot-z", task="leaf"),
                ToolExecutionContext(cwd=tmp_path, metadata={"session_id": sid}),
            )
            assert not res.is_error, res.output
            await z_done.wait()
        if m.id == "bot-z":
            z_done.set()
        return BotTurnExecution(reply="ok", model="local")

    x = {**_local_bot_payload("bot-x"), "delegates_to": ["bot-z"]}
    r, gate = _r2_runner(
        tmp_path, [x, _local_bot_payload("bot-z"), _local_bot_payload("bot-y")], _exec, timeout=30
    )
    ref.append(r)
    attended = asyncio.create_task(r.run_turn("bot-x", "attended", unattended=False))
    await _until(lambda: ran == ["bot-x:attended"])
    routine = asyncio.create_task(r.run_turn("bot-x", "routine"))
    await asyncio.sleep(0.02)
    assert gate.snapshot()["background_active"] == 0  # X's routine waits for X, holding nothing
    other = await asyncio.wait_for(r.run_turn("bot-y", "other"), timeout=2.0)
    assert other.status == "completed"
    res = await asyncio.wait_for(attended, timeout=3.0)
    assert res.status == "completed"
    assert (await asyncio.wait_for(routine, timeout=3.0)).status == "completed"
    z_at = next(i for i, x in enumerate(ran) if x.startswith("bot-z:"))
    assert z_at < ran.index("bot-x:routine")
    snap = gate.snapshot()
    assert snap["background_active"] == 0 and snap["background_waiting"] == 0


@pytest.mark.asyncio
async def test_pause_check_survives_a_wall_clock_step(tmp_path: Path) -> None:
    """The queued-across-a-resume check compares resume records, not times: a resume stamped in the
    future (the wall clock stepped back afterwards) must not refuse every later run."""
    import json

    prev_pause = _pause.installed()
    state = _pause.PauseState(tmp_path / "pause.json")
    _pause.install(state)
    try:
        state.pause(by="owner", reason="test")
        state.resume(by="owner")
        data = json.loads(state.path.read_text(encoding="utf-8"))
        data["resumed_at"] = time.time() + 3600
        state.path.write_text(json.dumps(data), encoding="utf-8")

        async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
            return BotTurnExecution(reply="ok", model="local")

        r, _gate = _r2_runner(tmp_path, [_local_bot_payload("bot-a")], _exec)
        assert (await r.run_turn("bot-a", "go")).status == "completed"
    finally:
        _pause.install(prev_pause)


@pytest.mark.asyncio
async def test_prune_keeps_rows_of_a_bot_whose_manifest_does_not_parse(tmp_path: Path) -> None:
    async def _exec(m: Any, sid: str, prompt: str, _t: int, _s: str) -> BotTurnExecution:
        return BotTurnExecution(reply="ok", model="local")

    bots_dir = tmp_path / "bots"
    base = {"schedule": "0 8 * * *", "prompt": "p", "enabled": True}
    create_bot(bots_dir, _local_bot_payload("handedit", routines=[{**base, "id": "a"}]))
    reg = BotRegistry(bots_dir)
    ledger = BotSpendLedger(tmp_path / "spend.db")
    runner = BotRunner(registry=reg, spend_ledger=ledger, turn_executor=_exec, local_gate=LocalInferenceGate())
    sched = BotRoutineScheduler(runner, watermark_ledger=ledger, tz=timezone.utc)
    await sched.tick(now=datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc), seed_only=True)
    assert set(ledger.load_routine_watermarks()) == {("handedit", "a")}
    manifest = next(p for p in bots_dir.rglob("*.y*ml") if "handedit" in str(p))
    manifest.write_text("id: handedit\nthis is: [not valid\n", encoding="utf-8")
    await sched.tick(now=datetime(2026, 6, 1, 9, 1, tzinfo=timezone.utc), wait=True)
    assert set(ledger.load_routine_watermarks()) == {("handedit", "a")}
    ledger.close()
