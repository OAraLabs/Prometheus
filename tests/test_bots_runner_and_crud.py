"""Sprint 1 tests: Declarative Bots runner, routine scheduler, persisted spend ledger, and owner-only CRUD."""

from __future__ import annotations

import asyncio
import stat
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from prometheus.bots import (
    BotManifest,
    BotRegistry,
    BotRoutineScheduler,
    BotRunner,
    BotSpendLedger,
    BotTurnExecution,
    build_bot_loop_context,
    default_spend_ledger_path,
    parse_bot_manifest,
)
from prometheus.config.device_store import DeviceStore
from prometheus.config.profiles import profile_permits
from prometheus.engine import pause as _pause
from prometheus.engine.tool_context import (
    active_bot_id,
    active_bot_memory_scope,
    is_bot_run_context,
    RUN_EXTRA_CRITICAL,
    RUN_SESSION,
)
from prometheus.permissions.approval_queue import ApprovalQueue
from prometheus.permissions.checker import Grant, SecurityGate
from prometheus.web.server import create_app


_OWNER_TOKEN = "owner-bots-crud-token"


def _make_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_gate: bool = True,
) -> tuple[Any, TestClient, Path, DeviceStore, SecurityGate | None, ApprovalQueue | None]:
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")

    store = DeviceStore(data_dir / "devices.db")
    gate: SecurityGate | None = None
    queue: ApprovalQueue | None = None
    if with_gate:
        gate = SecurityGate()
        queue = ApprovalQueue(security_gate=gate)

    app = create_app(
        config={
            "web": {"api_token": _OWNER_TOKEN},
            "model": {"provider": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
        },
        device_store=store,
        approval_queue=queue,
    )
    client = TestClient(app)
    return app, client, cfg_dir / "bots", store, gate, queue


def _owner_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_OWNER_TOKEN}"}


def _base_bot_payload(bot_id: str = "triage", **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": bot_id,
        "name": "Triage Bot",
        "soul": "You triage incoming items safely.",
        "exposure": "internal",
        "memory": "isolated",
        "profile": "assistant",
        "group": "Operations",
        "tags": ["ops", "daily"],
        "allowed_tools": ["read_file", "bash"],
        "extra_critical": {
            "tools": ["http_request"],
            "commands": ["rm -rf"],
            "paths": ["/etc"],
        },
        "model": {"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
        "limits": {"spend_daily_usd": 5.0, "max_turns_per_run": 8},
        "routines": [
            {
                "id": "morning",
                "schedule": "0 9 * * *",
                "prompt": "Summarize open items.",
                "enabled": True,
            }
        ],
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# 1. CRUD happy path, atomic 0600 files, organization (group/tags)
# ---------------------------------------------------------------------------


def test_crud_create_get_list_atomic_0600_and_group_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)

    resp = client.post("/api/bots", json=_base_bot_payload("triage"), headers=_owner_headers())
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["bot"]["id"] == "triage"
    assert body["bot"]["group"] == "Operations"
    assert body["bot"]["tags"] == ["ops", "daily"]
    assert body["bot"]["soul_text"] == "You triage incoming items safely."

    # Manifest and SOUL.md written with 0600 inside <bots_dir>/<id>/
    yaml_path = bots_dir / "triage" / "bot.yaml"
    soul_path = bots_dir / "triage" / "SOUL.md"
    assert yaml_path.is_file()
    assert soul_path.is_file()
    assert stat.S_IMODE(yaml_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(soul_path.stat().st_mode) == 0o600

    # Duplicate create refused 409
    dup = client.post("/api/bots", json=_base_bot_payload("triage"), headers=_owner_headers())
    assert dup.status_code == 409
    assert dup.json()["code"] == "already_exists"

    # Roster list includes group/tags but never leaks soul or routine prompt
    listed = client.get("/api/bots", headers=_owner_headers())
    assert listed.status_code == 200
    bot_row = listed.json()["bots"][0]
    assert bot_row["group"] == "Operations"
    assert bot_row["tags"] == ["ops", "daily"]
    assert "soul" not in bot_row
    assert "soul_text" not in bot_row
    assert "prompt" not in bot_row["routines"][0]

    # Detail endpoint includes soul, soul_text, routine prompt, and recent_spend
    detail = client.get("/api/bots/triage", headers=_owner_headers())
    assert detail.status_code == 200
    d = detail.json()
    assert d["bot"]["soul_text"] == "You triage incoming items safely."
    assert d["bot"]["routines"][0]["prompt"] == "Summarize open items."
    assert d["recent_spend"] == []


# ---------------------------------------------------------------------------
# 2. Manifest validation & strict path containment (no traversal / symlinks)
# ---------------------------------------------------------------------------


def test_crud_enforces_manifest_validation_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, _bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)

    # Internet-facing cannot be read_main
    r1 = client.post(
        "/api/bots",
        json=_base_bot_payload("public-bad", exposure="internet-facing", memory="read_main"),
        headers=_owner_headers(),
    )
    assert r1.status_code == 400

    # Interactive plan refused for bots (B-5)
    r2 = client.post(
        "/api/bots",
        json=_base_bot_payload(
            "plan-bad",
            model={"backend": "glm", "plan": "coding-plan", "model": "glm-5.3"},
        ),
        headers=_owner_headers(),
    )
    assert r2.status_code == 422
    assert r2.json()["code"] == "plan_not_allowed"

    # extra_critical relaxation refused
    r3 = client.post(
        "/api/bots",
        json=_base_bot_payload("ec-bad", extra_critical={"allow": ["bash"]}),
        headers=_owner_headers(),
    )
    assert r3.status_code == 400

    # Invalid cron schedule refused
    r4 = client.post(
        "/api/bots",
        json=_base_bot_payload(
            "cron-bad",
            routines=[{"id": "bad", "schedule": "not a cron", "prompt": "hi"}],
        ),
        headers=_owner_headers(),
    )
    assert r4.status_code == 400


def test_crud_refuses_soul_and_workspace_traversal_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    outside = tmp_path / "secret.md"
    outside.write_text("TOP SECRET", encoding="utf-8")

    # Soul traversal
    r1 = client.post(
        "/api/bots",
        json=_base_bot_payload("trav-soul", soul="../secret.md"),
        headers=_owner_headers(),
    )
    assert r1.status_code == 400

    # Absolute soul outside bot folder
    r2 = client.post(
        "/api/bots",
        json=_base_bot_payload("abs-soul", soul=str(outside)),
        headers=_owner_headers(),
    )
    assert r2.status_code == 400

    # Workspace traversal
    r3 = client.post(
        "/api/bots",
        json=_base_bot_payload("trav-ws", workspace="../outside-ws"),
        headers=_owner_headers(),
    )
    assert r3.status_code == 400

    # Symlink planted inside bot folder pointing outside
    bot_dir = bots_dir / "sym-bot"
    bot_dir.mkdir(parents=True, exist_ok=True)
    (bot_dir / "SOUL.md").symlink_to(outside)
    r4 = client.post(
        "/api/bots",
        json=_base_bot_payload("sym-bot", soul="SOUL.md"),
        headers=_owner_headers(),
    )
    assert r4.status_code == 400

    # Symlinked workspace escaping bot folder
    bot_dir2 = bots_dir / "sym-ws"
    bot_dir2.mkdir(parents=True, exist_ok=True)
    outside_dir = tmp_path / "escaped-dir"
    outside_dir.mkdir()
    (bot_dir2 / "workspace").symlink_to(outside_dir)
    r5 = client.post(
        "/api/bots",
        json=_base_bot_payload("sym-ws", workspace="workspace"),
        headers=_owner_headers(),
    )
    assert r5.status_code == 400


# ---------------------------------------------------------------------------
# 3. Power-widening confirmation gate on PUT /api/bots/{id}
# ---------------------------------------------------------------------------


def test_put_requires_confirm_on_power_widening_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, _bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    assert client.post("/api/bots", json=_base_bot_payload("ops"), headers=_owner_headers()).status_code == 201

    # Organization-only & tightening edits need NO confirm
    r_org = client.put(
        "/api/bots/ops",
        json={
            "name": "Ops Renamed",
            "group": "Infra",
            "tags": ["infra", "v2"],
            "limits": {"spend_daily_usd": 3.0, "max_turns_per_run": 6},
        },
        headers=_owner_headers(),
    )
    assert r_org.status_code == 200, r_org.text
    assert r_org.json()["bot"]["name"] == "Ops Renamed"
    assert r_org.json()["bot"]["group"] == "Infra"
    assert r_org.json()["bot"]["tags"] == ["infra", "v2"]

    # Every power-widening vector returns 409 confirmation_required without confirm: true
    widening_cases: list[tuple[str, dict[str, Any]]] = [
        ("exposure", {"exposure": "internet-facing"}),
        ("memory", {"memory": "read_main"}),
        ("allowed_tools_add", {"allowed_tools": ["read_file", "bash", "write_file"]}),
        ("allowed_tools_unrestrict", {"allowed_tools": []}),
        ("extra_critical_remove", {"extra_critical": {"tools": [], "commands": ["rm -rf"], "paths": ["/etc"]}}),
        ("spend_cap", {"limits": {"spend_daily_usd": 10.0, "max_turns_per_run": 6}}),
        ("turn_cap", {"limits": {"spend_daily_usd": 3.0, "max_turns_per_run": 12}}),
        ("profile", {"profile": "coder"}),
    ]
    for label, patch in widening_cases:
        r_deny = client.put("/api/bots/ops", json=patch, headers=_owner_headers())
        assert r_deny.status_code == 409, f"{label} should require confirm: {r_deny.text}"
        assert r_deny.json()["code"] == "power_widening_requires_confirm"
        assert r_deny.json()["reasons"]

        # Truthy string "true" must NOT satisfy confirm
        r_str = client.put("/api/bots/ops", json={**patch, "confirm": "true"}, headers=_owner_headers())
        assert r_str.status_code == 409, f"{label} accepted non-bool confirm"

    # With literal confirm: true, widening succeeds
    r_ok = client.put(
        "/api/bots/ops",
        json={"memory": "read_main", "limits": {"spend_daily_usd": 9.0, "max_turns_per_run": 10}, "confirm": True},
        headers=_owner_headers(),
    )
    assert r_ok.status_code == 200, r_ok.text
    assert r_ok.json()["bot"]["memory"] == "read_main"
    assert r_ok.json()["widening_confirmed"]


# ---------------------------------------------------------------------------
# 4. DELETE revokes strictly that bot's grants & preserves data unless purge+confirm
# ---------------------------------------------------------------------------


def test_delete_revokes_only_target_bot_grants_and_guards_purge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, bots_dir, _store, gate, _queue = _make_app(tmp_path, monkeypatch)
    assert gate is not None

    assert client.post("/api/bots", json=_base_bot_payload("alpha"), headers=_owner_headers()).status_code == 201
    assert client.post("/api/bots", json=_base_bot_payload("beta"), headers=_owner_headers()).status_code == 201

    # Seed owner grant, alpha grant, and beta grant
    g_owner = Grant(kind="tool", value="bash", tool_name="bash", scope="always", bot_id=None)
    g_alpha = Grant(kind="tool", value="read_file", tool_name="read_file", scope="always", bot_id="alpha")
    g_beta = Grant(kind="tool", value="read_file", tool_name="read_file", scope="always", bot_id="beta")
    gate.add_grant(g_owner)
    gate.add_grant(g_alpha)
    gate.add_grant(g_beta)

    # Write a workspace artifact inside alpha's folder
    alpha_note = bots_dir / "alpha" / "workspace" / "note.txt"
    alpha_note.parent.mkdir(parents=True, exist_ok=True)
    alpha_note.write_text("keep me", encoding="utf-8")

    # Delete alpha without purge: revokes ONLY alpha's grant, keeps data folder
    r_del = client.delete("/api/bots/alpha", headers=_owner_headers())
    assert r_del.status_code == 200, r_del.text
    d = r_del.json()
    assert d["ok"] is True
    assert d["purged"] is False
    assert d["revoked_count"] == 1
    assert d["revoked_ids"] == [g_alpha.grant_id]
    assert not (bots_dir / "alpha" / "bot.yaml").exists()
    assert alpha_note.is_file()

    remaining_ids = {g.grant_id for g in gate.list_grants()}
    assert g_owner.grant_id in remaining_ids
    assert g_beta.grant_id in remaining_ids
    assert g_alpha.grant_id not in remaining_ids

    # Delete beta with purge: true WITHOUT confirm: true -> 409, nothing deleted
    r_p_deny = client.request(
        "DELETE",
        "/api/bots/beta",
        json={"purge": True},
        headers=_owner_headers(),
    )
    assert r_p_deny.status_code == 409
    assert r_p_deny.json()["code"] == "purge_requires_confirm"
    assert (bots_dir / "beta" / "bot.yaml").is_file()

    # Delete beta with purge: true AND confirm: true -> deletes folder + revokes ONLY beta's grant
    r_p_ok = client.request(
        "DELETE",
        "/api/bots/beta",
        json={"purge": True, "confirm": True},
        headers=_owner_headers(),
    )
    assert r_p_ok.status_code == 200, r_p_ok.text
    assert r_p_ok.json()["purged"] is True
    assert not (bots_dir / "beta").exists()
    remaining_ids2 = {g.grant_id for g in gate.list_grants()}
    assert remaining_ids2 == {g_owner.grant_id}


# ---------------------------------------------------------------------------
# 5. Persisted Spend Ledger survives restarts and enforces caps from real usage
# ---------------------------------------------------------------------------


def test_spend_ledger_persists_across_restart_and_blocks_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client, _bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    assert (
        client.post(
            "/api/bots",
            json=_base_bot_payload("budgetbot", limits={"spend_daily_usd": 0.05, "max_turns_per_run": 4}),
            headers=_owner_headers(),
        ).status_code
        == 201
    )

    db_path = default_spend_ledger_path()
    # Bare read creates nothing on disk
    fresh_empty = BotSpendLedger(db_path=db_path)
    assert fresh_empty.spent_today("budgetbot") == 0.0
    assert not db_path.exists()

    # Run once with real token counts on claude-sonnet-4-6 ($3/1M in, $15/1M out):
    # 10,000 in ($0.03) + 2,000 out ($0.03) = $0.06 > $0.05 daily cap.
    async def _stub_executor(
        manifest: BotManifest, session_id: str, prompt: str, max_turns: int, soul_text: str
    ) -> BotTurnExecution:
        return BotTurnExecution(
            reply="done",
            model="claude-sonnet-4-6",
            input_tokens=10_000,
            output_tokens=2_000,
            provider="anthropic",
            plan="api",
            billing_mode="api",
        )

    # First run succeeds and records $0.06 into the SQLite ledger
    from prometheus.bots import BotRegistry, BotRunner

    reg = BotRegistry(bots_dir=tmp_path / "config" / "bots")
    reg.reload()
    ledger1 = BotSpendLedger(db_path=db_path)
    app.state.bot_spend_ledger = ledger1
    app.state.bot_runner = BotRunner(
        registry=reg,
        spend_ledger=ledger1,
        config_provider=lambda: {"model": {"provider": "anthropic", "plan": "api"}},
        turn_executor=_stub_executor,
    )

    r1 = client.post("/api/bots/budgetbot/run", json={"prompt": "go"}, headers=_owner_headers())
    assert r1.status_code == 200, r1.text
    assert r1.json()["cost_usd"] == pytest.approx(0.06, abs=1e-5)
    assert db_path.is_file()
    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
    ledger1.close()

    # Simulate full daemon restart: brand-new BotSpendLedger + BotRunner pointing at same db_path
    ledger2 = BotSpendLedger(db_path=db_path)
    assert ledger2.spent_today("budgetbot") == pytest.approx(0.06, abs=1e-5)
    entries = ledger2.recent_entries("budgetbot")
    assert len(entries) == 1
    assert entries[0]["provider"] == "anthropic"
    assert entries[0]["plan"] == "api"
    assert entries[0]["input_tokens"] == 10_000
    assert entries[0]["output_tokens"] == 2_000

    app.state.bot_spend_ledger = ledger2
    app.state.bot_runner = BotRunner(
        registry=reg,
        spend_ledger=ledger2,
        config_provider=lambda: {"model": {"provider": "anthropic", "plan": "api"}},
        turn_executor=_stub_executor,
    )
    r2 = client.post("/api/bots/budgetbot/run", json={"prompt": "go again"}, headers=_owner_headers())
    assert r2.status_code == 402, r2.text
    assert r2.json()["error"] == "budget_exceeded"
    ledger2.close()


# ---------------------------------------------------------------------------
# 6. Runner guard, profile/allowed_tools, approval bot_id, owner chat, scheduler, Pause
# ---------------------------------------------------------------------------


def test_manual_run_executes_under_bot_run_guard_and_labels_approvals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client, bots_dir, _store, _gate, queue = _make_app(tmp_path, monkeypatch)
    assert queue is not None
    assert client.post("/api/bots", json=_base_bot_payload("inspector"), headers=_owner_headers()).status_code == 201

    observed: dict[str, Any] = {}

    async def _inspect_executor(
        manifest: BotManifest, session_id: str, prompt: str, max_turns: int, soul_text: str
    ) -> BotTurnExecution:
        observed["bot_id"] = active_bot_id()
        observed["is_bot"] = is_bot_run_context()
        observed["session_id"] = RUN_SESSION.get()
        observed["max_turns"] = max_turns
        observed["extra_critical"] = RUN_EXTRA_CRITICAL.get()
        observed["memory_scope"] = active_bot_memory_scope()
        # Simulate a pending approval raised during this bot run
        from prometheus.permissions.approval_queue import PendingAction

        action = PendingAction(
            request_id="req-bot-1",
            tool_name="bash",
            description="needs owner",
            session_id=session_id,
            bot_id=active_bot_id(),
            grant_command="echo hi",
        )
        queue.pending[action.request_id] = action
        observed["approval_id"] = action.request_id
        return BotTurnExecution(reply="inspected", model="claude-sonnet-4-6")

    reg = BotRegistry(bots_dir=bots_dir)
    reg.reload()
    ledger = BotSpendLedger(db_path=default_spend_ledger_path())
    app.state.bot_spend_ledger = ledger
    app.state.bot_runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        config_provider=lambda: {"model": {"provider": "anthropic", "plan": "api"}},
        turn_executor=_inspect_executor,
    )

    # Request max_turns higher than manifest ceiling (8): must be clamped to 8
    resp = client.post(
        "/api/bots/inspector/run",
        json={"prompt": "check", "max_turns": 50},
        headers=_owner_headers(),
    )
    assert resp.status_code == 200, resp.text
    assert observed["bot_id"] == "inspector"
    assert observed["is_bot"] is True
    assert observed["session_id"] == "bot:inspector:main"
    assert observed["max_turns"] == 8
    assert observed["extra_critical"] is not None
    assert observed["memory_scope"] is not None
    assert observed["memory_scope"].bot_id == "inspector"

    # Approvals endpoint labels the pending bot approval with bot_id (NEEDS YOU)
    approvals = client.get("/api/approvals", headers=_owner_headers())
    assert approvals.status_code == 200
    items = approvals.json()
    bot_item = next(p for p in items if p["request_id"] == observed["approval_id"])
    assert bot_item["bot_id"] == "inspector"
    assert bot_item["session_id"] == "bot:inspector:main"

    # Non-bot approval omits bot_id
    from prometheus.permissions.approval_queue import PendingAction

    owner_action = PendingAction(
        request_id="req-owner-1",
        tool_name="bash",
        description="owner check",
        session_id="web:main",
    )
    queue.pending[owner_action.request_id] = owner_action
    approvals2 = client.get("/api/approvals", headers=_owner_headers()).json()
    owner_item = next(p for p in approvals2 if p["request_id"] == owner_action.request_id)
    assert "bot_id" not in owner_item


def test_build_bot_loop_context_enforces_allowed_tools_and_forbids_cron_and_spawn(
    tmp_path: Path,
) -> None:
    from prometheus.engine.agent_loop import LoopContext

    manifest = parse_bot_manifest(
        _base_bot_payload(
            "narrow",
            profile="assistant",
            workspace=str(tmp_path / "narrow-ws"),
            allowed_tools=["read_file", "cron_list", "cron_create", "sessions_spawn"],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    base_ctx = LoopContext(
        provider=SimpleNamespace(),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner prompt",
        max_tokens=1024,
        cwd=tmp_path,
    )
    bot_ctx = build_bot_loop_context(
        base_ctx,
        manifest,
        session_id="bot:narrow:main",
        effective_max_turns=5,
        soul_text="Narrow persona",
    )
    assert bot_ctx.cwd == manifest.workspace
    assert bot_ctx.max_turns == 5
    assert bot_ctx.acting_agent == "bot:narrow"
    profile = bot_ctx.profile_resolver("bot:narrow:main")
    assert profile.held is True
    assert profile.bot_owned is True
    assert profile_permits(profile, "read_file") is True
    # Forbidden tools excluded even if listed in allowed_tools or profile
    assert profile_permits(profile, "cron_list") is False
    assert profile_permits(profile, "cron_create") is False
    assert profile_permits(profile, "cron_delete") is False
    assert profile_permits(profile, "sessions_spawn") is False
    # Tool outside allowed_tools is refused
    assert profile_permits(profile, "bash") is False


@pytest.mark.asyncio
async def test_pause_everything_cancels_active_bot_and_holds_routine_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    pause_state = _pause.PauseState(path=tmp_path / "data" / "pause.json")
    _pause.install(pause_state)
    try:
        from prometheus.bots import create_bot

        bots_dir = tmp_path / "config" / "bots"
        create_bot(
            bots_dir,
            _base_bot_payload(
                "schedbot",
                routines=[{"id": "every-min", "schedule": "* * * * *", "prompt": "tick", "enabled": True}],
            ),
            env={"ANTHROPIC_API_KEY": "sk-test"},
        )
        reg = BotRegistry(bots_dir=bots_dir, env={"ANTHROPIC_API_KEY": "sk-test"})
        reg.reload()
        ledger = BotSpendLedger(db_path=tmp_path / "data" / "spend.db")

        started = asyncio.Event()
        cancelled = asyncio.Event()
        routine_calls: list[tuple[str, str]] = []

        async def _slow_executor(
            manifest: BotManifest, session_id: str, prompt: str, max_turns: int, soul_text: str
        ) -> BotTurnExecution:
            if prompt == "hang":
                started.set()
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
            routine_calls.append((session_id, prompt))
            return BotTurnExecution(reply="ok", model="claude-sonnet-4-6")

        runner = BotRunner(
            registry=reg,
            spend_ledger=ledger,
            env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
            turn_executor=_slow_executor,
        )
        scheduler = BotRoutineScheduler(runner)

        # 1. Active bot turn is cancelled when Pause Everything engages
        from prometheus.web.pause_routes import pause_everything

        fake_app = SimpleNamespace(state=SimpleNamespace(pause_state=pause_state))
        task = asyncio.create_task(runner.run_turn("schedbot", "hang"))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        await pause_everything(fake_app, by="owner", reason="test")
        with pytest.raises((asyncio.CancelledError, _pause.Paused)):
            await asyncio.wait_for(task, timeout=2.0)
        assert cancelled.is_set()

        # 2. Routine scheduler holds schedule while paused and does NOT replay on resume
        t0 = datetime(2026, 6, 1, 10, 0, 10, tzinfo=timezone.utc)
        t1 = datetime(2026, 6, 1, 10, 1, 10, tzinfo=timezone.utc)
        t2 = datetime(2026, 6, 1, 10, 2, 10, tzinfo=timezone.utc)
        t3 = datetime(2026, 6, 1, 10, 3, 10, tzinfo=timezone.utc)

        await scheduler.tick(now=t0, seed_only=True)
        # While paused at t1: dispatches nothing, advances watermark
        d_paused = await scheduler.tick(now=t1)
        assert d_paused == []
        assert routine_calls == []

        # Resume at t1+5s: does NOT replay t1
        pause_state.resume(by="owner")
        d_after_resume = await scheduler.tick(now=datetime(2026, 6, 1, 10, 1, 15, tzinfo=timezone.utc))
        assert d_after_resume == []
        assert routine_calls == []

        # Next natural minute (t2): dispatches once stamped as bot:schedbot:routine-every-min
        d_next = await scheduler.tick(now=t2)
        assert len(d_next) == 1
        assert d_next[0]["status"] == "completed"
        assert routine_calls == [("bot:schedbot:routine-every-min", "tick")]

        # Same minute does not double-fire
        d_same = await scheduler.tick(now=datetime(2026, 6, 1, 10, 2, 45, tzinfo=timezone.utc))
        assert d_same == []

        # Disable bot -> t3 does not dispatch
        from prometheus.bots import set_bot_enabled

        set_bot_enabled(bots_dir, "schedbot", enabled=False, env={"ANTHROPIC_API_KEY": "sk-test"})
        d_disabled = await scheduler.tick(now=t3)
        assert d_disabled == []
        ledger.close()
    finally:
        _pause.install(None)


@pytest.mark.asyncio
async def test_owner_chat_on_bot_session_routes_through_bot_run_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prometheus.bots import create_bot
    from prometheus.web.bots_routes import attach_bridge
    from prometheus.web.ws_server import WebSocketBridge

    app, _client, bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    create_bot(
        bots_dir,
        _base_bot_payload("chatty", limits={"spend_daily_usd": 5.0, "max_turns_per_run": 6}),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )

    from prometheus.engine.agent_loop import LoopContext

    base_ctx = LoopContext(
        provider=SimpleNamespace(),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner prompt",
        max_tokens=1024,
        cwd=tmp_path,
    )
    bridge = WebSocketBridge(loop_context=base_ctx)
    attach_bridge(app, bridge)
    assert bridge.bot_session_runner is not None

    observed: dict[str, Any] = {}

    async def _fake_locked(
        session_id: str, session: Any, *, override_context: Any = None, **kwargs: Any
    ) -> tuple[str, Any]:
        observed["bot_id"] = active_bot_id()
        observed["is_bot"] = is_bot_run_context()
        observed["session_id"] = RUN_SESSION.get()
        observed["memory_scope"] = active_bot_memory_scope()
        observed["override_cwd"] = getattr(override_context, "cwd", None)
        observed["override_max_turns"] = getattr(override_context, "max_turns", None)
        return "bot reply", SimpleNamespace(input_tokens=1000, output_tokens=500)

    bridge._run_agent_locked = _fake_locked  # type: ignore[method-assign]
    reply, _usage = await bridge._run_agent("bot:chatty:main", SimpleNamespace(), operator=True)
    assert reply == "bot reply"
    assert observed["bot_id"] == "chatty"
    assert observed["is_bot"] is True
    assert observed["session_id"] == "bot:chatty:main"
    assert observed["memory_scope"] is not None
    assert observed["memory_scope"].bot_id == "chatty"
    assert observed["override_max_turns"] == 6
    assert observed["override_cwd"] == (bots_dir / "chatty" / "workspace").resolve()
    # Usage was recorded in persisted spend ledger
    assert app.state.bot_spend_ledger.spent_today("chatty") > 0.0

    # Scoped device calling _run_agent directly on a bot session is refused
    broadcasts: list[dict[str, Any]] = []

    async def _capture(frame: dict[str, Any]) -> None:
        broadcasts.append(frame)

    bridge.broadcast = _capture  # type: ignore[method-assign]
    with pytest.raises(PermissionError):
        await bridge._run_agent("bot:chatty:main", SimpleNamespace(), operator=False, raise_on_error=True)


# ---------------------------------------------------------------------------
# 7. Access control: scoped phone, computer-use device, and D22 pillar refused 403
# ---------------------------------------------------------------------------


def test_all_bot_routes_and_bot_chat_refused_to_scoped_and_pillar_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, _bots_dir, store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    assert client.post("/api/bots", json=_base_bot_payload("guarded"), headers=_owner_headers()).status_code == 201

    rec_phone = store.mint("Phone", "ios")
    phone_tok = rec_phone["token"]
    rec_cu = store.mint("Phone CU", "ios")
    cu_tok = rec_cu["token"]
    store.set_computer(rec_cu["id"], True, by="owner")
    rec_pillar = store.mint("Blackboard Pillar", "pillar:blackboard")
    pillar_tok = rec_pillar["token"]

    routes = [
        ("GET", "/api/bots", None),
        ("POST", "/api/bots", _base_bot_payload("other")),
        ("POST", "/api/bots/reload", None),
        ("GET", "/api/bots/guarded", None),
        ("PUT", "/api/bots/guarded", {"name": "hacked"}),
        ("DELETE", "/api/bots/guarded", None),
        ("POST", "/api/bots/guarded/enable", None),
        ("POST", "/api/bots/guarded/disable", None),
        ("POST", "/api/bots/guarded/run", {"prompt": "hi"}),
        ("DELETE", "/api/bots/guarded/grants", None),
    ]

    for label, tok in (("scoped", phone_tok), ("computer_use", cu_tok), ("pillar", pillar_tok)):
        hdrs = {"Authorization": f"Bearer {tok}"}
        for method, path, body in routes:
            resp = client.request(method, path, json=body, headers=hdrs)
            assert resp.status_code == 403, f"{label} was NOT refused 403 on {method} {path}: {resp.status_code}"

        # Scoped devices also refused 403 on bot:* sessions via /api/chat/send and /api/chat
        r_send = client.post(
            "/api/chat/send",
            json={"session_id": "bot:guarded:main", "message": "hello"},
            headers=hdrs,
        )
        assert r_send.status_code == 403, f"{label} was NOT refused 403 on /api/chat/send bot session"

        r_chat = client.post(
            "/api/chat",
            json={"session_id": "bot:guarded:main", "content": "hello"},
            headers=hdrs,
        )
        assert r_chat.status_code == 403, f"{label} was NOT refused 403 on /api/chat bot session"


def test_enable_disable_and_pause_423_on_run_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, _bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    assert client.post("/api/bots", json=_base_bot_payload("toggle"), headers=_owner_headers()).status_code == 201

    r_dis = client.post("/api/bots/toggle/disable", headers=_owner_headers())
    assert r_dis.status_code == 200
    assert r_dis.json()["bot"]["enabled"] is False

    r_run_dis = client.post("/api/bots/toggle/run", json={"prompt": "hi"}, headers=_owner_headers())
    assert r_run_dis.status_code == 400

    r_en = client.post("/api/bots/toggle/enable", headers=_owner_headers())
    assert r_en.status_code == 200
    assert r_en.json()["bot"]["enabled"] is True

    pause_state = _pause.PauseState(path=tmp_path / "data" / "pause.json")
    _pause.install(pause_state)
    try:
        pause_state.pause(by="owner", reason="check")
        r_paused = client.post("/api/bots/toggle/run", json={"prompt": "hi"}, headers=_owner_headers())
        assert r_paused.status_code == 423
        assert r_paused.json()["error"] == "paused"
    finally:
        _pause.install(None)


# ---------------------------------------------------------------------------
# 8. R1 Security Hardening Regressions (B-1 through B-6, NB-1 through NB-6)
# ---------------------------------------------------------------------------


def test_r1_b1_workspace_cannot_equal_bot_root_or_contain_soul_and_no_ghost_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)

    # workspace == "." (equals bot_dir -> would put bot.yaml inside writable workspace)
    r_dot = client.post(
        "/api/bots",
        json=_base_bot_payload("selfmod", workspace="."),
        headers=_owner_headers(),
    )
    assert r_dot.status_code == 400
    assert not (bots_dir / "selfmod").exists()  # NB-5: no ghost dir on validation failure

    # workspace == absolute <bots_dir>/<id>
    r_abs = client.post(
        "/api/bots",
        json=_base_bot_payload("selfmod2", workspace=str(bots_dir / "selfmod2")),
        headers=_owner_headers(),
    )
    assert r_abs.status_code == 400
    assert not (bots_dir / "selfmod2").exists()

    # soul inside writable workspace refused
    r_soul_in_ws = client.post(
        "/api/bots",
        json=_base_bot_payload("soulws", soul="workspace/SOUL.md"),
        headers=_owner_headers(),
    )
    assert r_soul_in_ws.status_code == 400
    assert not (bots_dir / "soulws").exists()

    # Single-line prose containing "/" (Nit #1) succeeds cleanly
    r_cicd = client.post(
        "/api/bots",
        json=_base_bot_payload("cicd", soul="You are a CI/CD assistant."),
        headers=_owner_headers(),
    )
    assert r_cicd.status_code == 201, r_cicd.text
    assert r_cicd.json()["bot"]["soul_text"] == "You are a CI/CD assistant."


def test_r1_b2_bot_context_clears_router_fallback_caps_cloud_and_checks_provider_b5(
    tmp_path: Path,
) -> None:
    from prometheus.bots.manifest import BotPlanNotAllowedError
    from prometheus.engine.agent_loop import LoopContext

    manifest = parse_bot_manifest(
        _base_bot_payload("routed", workspace=str(tmp_path / "ws"), limits={"spend_daily_usd": 5.0, "max_turns_per_run": 4}),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    safe_ctx = LoopContext(
        provider=SimpleNamespace(base_url="https://api.anthropic.com"),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner prompt",
        max_tokens=1024,
        cwd=tmp_path,
        max_tool_iterations=25,
        max_tool_iterations_cloud=50,
        model_router=object(),
        fallback=object(),
    )
    bot_ctx = build_bot_loop_context(
        safe_ctx,
        manifest,
        session_id="bot:routed:main",
        effective_max_turns=4,
        soul_text="Custom Bot Soul",
    )
    assert bot_ctx.model_router is None
    assert bot_ctx.fallback is None
    assert bot_ctx.max_tool_iterations == 4
    assert bot_ctx.max_tool_iterations_cloud == 4
    assert "Custom Bot Soul" in bot_ctx.system_prompt

    # Interactive-only daemon provider endpoint must be refused (B-2 / B-5)
    bad_ctx = LoopContext(
        provider=SimpleNamespace(base_url="https://api.z.ai/api/coding/paas/v4"),  # type: ignore[arg-type]
        model="glm-5.3",
        system_prompt="owner prompt",
        max_tokens=1024,
        cwd=tmp_path,
    )
    with pytest.raises(BotPlanNotAllowedError):
        build_bot_loop_context(
            bad_ctx,
            manifest,
            session_id="bot:routed:main",
            effective_max_turns=4,
            soul_text="Custom Bot Soul",
        )


def test_r1_b3_scoped_device_cannot_mint_bot_session_via_post_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prometheus.web.session_scope import Scope, SessionAccess

    _app, client, _bots_dir, store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    phone = store.mint("ScopedPhone", "ios")
    hdrs = {"Authorization": f"Bearer {phone['token']}"}

    r_bot = client.post("/api/sessions", json={"gateway": "bot"}, headers=hdrs)
    assert r_bot.status_code == 403
    assert r_bot.json()["error"] == "operator_only"

    r_tg = client.post("/api/sessions", json={"gateway": "telegram"}, headers=hdrs)
    assert r_tg.status_code == 403

    # Direct SessionAccess.mint also refuses reserved daemon gateways for scoped devices
    access = SessionAccess(lambda: store, lambda _sid: False)
    assert access.mint(Scope(phone["id"]), "bot:fake-uuid") is False

    # Owner CAN still mint ordinary sessions
    r_owner = client.post("/api/sessions", json={"gateway": "desktop"}, headers=_owner_headers())
    assert r_owner.status_code == 200


@pytest.mark.asyncio
async def test_r1_b4_b5_concurrent_cap_serialization_unpriced_model_and_scheduler_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prometheus.bots import BotBudgetExceededError, create_bot
    from prometheus.permissions.checker import _ALWAYS_WRITE_DENIED_PATHS
    from prometheus.permissions.confinement import DATA_TRUSTED_FILES

    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    # Spend ledger protected in confinement & checker trusted-state lists
    assert "bot_spend_ledger.db" in DATA_TRUSTED_FILES
    assert any("bot_spend_ledger.db" in p for p in _ALWAYS_WRITE_DENIED_PATHS)

    # Unpriced cloud model bills non-zero conservative fallback rather than $0.00
    ledger = BotSpendLedger(db_path=tmp_path / "data" / "bot_spend_ledger.db")
    cost = ledger.record_usage_row(
        "unpriced",
        model="vendor/brand-new-cloud-model",
        input_tokens=100_000,
        output_tokens=10_000,
        provider="openrouter",
        plan="api",
    )
    assert cost > 0.0
    assert stat.S_IMODE((tmp_path / "data" / "bot_spend_ledger.db").stat().st_mode) == 0o600

    # Concurrent turns for same bot serialize on per-bot lock -> second sees cap exceeded
    bots_dir = tmp_path / "config" / "bots"
    create_bot(
        bots_dir,
        _base_bot_payload("racebot", limits={"spend_daily_usd": 0.05, "max_turns_per_run": 4}),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    create_bot(
        bots_dir,
        _base_bot_payload(
            "bot-a",
            routines=[{"id": "r1", "schedule": "* * * * *", "prompt": "slow-a", "enabled": True}],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    create_bot(
        bots_dir,
        _base_bot_payload(
            "bot-b",
            routines=[{"id": "r1", "schedule": "* * * * *", "prompt": "fast-b", "enabled": True}],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    reg = BotRegistry(bots_dir=bots_dir, env={"ANTHROPIC_API_KEY": "sk-test"})
    reg.reload()

    a_started = asyncio.Event()

    async def _exec(
        manifest: BotManifest, session_id: str, prompt: str, max_turns: int, soul_text: str
    ) -> BotTurnExecution:
        if manifest.id == "racebot":
            await asyncio.sleep(0.05)
            return BotTurnExecution(
                reply="spent",
                model="claude-sonnet-4-6",
                input_tokens=10_000,
                output_tokens=2_000,
                provider="anthropic",
                plan="api",
                billing_mode="api",
            )
        if manifest.id == "bot-a":
            a_started.set()
            await asyncio.sleep(30)
        return BotTurnExecution(reply="b-ok", model="claude-sonnet-4-6")

    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
        turn_executor=_exec,
    )
    res1, res2 = await asyncio.gather(
        runner.run_turn("racebot", "p1"),
        runner.run_turn("racebot", "p2"),
        return_exceptions=True,
    )
    outcomes = [res1, res2]
    assert sum(1 for o in outcomes if isinstance(o, BotBudgetExceededError)) == 1
    assert sum(1 for o in outcomes if not isinstance(o, Exception)) == 1

    # B-5: Cancelling bot-a mid-routine does NOT kill BotRoutineScheduler or stop bot-b
    sched = BotRoutineScheduler(runner)
    t0 = datetime(2026, 6, 1, 12, 0, 10, tzinfo=timezone.utc)
    t1 = datetime(2026, 6, 1, 12, 1, 10, tzinfo=timezone.utc)
    await sched.tick(now=t0, seed_only=True)

    tick_task = asyncio.create_task(sched.tick(now=t1))
    await asyncio.wait_for(a_started.wait(), timeout=2.0)
    assert runner.cancel_bot("bot-a") == 1
    entries = await asyncio.wait_for(tick_task, timeout=2.0)
    by_bot = {e["bot_id"]: e["status"] for e in entries}
    assert by_bot["bot-a"] == "cancelled"
    assert by_bot["bot-b"] == "completed"
    ledger.close()


def test_r1_b6_and_nb4_widening_covers_model_deployment_soul_routines_and_strict_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app, client, _bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    assert client.post("/api/bots", json=_base_bot_payload("widen"), headers=_owner_headers()).status_code == 201

    for label, patch in (
        ("deployment", {"deployment": "heavy"}),
        ("model", {"model": {"backend": "anthropic", "plan": "api", "model": "claude-opus-4-6"}}),
        ("soul_text", {"soul_text": "Completely new instructions."}),
        (
            "add_routine",
            {
                "routines": [
                    {"id": "morning", "schedule": "0 9 * * *", "prompt": "Summarize open items.", "enabled": True},
                    {"id": "nightly", "schedule": "0 2 * * *", "prompt": "New routine", "enabled": True},
                ]
            },
        ),
        (
            "edit_routine",
            {
                "routines": [
                    {"id": "morning", "schedule": "* * * * *", "prompt": "Changed prompt", "enabled": True},
                ]
            },
        ),
    ):
        r = client.put("/api/bots/widen", json=patch, headers=_owner_headers())
        assert r.status_code == 409, f"{label} should require confirm: {r.text}"
        assert r.json()["code"] == "power_widening_requires_confirm"

    # Disabling a routine is tightening and needs NO confirm
    r_tight = client.put(
        "/api/bots/widen",
        json={
            "routines": [
                {"id": "morning", "schedule": "0 9 * * *", "prompt": "Summarize open items.", "enabled": False}
            ]
        },
        headers=_owner_headers(),
    )
    assert r_tight.status_code == 200, r_tight.text

    # NB-4: query string confirm/purge flags are rejected outright (400 strict query); JSON body only
    r_mix = client.request(
        "DELETE",
        "/api/bots/widen?confirm=true",
        json={"purge": True},
        headers=_owner_headers(),
    )
    assert r_mix.status_code == 400

    r_yes = client.delete("/api/bots/widen?purge=true&confirm=yes", headers=_owner_headers())
    assert r_yes.status_code == 400

    r_str_confirm = client.request(
        "DELETE",
        "/api/bots/widen",
        json={"purge": True, "confirm": "true"},
        headers=_owner_headers(),
    )
    assert r_str_confirm.status_code == 400


@pytest.mark.asyncio
async def test_r1_nb1_nb2_nb6_bot_slash_refused_refs_refused_and_short_pause_no_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prometheus.bots import create_bot
    from prometheus.web.ws_server import WebSocketBridge

    _app, client, bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    create_bot(
        bots_dir,
        _base_bot_payload(
            "shortpause",
            routines=[{"id": "min", "schedule": "* * * * *", "prompt": "go", "enabled": True}],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )

    # NB-1: slash commands on bot:* refused in WS _handle_send_message
    bridge = WebSocketBridge()
    frames: list[dict[str, Any]] = []

    async def _cap(frame: dict[str, Any]) -> None:
        frames.append(frame)

    bridge.broadcast = _cap  # type: ignore[method-assign]
    await bridge._handle_send_message("  bot:shortpause:main  ", "/status", operator=True)
    assert any(f.get("payload", {}).get("kind") == "bot_slash_refused" for f in frames)

    # NB-6: @-references refused on bot:* in POST /api/chat/send
    r_ref = client.post(
        "/api/chat/send",
        json={
            "session_id": "bot:shortpause:main",
            "message": "check file",
            "references": [{"type": "file", "target": "README.md"}],
        },
        headers=_owner_headers(),
    )
    assert r_ref.status_code in (400, 503)  # 400 when bridge wired, or before bridge if refused

    # NB-2: Short pause that begins & ends between two scheduler ticks does NOT replay missed tick
    pause_state = _pause.PauseState(path=tmp_path / "data" / "pause.json")
    _pause.install(pause_state)
    try:
        reg = BotRegistry(bots_dir=bots_dir, env={"ANTHROPIC_API_KEY": "sk-test"})
        reg.reload()
        ledger = BotSpendLedger(db_path=tmp_path / "data" / "sp2.db")
        calls: list[str] = []

        async def _ok_exec(*_a: Any) -> BotTurnExecution:
            calls.append("ran")
            return BotTurnExecution(reply="ok", model="claude-sonnet-4-6")

        runner = BotRunner(
            registry=reg,
            spend_ledger=ledger,
            env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
            turn_executor=_ok_exec,
        )
        sched = BotRoutineScheduler(runner)
        # Seed at now - 90s, pause and resume, then tick AFTER resume -> missed slot <= resumed_at is skipped
        t_seed = datetime.fromtimestamp(datetime.now(timezone.utc).timestamp() - 90, tz=timezone.utc)
        await sched.tick(now=t_seed, seed_only=True)
        pause_state.pause(by="owner", reason="brief")
        pause_state.resume(by="owner")
        dispatched = await sched.tick(now=datetime.now(timezone.utc))
        assert dispatched == []
        assert calls == []
        ledger.close()
    finally:
        _pause.install(None)
