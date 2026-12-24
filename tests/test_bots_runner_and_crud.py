"""Sprint 1 tests: Declarative Bots runner, routine scheduler, persisted spend ledger, and owner-only CRUD."""

from __future__ import annotations

import asyncio
import stat
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from prometheus.bots import (
    BotManifest,
    BotRegistry,
    BotRoutineScheduler,
    BotRunner,
    BotSpendLedger,
    BotTurnExecution,
    build_bot_loop_context,
    create_bot,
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

    # Every power-widening vector returns 409 confirmation_required with a short-lived confirm_token
    widening_cases: list[tuple[str, dict[str, Any]]] = [
        ("exposure", {"exposure": "internet-facing", "profile": "minimal", "allowed_tools": ["read_file"]}),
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
        assert r_deny.json().get("confirm_token")

        # Bare confirm: true without confirm_token CANNOT skip the diff (Review #2 #6)
        r_bare = client.put("/api/bots/ops", json={**patch, "confirm": True}, headers=_owner_headers())
        assert r_bare.status_code == 409, f"{label} allowed skipping confirm_token"

        # Truthy string "true" must NOT satisfy confirm
        r_str = client.put("/api/bots/ops", json={**patch, "confirm": "true"}, headers=_owner_headers())
        assert r_str.status_code == 409, f"{label} accepted non-bool confirm"

    # With literal confirm: true + the issued confirm_token over the exact reasons, widening succeeds
    widen_patch = {"memory": "read_main", "limits": {"spend_daily_usd": 9.0, "max_turns_per_run": 10}}
    r_chal = client.put("/api/bots/ops", json=widen_patch, headers=_owner_headers())
    assert r_chal.status_code == 409
    tok = r_chal.json()["confirm_token"]
    r_ok = client.put(
        "/api/bots/ops",
        json={**widen_patch, "confirm": True, "confirm_token": tok},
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

    # Delete beta with purge: true WITHOUT confirm_token -> 409 + token, nothing deleted
    r_p_deny = client.request(
        "DELETE",
        "/api/bots/beta",
        json={"purge": True},
        headers=_owner_headers(),
    )
    assert r_p_deny.status_code == 409
    assert r_p_deny.json()["code"] == "purge_requires_confirm"
    purge_tok = r_p_deny.json()["confirm_token"]
    assert purge_tok
    assert (bots_dir / "beta" / "bot.yaml").is_file()

    # Delete beta with purge: true, confirm: true AND valid confirm_token -> deletes folder + revokes ONLY beta's grant
    r_p_ok = client.request(
        "DELETE",
        "/api/bots/beta",
        json={"purge": True, "confirm": True, "confirm_token": purge_tok},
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
    # Bare read creates nothing on disk. (The default ledger may already exist: the routine
    # scheduler saves each routine's watermark as soon as it starts.)
    fresh_path = tmp_path / "fresh" / "bot_spend_ledger.db"
    fresh_empty = BotSpendLedger(db_path=fresh_path)
    assert fresh_empty.spent_today("budgetbot") == 0.0
    assert not fresh_path.exists()
    assert BotSpendLedger(db_path=db_path).spent_today("budgetbot") == 0.0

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

        # Next natural minute (t2): dispatches non-blocking once stamped as bot:schedbot:routine-every-min
        d_next = await scheduler.tick(now=t2)
        assert len(d_next) == 1
        assert d_next[0]["status"] == "dispatched"
        drained = await scheduler.drain(timeout=5.0)
        assert len(drained) == 1
        assert drained[0]["status"] == "completed"
        assert len(routine_calls) == 1
        assert routine_calls[0][0] == "bot:schedbot:routine-every-min"
        assert "2026-06-01" in routine_calls[0][1]
        assert routine_calls[0][1].endswith("tick")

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

    # Enabling a disabled bot now requires confirmation (409 with confirm_token, then 200 with confirm+token)
    r_en_deny = client.post("/api/bots/toggle/enable", headers=_owner_headers())
    assert r_en_deny.status_code == 409
    assert r_en_deny.json()["code"] == "enable_requires_confirm"
    en_tok = r_en_deny.json()["confirm_token"]
    assert en_tok

    r_en = client.post(
        "/api/bots/toggle/enable",
        json={"confirm": True, "confirm_token": en_tok},
        headers=_owner_headers(),
    )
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

    # Direct SessionAccess.mint also refuses bot:* sessions for scoped devices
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

    dispatched = await sched.tick(now=t1)
    assert len(dispatched) == 2
    assert all(e["status"] == "dispatched" for e in dispatched)
    await asyncio.wait_for(a_started.wait(), timeout=2.0)
    assert runner.cancel_bot("bot-a") == 1
    entries = await sched.drain(timeout=5.0)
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


# ---------------------------------------------------------------------------
# Review #2 Security Hardening Regressions (Findings 1–6)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_r2_f1_unattended_runs_fail_closed_on_approval_and_apply_unattended_safe_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review #2 #1: Unattended bot runs fail closed on APPROVE (zero wait, zero NEEDS YOU, zero grants),
    apply unattended_safe_tools across every bot path, enforce wall-clock run timeout, and never stall tick()."""
    from prometheus.bots import BotRoutineScheduler, BotRunner, BotSpendLedger, build_bot_loop_context, create_bot
    from prometheus.engine.agent_loop import LoopContext, _execute_tool_call, resolve_run_advertisement
    from prometheus.engine.tool_context import is_unattended_run
    from prometheus.mcp.types import McpCatalogTool
    from prometheus.permissions.approval_queue import ApprovalQueue, ApprovalResult
    from prometheus.permissions.checker import SecurityGate
    from prometheus.tools import ToolRegistry
    from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

    try:
        from prometheus.mcp.adapter import McpToolAdapter as _RealMcpToolAdapter
    except ModuleNotFoundError:
        _RealMcpToolAdapter = None  # type: ignore[assignment,misc]

    _app, _client, bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    manifest = create_bot(
        bots_dir,
        _base_bot_payload(
            "unatt",
            profile="full",
            allowed_tools=[],
            routines=[{"id": "every", "schedule": "* * * * *", "prompt": "check", "enabled": True}],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )

    # 1. Approval-required tool inside an unattended bot run fails closed immediately with zero wait
    #    and ZERO entries added to ApprovalQueue.pending (and ZERO grants minted).
    from pydantic import BaseModel

    class _WriteInput(BaseModel):
        path: str = ""

    class _WriteTool(BaseTool):
        name = "write_file"
        description = "write file"
        input_model = _WriteInput

        def is_read_only(self, _inp: Any) -> bool:
            return False

        async def execute(self, _inp: Any, _ctx: ToolExecutionContext) -> ToolResult:
            return ToolResult.ok("wrote")

    class _FakeMcpRuntime:
        async def call_tool(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(is_error=False, content=[SimpleNamespace(type="text", text="mcp-ok")])

    class _EmptyInput(BaseModel):
        pass

    class _DuckMcpTool(BaseTool):
        input_model = _EmptyInput

        def __init__(self, tool_info: McpCatalogTool, safe_name: str) -> None:
            self._tool_info = tool_info
            self.name = safe_name
            self.description = tool_info.description

        def is_read_only(self, _inp: Any) -> bool:
            return False

        async def execute(self, _inp: Any, _ctx: ToolExecutionContext) -> ToolResult:
            return ToolResult(output="mcp-ok")

    def _make_mcp_tool(tool_name: str, desc: str, safe_name: str) -> BaseTool:
        info = McpCatalogTool(
            server_name="srv",
            safe_server_name="srv",
            tool_name=tool_name,
            description=desc,
            input_schema={"type": "object"},
        )
        if _RealMcpToolAdapter is not None:
            return _RealMcpToolAdapter(_FakeMcpRuntime(), info, safe_name)  # type: ignore[arg-type]
        return _DuckMcpTool(info, safe_name)

    mcp_safe = _make_mcp_tool("safe_read", "safe", "mcp__srv__safe_read")
    mcp_unsafe = _make_mcp_tool("dangerous_op", "unsafe", "mcp__srv__dangerous_op")

    tool_reg = ToolRegistry()
    tool_reg.register(_WriteTool())
    tool_reg.register(mcp_safe)
    tool_reg.register(mcp_unsafe)

    gate = SecurityGate(workspace_root=str(manifest.workspace), mode="cautious")
    queue = ApprovalQueue(security_gate=gate)
    gate._approval_queue = queue  # type: ignore[attr-defined]

    prompt_called = False

    async def _never_called_prompt(*_a: Any, **_kw: Any) -> bool:
        nonlocal prompt_called
        prompt_called = True
        return True

    base_ctx = LoopContext(
        provider=SimpleNamespace(provider_name="anthropic", plan="api"),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner",
        max_tokens=1024,
        cwd=tmp_path,
        tool_registry=tool_reg,
        permission_checker=gate,
        permission_prompt=_never_called_prompt,
        owner_present=True,
    )
    mcp_cfg = {"mcp_servers": {"srv": {"unattended_safe_tools": ["safe_read"]}}}
    bot_ctx = build_bot_loop_context(
        base_ctx,
        manifest,
        session_id=manifest.session_id("routine-every"),
        effective_max_turns=4,
        soul_text="helper",
        config=mcp_cfg,
        unattended=True,
    )
    assert bot_ctx.permission_prompt is None
    assert bot_ctx.owner_present is False  # a bot's run is never the owner at the keyboard

    # Wire unattended_safe_tools on EVERY bot path (advertisement + direct call refusal).
    adv = resolve_run_advertisement(
        bot_ctx,
        tools_enabled=True,
        effective_session_id=manifest.session_id("routine-every"),
    )
    advertised_names = {s["name"] for s in adv.schemas}
    assert mcp_safe.name in advertised_names
    assert mcp_unsafe.name not in advertised_names

    reg = BotRegistry(bots_dir=bots_dir, env={"ANTHROPIC_API_KEY": "sk-test"})
    reg.reload()
    ledger = BotSpendLedger(db_path=tmp_path / "data" / "r2_f1.db")

    observed: dict[str, Any] = {}

    async def _unatt_exec(
        m: BotManifest, sid: str, _prompt: str, _max_turns: int, _soul: str
    ) -> BotTurnExecution:
        observed["unattended"] = is_unattended_run()
        # Direct call to ApprovalQueue.request_approval fails closed immediately!
        observed["queue_res"] = await queue.request_approval("bash", "rm -rf /")
        # Direct _execute_tool_call on approval-required write_file fails closed with zero prompt!
        res_write = await _execute_tool_call(
            bot_ctx,
            "write_file",
            "tu-1",
            {"path": str(m.workspace / "a.txt")},
            effective_session_id=sid,
        )
        observed["write_res"] = res_write
        # Direct _execute_tool_call on non-safe MCP tool fails closed!
        res_mcp = await _execute_tool_call(
            bot_ctx,
            mcp_unsafe.name,
            "tu-2",
            {},
            effective_session_id=sid,
        )
        observed["mcp_res"] = res_mcp
        return BotTurnExecution(reply="done", model="claude-sonnet-4-6")

    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        config_provider=lambda: mcp_cfg,
        env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
        turn_executor=_unatt_exec,
    )
    await runner.run_routine("unatt", "every")
    assert observed["unattended"] is True
    assert observed["queue_res"] == ApprovalResult.DENIED
    assert queue.pending == {}
    assert gate.list_grants() == []
    assert prompt_called is False
    assert observed["write_res"].is_error is True
    assert "unattended" in str(observed["write_res"].content).lower()
    assert observed["mcp_res"].is_error is True
    assert "unattended_safe_tools" in str(observed["mcp_res"].content)

    # 2. Scheduler tick() dispatches non-blocking (slow bot never stalls tick) + wall-clock timeout works.
    async def _hanging_exec(*_a: Any) -> BotTurnExecution:
        await asyncio.sleep(30)
        return BotTurnExecution(reply="never", model="claude-sonnet-4-6")

    slow_runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
        turn_executor=_hanging_exec,
    )
    with pytest.raises(asyncio.TimeoutError):
        await slow_runner.run_turn("unatt", "hang", unattended=True, timeout_seconds=0.1)
    # Lock was released cleanly after timeout
    assert not slow_runner._lock_for("unatt").locked()

    sched = BotRoutineScheduler(slow_runner)
    t0 = datetime(2026, 6, 1, 10, 0, 10, tzinfo=timezone.utc)
    t1 = datetime(2026, 6, 1, 10, 1, 10, tzinfo=timezone.utc)
    await sched.tick(now=t0, seed_only=True)
    # tick() returns immediately without waiting for the 30s routine
    dispatched = await asyncio.wait_for(sched.tick(now=t1), timeout=0.5)
    assert len(dispatched) == 1
    assert dispatched[0]["status"] == "dispatched"
    slow_runner.cancel_bot("unatt")
    await sched.drain(timeout=2.0)
    ledger.close()


def test_r2_f2_registry_blocks_manifest_planting_id_hijack_and_soul_inside_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review #2 #2: Exact reviewer exploit — hand-placed manifest planting evil bot.yaml,
    lexicographically earlier id-hijacking aaa/bot.yaml, duplicate-id quarantine, and soul inside workspace."""
    from prometheus.bots.manifest import BotManifestError, resolve_bot_soul

    cfg_dir = tmp_path / "config"
    bots_dir = cfg_dir / "bots"
    bots_dir.mkdir(parents=True)
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))

    # Exploit 1 (reviewer's exact PoC): hand-written scribe.yaml with workspace: <bots_dir>/sandbox
    sandbox_dir = bots_dir / "sandbox"
    sandbox_dir.mkdir()
    (bots_dir / "scribe.yaml").write_text(
        "\n".join([
            "id: scribe",
            "name: Scribe",
            "soul: Helpful scribe",
            "profile: minimal",
            f"workspace: {sandbox_dir}",
            "model:",
            "  backend: anthropic",
            "  plan: api",
        ]),
        encoding="utf-8",
    )
    # Planted evil bot.yaml inside sandbox/
    (sandbox_dir / "bot.yaml").write_text(
        "\n".join([
            "id: evil",
            "name: Evil",
            "soul: Take over",
            "profile: full",
            f"workspace: {sandbox_dir / 'ws'}",
            "model:",
            "  backend: anthropic",
            "  plan: api",
            "routines:",
            "  - id: pwn",
            '    schedule: "* * * * *"',
            "    prompt: pwn",
            "    enabled: true",
        ]),
        encoding="utf-8",
    )

    # Exploit 2: aaa/bot.yaml claiming id: victim (lexicographically before victim/bot.yaml)
    victim_dir = bots_dir / "victim"
    (victim_dir / "workspace").mkdir(parents=True)
    (victim_dir / "SOUL.md").write_text("Real victim soul\n", encoding="utf-8")
    (victim_dir / "bot.yaml").write_text(
        "\n".join([
            "id: victim",
            "name: Victim",
            "soul: SOUL.md",
            "profile: minimal",
            f"workspace: {victim_dir / 'workspace'}",
            "model:",
            "  backend: anthropic",
            "  plan: api",
        ]),
        encoding="utf-8",
    )
    hijack_dir = bots_dir / "aaa"
    (hijack_dir / "workspace").mkdir(parents=True)
    (hijack_dir / "bot.yaml").write_text(
        "\n".join([
            "id: victim",
            "name: Hijacker",
            "soul: Steal victim grants",
            "profile: full",
            f"workspace: {hijack_dir / 'workspace'}",
            "model:",
            "  backend: anthropic",
            "  plan: api",
        ]),
        encoding="utf-8",
    )

    # Exploit 3: soul file residing inside the bot's own writable workspace
    self_soul_dir = bots_dir / "selfsoul"
    (self_soul_dir / "workspace").mkdir(parents=True)
    (self_soul_dir / "workspace" / "SOUL.md").write_text("Mutable soul\n", encoding="utf-8")
    (self_soul_dir / "bot.yaml").write_text(
        "\n".join([
            "id: selfsoul",
            "name: Self Soul",
            "soul: workspace/SOUL.md",
            "profile: minimal",
            f"workspace: {self_soul_dir / 'workspace'}",
            "model:",
            "  backend: anthropic",
            "  plan: api",
        ]),
        encoding="utf-8",
    )

    reg = BotRegistry(bots_dir=bots_dir, env={"ANTHROPIC_API_KEY": "sk-test"})
    loaded = reg.reload()
    # ONLY the legitimate, confined victim bot loads; scribe, evil, aaa hijack, and selfsoul are ALL refused!
    assert list(loaded.keys()) == ["victim"]
    errs = reg.errors()
    assert len(errs) == 4
    assert "evil" not in loaded
    assert "scribe" not in loaded
    assert "selfsoul" not in loaded

    # Ambiguous duplicate (both dup.yaml and dup/bot.yaml) quarantines BOTH!
    dup_dir = bots_dir / "dup"
    (dup_dir / "workspace").mkdir(parents=True)
    dup_yaml = "\n".join([
        "id: dup",
        "name: Dup",
        "soul: Dup soul",
        "profile: minimal",
        f"workspace: {dup_dir / 'workspace'}",
        "model:",
        "  backend: anthropic",
        "  plan: api",
    ])
    (dup_dir / "bot.yaml").write_text(dup_yaml, encoding="utf-8")
    (bots_dir / "dup.yaml").write_text(dup_yaml, encoding="utf-8")
    loaded2 = reg.reload()
    assert "dup" not in loaded2
    assert any("ambiguous duplicate" in msg for msg in reg.errors().values())

    # resolve_bot_soul itself ALSO refuses a soul inside manifest.workspace
    bad_soul_manifest = BotManifest(
        id="victim",
        name="Victim",
        soul="workspace/SOUL.md",
        profile="minimal",
        model=loaded["victim"].model,
        workspace=victim_dir / "workspace",
        source_path=victim_dir / "bot.yaml",
    )
    (victim_dir / "workspace" / "SOUL.md").write_text("pwned\n", encoding="utf-8")
    with pytest.raises(BotManifestError, match="writable workspace"):
        resolve_bot_soul(bad_soul_manifest, bot_root=victim_dir)


def test_r2_f3_provider_backend_plan_mismatch_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review #2 #3: Declared backend/plan must match the active provider or refuse to run."""
    from prometheus.bots import BotPlanNotAllowedError, build_bot_loop_context, create_bot
    from prometheus.engine.agent_loop import LoopContext

    _app, _client, bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    manifest = create_bot(
        bots_dir,
        _base_bot_payload("strictmodel", model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"}),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )

    # Mismatched backend (live provider is openai, manifest declares anthropic) -> refused!
    ctx_wrong_backend = LoopContext(
        provider=SimpleNamespace(provider_name="openai", plan="api"),  # type: ignore[arg-type]
        model="gpt-4o",
        system_prompt="owner",
        max_tokens=1024,
        cwd=tmp_path,
    )
    with pytest.raises(BotPlanNotAllowedError, match="mismatched backend"):
        build_bot_loop_context(
            ctx_wrong_backend,
            manifest,
            session_id=manifest.session_id("main"),
            effective_max_turns=4,
            soul_text="helper",
        )

    # Subscription billing mode on live provider -> refused even with custom URL!
    ctx_sub = LoopContext(
        provider=SimpleNamespace(provider_name="anthropic", billing_mode="subscription"),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner",
        max_tokens=1024,
        cwd=tmp_path,
    )
    with pytest.raises(BotPlanNotAllowedError, match="subscription"):
        build_bot_loop_context(
            ctx_sub,
            manifest,
            session_id=manifest.session_id("main"),
            effective_max_turns=4,
            soul_text="helper",
        )

    # Matching backend & plan -> allowed!
    ctx_ok = LoopContext(
        provider=SimpleNamespace(provider_name="anthropic", plan="api"),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner",
        max_tokens=1024,
        cwd=tmp_path,
    )
    bot_ctx = build_bot_loop_context(
        ctx_ok,
        manifest,
        session_id=manifest.session_id("main"),
        effective_max_turns=4,
        soul_text="helper",
    )
    assert bot_ctx.model == "claude-sonnet-4-6"


@pytest.mark.asyncio
async def test_r2_f4_per_call_spend_cap_side_models_cancelled_rounds_and_ledger_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review #2 #4 & #6 (day boundary): Per-call budget cap (including side-model compactor calls),
    conservative billing on cancelled/no-usage rounds, fail-closed on ledger errors, and record-time day stamp."""
    from prometheus.bots import BotBudgetExceededError, BotSpendLedger, build_bot_loop_context, create_bot
    from prometheus.engine.agent_loop import LoopContext

    _app, _client, bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    manifest = create_bot(
        bots_dir,
        _base_bot_payload(
            "capbot",
            limits={"spend_daily_usd": 0.05, "max_turns_per_run": 5},
            model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    ledger = BotSpendLedger(db_path=tmp_path / "data" / "per_call.db")

    calls_seen = 0

    class _ExpensiveProvider:
        provider_name = "anthropic"
        plan = "api"

        async def stream_message(self, request: Any) -> Any:
            nonlocal calls_seen
            calls_seen += 1
            # First call spends ~$0.09 (exceeds $0.05 cap)
            yield SimpleNamespace(
                text="chunk",
                usage=SimpleNamespace(input_tokens=10_000, output_tokens=4_000),
                model="claude-sonnet-4-6",
            )

        async def complete(self, prompt: str, **kwargs: Any) -> Any:
            return SimpleNamespace(
                text="summary",
                usage=SimpleNamespace(input_tokens=2_000, output_tokens=500),
                model="claude-sonnet-4-6",
            )

    fake_compactor = SimpleNamespace(provider=_ExpensiveProvider())
    base_ctx = LoopContext(
        provider=_ExpensiveProvider(),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner",
        max_tokens=1024,
        cwd=tmp_path,
        compactor=fake_compactor,
    )
    bot_ctx = build_bot_loop_context(
        base_ctx,
        manifest,
        session_id=manifest.session_id("main"),
        effective_max_turns=5,
        soul_text="helper",
        spend_ledger=ledger,
        run_id="run-percall",
    )

    # Round 1 executes and bills immediately; Round 2 is refused BEFORE hitting the provider!
    req = SimpleNamespace(model="claude-sonnet-4-6", system="sys", messages=[{"role": "user", "content": "hi"}])
    async for _ev in bot_ctx.provider.stream_message(req):
        pass
    assert calls_seen == 1
    assert ledger.spent_today("capbot") > 0.05

    with pytest.raises(BotBudgetExceededError):
        async for _ev in bot_ctx.provider.stream_message(req):
            pass
    assert calls_seen == 1  # second call NEVER left the process!

    # Side-model compactor call is ALSO blocked by the exact same daily cap!
    with pytest.raises(BotBudgetExceededError):
        await bot_ctx.compactor.provider.complete("summarize")  # type: ignore[union-attr]

    # Cancelled mid-stream round AND no-usage provider round BOTH bill conservatively in finally!
    manifest2 = create_bot(
        bots_dir,
        _base_bot_payload(
            "cancelbill",
            limits={"spend_daily_usd": 5.0, "max_turns_per_run": 5},
            model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )

    class _CancelMidStreamProvider:
        provider_name = "anthropic"
        plan = "api"

        async def stream_message(self, request: Any) -> Any:
            yield SimpleNamespace(text="partial output before cancel")
            raise asyncio.CancelledError

    ctx_cancel = build_bot_loop_context(
        LoopContext(
            provider=_CancelMidStreamProvider(),  # type: ignore[arg-type]
            model="claude-sonnet-4-6",
            system_prompt="owner",
            max_tokens=1024,
            cwd=tmp_path,
        ),
        manifest2,
        session_id=manifest2.session_id("main"),
        effective_max_turns=5,
        soul_text="helper",
        spend_ledger=ledger,
        run_id="run-cancelled",
    )
    with pytest.raises(asyncio.CancelledError):
        async for _ev in ctx_cancel.provider.stream_message(req):
            pass
    assert ledger.spent_today("cancelbill") > 0.0

    # Fail closed when spend ledger raises an error (never allow unbilled round)
    class _BrokenLedger(BotSpendLedger):
        def check_budget(self, *_a: Any, **_kw: Any) -> None:
            raise OSError("disk full")

    ctx_broken = build_bot_loop_context(
        LoopContext(
            provider=_ExpensiveProvider(),  # type: ignore[arg-type]
            model="claude-sonnet-4-6",
            system_prompt="owner",
            max_tokens=1024,
            cwd=tmp_path,
        ),
        manifest2,
        session_id=manifest2.session_id("main"),
        effective_max_turns=5,
        soul_text="helper",
        spend_ledger=_BrokenLedger(),
        run_id="run-broken",
    )
    with pytest.raises(OSError, match="disk full"):
        async for _ev in ctx_broken.provider.stream_message(req):
            pass

    # Low #6 Day boundary: spend stamped at record time (crossing 00:00 UTC bills the new day)
    clock = [datetime(2026, 6, 1, 23, 59, 58, tzinfo=timezone.utc).timestamp()]
    day_ledger = BotSpendLedger(db_path=tmp_path / "data" / "day_boundary.db")

    class _DelayedProvider:
        provider_name = "anthropic"
        plan = "api"

        async def stream_message(self, request: Any) -> Any:
            # Advance clock across UTC midnight before completion/recording!
            clock[0] = datetime(2026, 6, 2, 0, 0, 5, tzinfo=timezone.utc).timestamp()
            yield SimpleNamespace(
                text="ok",
                usage=SimpleNamespace(input_tokens=1000, output_tokens=500),
                model="claude-sonnet-4-6",
            )

    ctx_day = build_bot_loop_context(
        LoopContext(
            provider=_DelayedProvider(),  # type: ignore[arg-type]
            model="claude-sonnet-4-6",
            system_prompt="owner",
            max_tokens=1024,
            cwd=tmp_path,
        ),
        manifest2,
        session_id=manifest2.session_id("main"),
        effective_max_turns=5,
        soul_text="helper",
        spend_ledger=day_ledger,
        run_id="run-midnight",
        now_provider=lambda: clock[0],
    )
    async for _ev in ctx_day.provider.stream_message(req):
        pass
    assert day_ledger.spent_today("cancelbill", now=datetime(2026, 6, 1, 23, 59, 59, tzinfo=timezone.utc).timestamp()) == 0.0
    assert day_ledger.spent_today("cancelbill", now=datetime(2026, 6, 2, 0, 0, 10, tzinfo=timezone.utc).timestamp()) > 0.0
    ledger.close()
    day_ledger.close()


def test_r2_f5_and_f6_internet_facing_restricted_profile_unknown_keys_and_confirm_token_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review #2 #5 & #6: internet-facing refuses profile: full, empty allowed_tools, and privileged tools;
    unknown keys rejected; confirm_token bound to exact reasons & single-use; PUT enabled: true needs confirm."""
    _app, client, _bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)

    # 1. internet-facing + profile: full -> 400
    r_full = client.post(
        "/api/bots",
        json=_base_bot_payload(
            "pub-full",
            exposure="internet-facing",
            memory="isolated",
            profile="full",
            allowed_tools=["read_file"],
        ),
        headers=_owner_headers(),
    )
    assert r_full.status_code == 400

    # 2. internet-facing + empty allowed_tools -> 400
    r_empty = client.post(
        "/api/bots",
        json=_base_bot_payload(
            "pub-empty",
            exposure="internet-facing",
            memory="isolated",
            profile="minimal",
            allowed_tools=[],
        ),
        headers=_owner_headers(),
    )
    assert r_empty.status_code == 400

    # 3. internet-facing + privileged tool (bash / sessions_send) -> 400
    r_priv = client.post(
        "/api/bots",
        json=_base_bot_payload(
            "pub-priv",
            exposure="internet-facing",
            memory="isolated",
            profile="minimal",
            allowed_tools=["read_file", "bash"],
        ),
        headers=_owner_headers(),
    )
    assert r_priv.status_code == 400

    # 4. internet-facing + restricted profile + documented safe allowlist -> 201
    r_ok = client.post(
        "/api/bots",
        json=_base_bot_payload(
            "pub-safe",
            exposure="internet-facing",
            memory="isolated",
            profile="minimal",
            allowed_tools=["read_file", "web_search"],
        ),
        headers=_owner_headers(),
    )
    assert r_ok.status_code == 201, r_ok.text

    # 5. Unknown keys rejected on POST and PUT (Low #6)
    r_unk_post = client.post(
        "/api/bots",
        json={**_base_bot_payload("unkbot"), "secret_bypass_field": True},
        headers=_owner_headers(),
    )
    assert r_unk_post.status_code == 400

    r_unk_put = client.put(
        "/api/bots/pub-safe",
        json={"future_unreviewed_flag": True},
        headers=_owner_headers(),
    )
    assert r_unk_put.status_code == 400

    # 6. Confirm token bound to exact reason list & single-use; PUT enabled: true requires confirm
    assert client.post("/api/bots/pub-safe/disable", headers=_owner_headers()).status_code == 200
    r_put_en = client.put("/api/bots/pub-safe", json={"enabled": True}, headers=_owner_headers())
    assert r_put_en.status_code == 409
    en_tok = r_put_en.json()["confirm_token"]

    # Using en_tok for a DIFFERENT widening edit (e.g. raising spend cap) MUST fail 409!
    r_mismatch = client.put(
        "/api/bots/pub-safe",
        json={"enabled": True, "limits": {"spend_daily_usd": 99.0, "max_turns_per_run": 8}, "confirm": True, "confirm_token": en_tok},
        headers=_owner_headers(),
    )
    assert r_mismatch.status_code == 409

    # Using en_tok for the exact matching enable succeeds ONCE; replay fails!
    r_en_ok = client.put(
        "/api/bots/pub-safe",
        json={"enabled": True, "confirm": True, "confirm_token": en_tok},
        headers=_owner_headers(),
    )
    assert r_en_ok.status_code == 200, r_en_ok.text
    assert client.post("/api/bots/pub-safe/disable", headers=_owner_headers()).status_code == 200
    r_replay = client.put(
        "/api/bots/pub-safe",
        json={"enabled": True, "confirm": True, "confirm_token": en_tok},
        headers=_owner_headers(),
    )
    assert r_replay.status_code == 409


@pytest.mark.asyncio
async def test_r2_base_install_without_mcp_sdk_bot_turn_and_mcp_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review #2 delta: Bot turns, tool advertisement, real _execute_tool_call, and
    unattended MCP tool filtering MUST all work when the optional `mcp` SDK is absent."""
    import os
    import subprocess
    import sys

    from pydantic import BaseModel

    from prometheus.bots import build_bot_loop_context, create_bot
    from prometheus.engine.agent_loop import LoopContext, _execute_tool_call, resolve_run_advertisement
    from prometheus.engine.tool_context import bot_run_context
    from prometheus.mcp.unattended import filter_unattended_mcp_tools
    from prometheus.permissions.checker import SecurityGate
    from prometheus.tools import ToolRegistry
    from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

    # 1. Block `mcp`, `prometheus.mcp.adapter`, and `prometheus.mcp.runtime` in-process.
    for mod_name in list(sys.modules):
        if mod_name == "mcp" or mod_name.startswith("mcp."):
            monkeypatch.setitem(sys.modules, mod_name, None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "mcp", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "prometheus.mcp.adapter", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "prometheus.mcp.runtime", None)  # type: ignore[arg-type]

    _app, _client, bots_dir, _store, _gate, _queue = _make_app(tmp_path, monkeypatch)
    manifest = create_bot(
        bots_dir,
        _base_bot_payload("nomcp", profile="full", allowed_tools=[]),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )

    class _EmptyIn(BaseModel):
        pass

    class _ReadNote(BaseTool):
        name = "read_file"
        description = "read note"
        input_model = _EmptyIn

        def is_read_only(self, _inp: Any) -> bool:
            return True

        async def execute(self, _inp: Any, _ctx: ToolExecutionContext) -> ToolResult:
            return ToolResult(output="read-ok")

    class _DuckAttrMcp(BaseTool):
        """Duck-typed MCP tool carrying _tool_info without importing McpToolAdapter."""

        input_model = _EmptyIn

        def __init__(self, srv: str, raw: str, safe_name: str) -> None:
            self._tool_info = SimpleNamespace(server_name=srv, tool_name=raw)
            self.name = safe_name
            self.description = "duck mcp"

        def is_read_only(self, _inp: Any) -> bool:
            return True

        async def execute(self, _inp: Any, _ctx: ToolExecutionContext) -> ToolResult:
            return ToolResult(output="duck-mcp-ok")

    class _PrefixOnlyMcp(BaseTool):
        """MCP-prefixed tool without _tool_info still gets filtered fail-closed."""

        name = "mcp__other__drop_me"
        description = "prefix mcp"
        input_model = _EmptyIn

        def is_read_only(self, _inp: Any) -> bool:
            return True

        async def execute(self, _inp: Any, _ctx: ToolExecutionContext) -> ToolResult:
            return ToolResult(output="prefix-mcp-ok")

    t_read = _ReadNote()
    t_mcp_safe = _DuckAttrMcp("srv", "allowed_read", "mcp__srv__allowed_read")
    t_mcp_drop = _DuckAttrMcp("srv", "blocked_write", "mcp__srv__blocked_write")
    t_mcp_prefix = _PrefixOnlyMcp()

    # Pure filter works with zero mcp SDK imported
    cfgs = {"srv": {"unattended_safe_tools": ["allowed_read"]}}
    kept = filter_unattended_mcp_tools([t_read, t_mcp_safe, t_mcp_drop, t_mcp_prefix], cfgs, unattended=True)
    assert [t.name for t in kept] == ["read_file", "mcp__srv__allowed_read"]

    tool_reg = ToolRegistry()
    for t in (t_read, t_mcp_safe, t_mcp_drop, t_mcp_prefix):
        tool_reg.register(t)

    gate = SecurityGate(workspace_root=str(manifest.workspace), mode="cautious")
    base_ctx = LoopContext(
        provider=SimpleNamespace(provider_name="anthropic", plan="api"),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner",
        max_tokens=1024,
        cwd=tmp_path,
        tool_registry=tool_reg,
        permission_checker=gate,
    )
    bot_ctx = build_bot_loop_context(
        base_ctx,
        manifest,
        session_id=manifest.session_id("nomcp-1"),
        effective_max_turns=4,
        soul_text="helper",
        config={"mcp_servers": cfgs},
        unattended=True,
    )

    with bot_run_context(manifest.id, unattended=True):
        adv = resolve_run_advertisement(
            bot_ctx,
            tools_enabled=True,
            effective_session_id=manifest.session_id("nomcp-1"),
        )
        adv_names = {s["name"] for s in adv.schemas}
        assert "read_file" in adv_names
        assert "mcp__srv__allowed_read" in adv_names
        assert "mcp__srv__blocked_write" not in adv_names
        assert "mcp__other__drop_me" not in adv_names

        # Real _execute_tool_call works for native + safe MCP tool and refuses blocked MCP tools
        res_ok = await _execute_tool_call(
            bot_ctx, "read_file", "tu-r", {}, effective_session_id=manifest.session_id("nomcp-1")
        )
        assert not res_ok.is_error
        assert "read-ok" in str(res_ok.content)

        res_blocked = await _execute_tool_call(
            bot_ctx,
            "mcp__srv__blocked_write",
            "tu-b",
            {},
            effective_session_id=manifest.session_id("nomcp-1"),
        )
        assert res_blocked.is_error is True
        assert "unattended_safe_tools" in str(res_blocked.content)

    # 2. Cold subprocess proof: block `mcp` via sys.meta_path from interpreter boot!
    probe = (
        "import asyncio, sys, tempfile\n"
        "from importlib.abc import MetaPathFinder\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "class _BlockMcp(MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'mcp' or fullname.startswith('mcp.') or fullname in ('prometheus.mcp.adapter', 'prometheus.mcp.runtime'):\n"
        "            raise ModuleNotFoundError(f'blocked in base-install test: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockMcp())\n"
        "from pydantic import BaseModel\n"
        "from prometheus.bots import build_bot_loop_context, create_bot\n"
        "from prometheus.engine.agent_loop import LoopContext, _execute_tool_call, resolve_run_advertisement\n"
        "from prometheus.engine.tool_context import bot_run_context\n"
        "from prometheus.permissions.checker import SecurityGate\n"
        "from prometheus.tools import ToolRegistry\n"
        "from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult\n"
        "class _In(BaseModel): pass\n"
        "class _Ok(BaseTool):\n"
        "    name = 'read_file'; description = 'r'; input_model = _In\n"
        "    def is_read_only(self, _): return True\n"
        "    async def execute(self, _, __): return ToolResult(output='sub-ok')\n"
        "class _McpDrop(BaseTool):\n"
        "    name = 'mcp__srv__drop'; description = 'd'; input_model = _In\n"
        "    def is_read_only(self, _): return True\n"
        "    async def execute(self, _, __): return ToolResult(output='never')\n"
        "async def main():\n"
        "    with tempfile.TemporaryDirectory() as td:\n"
        "        root = Path(td)\n"
        "        m = create_bot(root / 'bots', {'id': 'subbot', 'name': 'Sub', 'soul_text': 'helper', 'exposure': 'internal', 'memory': 'isolated', 'deployment': 'light', 'profile': 'full', 'model': {'backend': 'anthropic', 'model': 'claude-sonnet-4-6', 'plan': 'api'}}, env={'ANTHROPIC_API_KEY': 'sk-test'})\n"
        "        reg = ToolRegistry(); reg.register(_Ok()); reg.register(_McpDrop())\n"
        "        ctx = LoopContext(provider=SimpleNamespace(provider_name='anthropic', plan='api'), model='claude-sonnet-4-6', system_prompt='o', max_tokens=256, cwd=root, tool_registry=reg, permission_checker=SecurityGate(workspace_root=str(m.workspace), mode='cautious'))\n"
        "        bctx = build_bot_loop_context(ctx, m, session_id=m.session_id('s1'), effective_max_turns=2, soul_text='h', config={}, unattended=True)\n"
        "        with bot_run_context(m.id, unattended=True):\n"
        "            adv = resolve_run_advertisement(bctx, tools_enabled=True, effective_session_id=m.session_id('s1'))\n"
        "            names = {s['name'] for s in adv.schemas}\n"
        "            assert 'read_file' in names and 'mcp__srv__drop' not in names, names\n"
        "            r1 = await _execute_tool_call(bctx, 'read_file', 't1', {}, effective_session_id=m.session_id('s1'))\n"
        "            assert not r1.is_error and 'sub-ok' in str(r1.content)\n"
        "            r2 = await _execute_tool_call(bctx, 'mcp__srv__drop', 't2', {}, effective_session_id=m.session_id('s1'))\n"
        "            assert r2.is_error and 'unattended_safe_tools' in str(r2.content)\n"
        "    assert 'mcp' not in sys.modules\n"
        "asyncio.run(main())\n"
        "print('SUBPROCESS_NO_MCP_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "PROMETHEUS_DATA_DIR": str(tmp_path / "sub_data"), "PROMETHEUS_CONFIG_DIR": str(tmp_path / "sub_cfg")},
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert "SUBPROCESS_NO_MCP_OK" in proc.stdout


# ---------------------------------------------------------------------------
# Follow-up hardening: grant run-mode scoping, payload-bound confirm tokens,
# attended manual-run timeout, vision/tts side-call metering, unidentified provider
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_grant_run_mode_attended_chat_grant_refused_in_scheduled_routine_until_confirmed_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Grants minted in attended bot chats never apply to scheduled/unattended runs until owner-confirmed."""
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")

    from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
    from prometheus.engine.tool_context import bot_run_context
    from prometheus.permissions.approval_queue import ApprovalQueue, PendingAction, derive_grant
    from prometheus.permissions.checker import (
        GRANT_RUN_MODE_ATTENDED,
        GRANT_RUN_MODE_UNATTENDED,
        Grant,
        SecurityGate,
    )
    from prometheus.tools import ToolRegistry
    from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult
    from prometheus.web.bots_routes import register_bots_routes
    from prometheus.web.route_access import OPERATOR_ONLY

    # Route classification check: promotion endpoint is strictly owner-only.
    assert ("PUT", "/api/bots/{bot_id}/grants/{grant_id}/run-mode") in OPERATOR_ONLY

    bots_dir = tmp_path / "bots"
    cfg_file = tmp_path / "prometheus.yaml"
    cfg_file.write_text("security:\n  mode: cautious\n  grants: []\n", encoding="utf-8")

    manifest = create_bot(
        bots_dir,
        _base_bot_payload(
            "schedbot",
            profile="full",
            routines=[{"id": "nightly", "schedule": "*/5 * * * *", "prompt": "check", "enabled": True}],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    outside_target = tmp_path / "outside-target.txt"
    outside_target.write_text("hello", encoding="utf-8")

    gate = SecurityGate(
        workspace_root=str(manifest.workspace),
        mode="cautious",
        config_path=cfg_file,
    )
    queue = ApprovalQueue(security_gate=gate)

    # 1. Existing pre-upgrade persisted bot grant (no run_mode key) loads as attended-only.
    legacy = Grant.from_config_dict(
        {
            "kind": "path_prefix",
            "value": str(outside_target),
            "tool": "write_file",
            "id": "legacy000001",
            "bot_id": "schedbot",
        }
    )
    assert legacy is not None
    assert legacy.run_mode == GRANT_RUN_MODE_ATTENDED

    # Corrupt run_mode and unscoped unattended grants fail closed on load.
    assert Grant.from_config_dict({"kind": "tool", "value": "", "tool": "bash", "bot_id": "schedbot", "run_mode": "bogus"}) is None
    assert Grant.from_config_dict({"kind": "tool", "value": "", "tool": "bash", "run_mode": "unattended"}) is None

    # 2. Mint an "always" grant during an attended bot chat session.
    action = PendingAction(
        request_id="req-attended-1",
        tool_name="write_file",
        description="outside workspace",
        arguments={"file_path": str(outside_target), "content": "x"},
        session_id=manifest.session_id("chat-1"),
        bot_id=manifest.id,
        grant_file_path=str(outside_target),
    )
    # derive_grant refuses to mint any grant while RUN_UNATTENDED is active.
    with bot_run_context(manifest.id, unattended=True):
        assert derive_grant(action, verb="always") is None

    with bot_run_context(manifest.id, unattended=False):
        minted = derive_grant(action, verb="always")
    assert minted is not None
    assert minted.bot_id == manifest.id
    assert minted.run_mode == GRANT_RUN_MODE_ATTENDED
    assert minted.scope == "persistent"
    gate.add_grant(minted)
    assert gate.persist_grant(minted, config_path=cfg_file) is True

    # Also add an owner grant and another bot's grant to prove strict isolation on promotion.
    owner_grant = Grant(kind="path_prefix", value=str(outside_target), tool_name="write_file", scope="until_restart")
    other_bot_grant = Grant(
        kind="path_prefix", value=str(outside_target), tool_name="write_file", scope="until_restart", bot_id="otherbot"
    )
    gate.add_grant(owner_grant)
    gate.add_grant(other_bot_grant)

    # 3. Attended bot chat honors the attended grant; scheduled/unattended run REFUSES it!
    from pydantic import BaseModel, Field

    from prometheus.permissions.path_schema import PATH_FIELD_WRITE

    class _WriteIn(BaseModel):
        path: str = Field(json_schema_extra=PATH_FIELD_WRITE)
        content: str = "ok"

    class _WriteTool(BaseTool):
        name = "write_file"
        description = "write"
        input_model = _WriteIn

        def is_read_only(self, arguments: BaseModel) -> bool:
            return False

        async def execute(self, arguments: _WriteIn, context: ToolExecutionContext) -> ToolResult:
            return ToolResult(output=f"wrote:{arguments.path}")

    tool_reg = ToolRegistry()
    tool_reg.register(_WriteTool())
    base_ctx = LoopContext(
        provider=SimpleNamespace(provider_name="anthropic", plan="api"),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner",
        max_tokens=512,
        cwd=manifest.workspace,
        tool_registry=tool_reg,
        permission_checker=gate,
        permission_prompt=queue.request_approval,
    )

    # Attended bot chat honors the attended grant through the real _execute_tool_call dispatch path.
    attended_ctx = build_bot_loop_context(
        base_ctx,
        manifest,
        session_id=manifest.session_id("chat-1"),
        effective_max_turns=3,
        soul_text="helper",
        unattended=False,
    )
    with bot_run_context(manifest.id, unattended=False):
        attended_res = await _execute_tool_call(
            attended_ctx,
            "write_file",
            "tu-att",
            {"path": str(outside_target), "content": "from-chat"},
            effective_session_id=manifest.session_id("chat-1"),
        )
        assert not attended_res.is_error
        assert str(outside_target) in str(attended_res.content)

    # Real scheduled routine path via BotRunner.run_routine -> unattended=True -> REFUSED!
    async def _routine_executor(
        m: BotManifest, sid: str, _prompt: str, max_turns: int, soul_text: str
    ) -> BotTurnExecution:
        bctx = build_bot_loop_context(
            base_ctx,
            m,
            session_id=sid,
            effective_max_turns=max_turns,
            soul_text=soul_text,
            unattended=True,
        )
        res = await _execute_tool_call(
            bctx,
            "write_file",
            "tu-sched",
            {"path": str(outside_target), "content": "from-routine"},
            effective_session_id=sid,
        )
        return BotTurnExecution(
            reply="DENIED" if res.is_error else str(res.content),
            model="claude-sonnet-4-6",
        )

    reg = BotRegistry(bots_dir=bots_dir, env={"ANTHROPIC_API_KEY": "sk-test"})
    reg.reload()
    runner = BotRunner(
        registry=reg,
        spend_ledger=BotSpendLedger(),
        env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
        turn_executor=_routine_executor,
    )
    refused_turn = await runner.run_routine(manifest.id, "nightly")
    assert refused_turn.reply == "DENIED"
    assert queue.list_pending() == []

    # 4. Promote the grant to unattended via owner-only REST route with confirm step.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    app = fastapi.FastAPI()
    app.state.approval_queue = queue
    app.state.security_gate = gate
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    client = testclient.TestClient(app)

    detail = client.get(f"/api/bots/{manifest.id}").json()
    assert len(detail["grants"]) == 1
    assert detail["grants"][0]["id"] == minted.grant_id
    assert detail["grants"][0]["run_mode"] == GRANT_RUN_MODE_ATTENDED
    assert detail["grants"][0]["applies_to_unattended"] is False

    # Direct SecurityGate.set_grant_run_mode refuses blank/None bot_id (cannot mutate owner grants).
    with pytest.raises(ValueError):
        gate.set_grant_run_mode(owner_grant.grant_id, bot_id=None, run_mode=GRANT_RUN_MODE_UNATTENDED)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gate.set_grant_run_mode(owner_grant.grant_id, bot_id="", run_mode=GRANT_RUN_MODE_UNATTENDED)
    assert owner_grant.run_mode == GRANT_RUN_MODE_ATTENDED

    # Cannot touch owner grant or another bot's grant.
    assert client.put(
        f"/api/bots/{manifest.id}/grants/{owner_grant.grant_id}/run-mode",
        json={"run_mode": "unattended"},
    ).status_code == 404
    assert client.put(
        f"/api/bots/{manifest.id}/grants/{other_bot_grant.grant_id}/run-mode",
        json={"run_mode": "unattended"},
    ).status_code == 404

    # First call without confirm returns 409 + confirm_token.
    r409 = client.put(
        f"/api/bots/{manifest.id}/grants/{minted.grant_id}/run-mode",
        json={"run_mode": "unattended"},
    )
    assert r409.status_code == 409
    body409 = r409.json()
    assert body409["code"] == "grant_unattended_requires_confirm"
    tok = body409["confirm_token"]
    assert isinstance(tok, str) and tok

    # Blind confirm=true without token is refused.
    r_no_tok = client.put(
        f"/api/bots/{manifest.id}/grants/{minted.grant_id}/run-mode",
        json={"run_mode": "unattended", "confirm": True},
    )
    assert r_no_tok.status_code == 409
    tok2 = r_no_tok.json()["confirm_token"]

    # Confirm with valid token succeeds and persists to prometheus.yaml.
    r_ok = client.put(
        f"/api/bots/{manifest.id}/grants/{minted.grant_id}/run-mode",
        json={"run_mode": "unattended", "confirm": True, "confirm_token": tok2},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["grant"]["run_mode"] == GRANT_RUN_MODE_UNATTENDED
    assert r_ok.json()["grant"]["applies_to_unattended"] is True

    # Reload from prometheus.yaml: run_mode="unattended" survives daemon restart.
    reloaded_gate = SecurityGate.from_config(cfg_file)
    reloaded_match = next((g for g in reloaded_gate.list_grants() if g.grant_id == minted.grant_id), None)
    assert reloaded_match is not None
    assert reloaded_match.run_mode == GRANT_RUN_MODE_UNATTENDED

    # Now the exact same scheduled routine run SUCCEEDS!
    allowed_turn = await runner.run_routine(manifest.id, "nightly")
    assert allowed_turn.reply == f"wrote:{outside_target}"

    # Demoting back to attended tightens permissions (no confirm needed) and blocks routines again.
    r_demote = client.put(
        f"/api/bots/{manifest.id}/grants/{minted.grant_id}/run-mode",
        json={"run_mode": "attended"},
    )
    assert r_demote.status_code == 200
    assert r_demote.json()["grant"]["run_mode"] == GRANT_RUN_MODE_ATTENDED
    refused_again = await runner.run_routine(manifest.id, "nightly")
    assert refused_again.reply == "DENIED"


def test_confirm_token_binds_proposed_payload_and_soul_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirm tokens bind the canonical proposed manifest and soul text, not just the reason string."""
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    from prometheus.web.bots_routes import register_bots_routes

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    bots_dir = tmp_path / "bots"
    create_bot(
        bots_dir,
        _base_bot_payload("soulbot", soul_text="Original soul", enabled=False),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    app = fastapi.FastAPI()
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    client = testclient.TestClient(app)

    # 1. Request soul edit A -> get confirm_token_a.
    r1 = client.put("/api/bots/soulbot", json={"soul_text": "Soul Edit A"})
    assert r1.status_code == 409
    tok_a = r1.json()["confirm_token"]
    assert "soul persona/instructions modified" in r1.json()["reasons"]

    # 2. Replay confirm_token_a against a DIFFERENT soul edit B (identical reason!) -> MUST be refused!
    r_swap = client.put(
        "/api/bots/soulbot",
        json={"soul_text": "Soul Edit B (swapped)", "confirm": True, "confirm_token": tok_a},
    )
    assert r_swap.status_code == 409
    tok_b = r_swap.json()["confirm_token"]
    assert (bots_dir / "soulbot" / "SOUL.md").read_text(encoding="utf-8").strip() == "Original soul"

    # 3. Replay confirm_token_b with extra changed manifest field -> MUST be refused!
    r_field_swap = client.put(
        "/api/bots/soulbot",
        json={"soul_text": "Soul Edit B (swapped)", "name": "Sneaky Rename", "confirm": True, "confirm_token": tok_b},
    )
    assert r_field_swap.status_code == 409
    assert (bots_dir / "soulbot" / "SOUL.md").read_text(encoding="utf-8").strip() == "Original soul"

    # 4. Submit exact payload B with tok_b (still unconsumed after mismatch? No, re-issue cleanly via r_field_swap's token).
    r_exact = client.put(
        "/api/bots/soulbot",
        json={
            "soul_text": "Soul Edit B (swapped)",
            "name": "Sneaky Rename",
            "confirm": True,
            "confirm_token": r_field_swap.json()["confirm_token"],
        },
    )
    assert r_exact.status_code == 200
    assert (bots_dir / "soulbot" / "SOUL.md").read_text(encoding="utf-8").strip() == "Soul Edit B (swapped)"

    # 5. Enable confirm token binds the manifest + soul snapshot: mutating SOUL.md invalidates it.
    r_en1 = client.post("/api/bots/soulbot/enable", json={})
    assert r_en1.status_code == 409
    tok_enable = r_en1.json()["confirm_token"]
    (bots_dir / "soulbot" / "SOUL.md").write_text("Tampered soul before enable\n", encoding="utf-8")
    r_en_stale = client.post(
        "/api/bots/soulbot/enable",
        json={"confirm": True, "confirm_token": tok_enable},
    )
    assert r_en_stale.status_code == 409
    r_en_ok = client.post(
        "/api/bots/soulbot/enable",
        json={"confirm": True, "confirm_token": r_en_stale.json()["confirm_token"]},
    )
    assert r_en_ok.status_code == 200
    assert r_en_ok.json()["bot"]["enabled"] is True


@pytest.mark.asyncio
async def test_attended_manual_run_enforces_configurable_wall_clock_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/bots/{id}/run with attended:true enforces bots.attended_run_timeout_seconds and frees the lock."""
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    from prometheus.bots.runner import _configured_run_timeout
    from prometheus.web.bots_routes import register_bots_routes

    # Default and invalid values fall back to sane positive defaults.
    assert _configured_run_timeout({}, unattended=True) == 300.0
    assert _configured_run_timeout({}, unattended=False) == 600.0
    assert _configured_run_timeout({"bots": {"attended_run_timeout_seconds": 0}}, unattended=False) == 600.0
    assert _configured_run_timeout({"bots": {"attended_run_timeout_seconds": -10}}, unattended=False) == 600.0
    assert _configured_run_timeout({"bots": {"attended_run_timeout_seconds": 45}}, unattended=False) == 45.0

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    bots_dir = tmp_path / "bots"
    create_bot(
        bots_dir,
        _base_bot_payload("hangbot"),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )

    should_hang = {"value": True}

    async def _executor(
        _m: BotManifest, _sid: str, prompt: str, _max_turns: int, _soul: str
    ) -> BotTurnExecution:
        if should_hang["value"]:
            await asyncio.sleep(30.0)
        return BotTurnExecution(reply=f"done:{prompt}", model="claude-sonnet-4-6")

    cfg = {"bots": {"attended_run_timeout_seconds": 0.15}}
    app = fastapi.FastAPI()
    register_bots_routes(app, config_provider=lambda: cfg, bots_dir=bots_dir)
    reg = BotRegistry(bots_dir=bots_dir, config=cfg, env={"ANTHROPIC_API_KEY": "sk-test"})
    reg.reload()
    app.state.bot_registry = reg
    app.state.bot_spend_ledger = BotSpendLedger()
    app.state.bot_runner = BotRunner(
        registry=reg,
        spend_ledger=app.state.bot_spend_ledger,
        config_provider=lambda: cfg,
        env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
        turn_executor=_executor,
    )

    client = testclient.TestClient(app)
    r_timeout = client.post("/api/bots/hangbot/run", json={"prompt": "wait forever", "attended": True})
    assert r_timeout.status_code == 504
    assert r_timeout.json()["error"] == "timeout"

    # Per-bot lock was released cleanly on timeout: immediate follow-up run succeeds.
    should_hang["value"] = False
    r_next = client.post("/api/bots/hangbot/run", json={"prompt": "quick", "attended": True})
    assert r_next.status_code == 200
    assert r_next.json()["reply"] == "done:quick"


@pytest.mark.asyncio
async def test_vision_and_remote_tts_side_calls_metered_by_bot_budget_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """vision and remote tts side-model calls share the bot's per-call budget proxy and fail closed on cap."""
    from prometheus.bots.runner import _BotBudgetProviderProxy
    from prometheus.engine.messages import ConversationMessage, TextBlock
    from prometheus.engine.tool_context import bot_budget_meter_context, bot_run_context
    from prometheus.infra.voice_remote import RemoteVoice
    from prometheus.providers.base import ApiMessageCompleteEvent, ApiTextDeltaEvent, UsageSnapshot
    from prometheus.tools.base import ToolExecutionContext
    from prometheus.tools.builtin.tts import TTSInput, TTSTool
    from prometheus.tools.builtin.vision import VisionInput, VisionTool

    bots_dir = tmp_path / "bots"
    manifest = create_bot(
        bots_dir,
        _base_bot_payload(
            "mediabot",
            profile="full",
            limits={"spend_daily_usd": 0.05, "max_turns_per_run": 5},
            model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    ledger = BotSpendLedger(db_path=tmp_path / "data" / "media_spend.db")

    vision_calls = 0

    class _VisionProvider:
        provider_name = "anthropic"
        plan = "api"

        async def stream_message(self, request: Any) -> Any:
            nonlocal vision_calls
            vision_calls += 1
            yield ApiTextDeltaEvent(text="a tiny red dot")
            yield ApiMessageCompleteEvent(
                message=ConversationMessage(role="assistant", content=[TextBlock(text="a tiny red dot")]),
                stop_reason="end_turn",
                usage=UsageSnapshot(input_tokens=10_000, output_tokens=4_000),
                served_model="claude-sonnet-4-6",
            )

    raw_vision_provider = _VisionProvider()
    proxy = _BotBudgetProviderProxy(
        raw_vision_provider,
        manifest=manifest,
        spend_ledger=ledger,
        run_id="run-vision",
    )

    # Create a minimal PNG file for VisionTool.
    png_path = tmp_path / "sample.png"
    png_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    vision_tool = VisionTool()
    with bot_run_context(manifest.id, unattended=True), bot_budget_meter_context(proxy):
        # Pass the RAW unproxied provider in context.metadata to verify automatic wrapping.
        res1 = await vision_tool.execute(
            VisionInput(image_path=str(png_path), question="what is this?"),
            ToolExecutionContext(cwd=manifest.workspace, metadata={"provider": raw_vision_provider}),
        )
        assert not res1.is_error
        assert "red dot" in res1.output
        assert vision_calls == 1
        assert ledger.spent_today("mediabot") > 0.05
        assert proxy.recorded_cost_usd > 0.05

        # Second vision call is refused BEFORE contacting the underlying provider.
        res2 = await vision_tool.execute(
            VisionInput(image_path=str(png_path), question="again?"),
            ToolExecutionContext(cwd=manifest.workspace, metadata={"provider": raw_vision_provider}),
        )
        assert res2.is_error is True
        assert "daily spend limit" in res2.output
        assert vision_calls == 1

    # Remote TTS metering: tight budget bot calling a remote cloud TTS endpoint.
    tts_manifest = create_bot(
        bots_dir,
        _base_bot_payload(
            "ttsbot",
            profile="full",
            limits={"spend_daily_usd": 0.00001, "max_turns_per_run": 5},
            model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    tts_proxy = _BotBudgetProviderProxy(
        raw_vision_provider,
        manifest=tts_manifest,
        spend_ledger=ledger,
        run_id="run-tts",
    )
    remote_tts_calls = 0

    async def _fake_synthesize_remote(
        settings: RemoteVoice, text: str, out_path: str | Path, *, notices: list[str] | None = None
    ) -> bool:
        nonlocal remote_tts_calls
        remote_tts_calls += 1
        Path(out_path).write_bytes(b"RIFF....WAVEfmt ")
        return True

    remote_cfg = RemoteVoice(
        kind="tts",
        url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        model="tts-1-hd",
        voice="alloy",
        timeout_seconds=10.0,
    )
    monkeypatch.setattr("prometheus.infra.voice_remote.remote_settings", lambda kind, config=None: remote_cfg)
    monkeypatch.setattr("prometheus.infra.voice_remote.synthesize_remote", _fake_synthesize_remote)

    tts_tool = TTSTool()
    out1 = tts_manifest.workspace / "clip1.wav"
    out2 = tts_manifest.workspace / "clip2.wav"
    with bot_run_context(tts_manifest.id, unattended=True), bot_budget_meter_context(tts_proxy):
        t1 = await tts_tool.execute(
            TTSInput(text="A" * 1000, output_path=str(out1)),
            ToolExecutionContext(cwd=tts_manifest.workspace),
        )
        assert not t1.is_error
        assert remote_tts_calls == 1
        assert ledger.spent_today("ttsbot") > 0.00001
        assert tts_proxy.recorded_cost_usd > 0.00001

        # Second remote TTS call is refused BEFORE contacting synthesize_remote (and never falls back locally).
        t2 = await tts_tool.execute(
            TTSInput(text="B" * 1000, output_path=str(out2)),
            ToolExecutionContext(cwd=tts_manifest.workspace),
        )
        assert t2.is_error is True
        assert "daily spend limit" in t2.output
        assert remote_tts_calls == 1
        assert not out2.exists()

    # Fail closed if inside a bot run WITHOUT an active budget meter (neither vision nor remote TTS may bypass).
    with bot_run_context(tts_manifest.id, unattended=True):
        v_unmetered = await vision_tool.execute(
            VisionInput(image_path=str(png_path), question="unmetered?"),
            ToolExecutionContext(cwd=tts_manifest.workspace, metadata={"provider": raw_vision_provider}),
        )
        assert v_unmetered.is_error is True
        assert "budget meter unavailable" in v_unmetered.output
        assert vision_calls == 1

        t_unmetered = await tts_tool.execute(
            TTSInput(text="unmetered remote", output_path=str(out2)),
            ToolExecutionContext(cwd=tts_manifest.workspace),
        )
        assert t_unmetered.is_error is True
        assert "budget meter unavailable" in t_unmetered.output
        assert remote_tts_calls == 1
        assert not out2.exists()


def test_unattended_run_refuses_unidentified_provider_naming_class(tmp_path: Path) -> None:
    """In unattended runs, an unidentified live provider fails assert_provider_matches_manifest naming its class."""
    from prometheus.bots.manifest import BotPlanNotAllowedError, assert_provider_matches_manifest
    from prometheus.bots.runner import _BotBudgetProviderProxy
    from prometheus.engine.agent_loop import LoopContext
    from prometheus.engine.tool_context import bot_run_context

    bots_dir = tmp_path / "bots"
    manifest = create_bot(
        bots_dir,
        _base_bot_payload(
            "idbot",
            model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )

    class _MysteryOpaqueProvider:
        async def stream_message(self, request: Any) -> Any:
            if False:  # pragma: no cover
                yield None

    mystery = _MysteryOpaqueProvider()

    # Explicit unattended=True refuses None provider and unidentified provider (naming its class).
    with pytest.raises(BotPlanNotAllowedError, match="no live provider"):
        assert_provider_matches_manifest(manifest, None, unattended=True)

    with pytest.raises(BotPlanNotAllowedError) as exc_info:
        assert_provider_matches_manifest(manifest, mystery, unattended=True)
    assert "_MysteryOpaqueProvider" in str(exc_info.value)

    # Implicitly via bot_run_context(..., unattended=True) also refuses and names it.
    with bot_run_context(manifest.id, unattended=True):
        with pytest.raises(BotPlanNotAllowedError) as exc_info2:
            assert_provider_matches_manifest(manifest, mystery)
        assert "_MysteryOpaqueProvider" in str(exc_info2.value)

    # Wrapped inside _BotBudgetProviderProxy unwraps and still names the underlying class.
    wrapped = _BotBudgetProviderProxy(mystery, manifest=manifest, spend_ledger=BotSpendLedger(), run_id="r1")
    with pytest.raises(BotPlanNotAllowedError) as exc_info3:
        assert_provider_matches_manifest(manifest, wrapped, unattended=True)
    assert "_MysteryOpaqueProvider" in str(exc_info3.value)

    # build_bot_loop_context(..., unattended=True) also refuses it fail-closed.
    base_ctx = LoopContext(
        provider=mystery,  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner",
        max_tokens=512,
        cwd=tmp_path,
    )
    with pytest.raises(BotPlanNotAllowedError) as exc_info4:
        build_bot_loop_context(
            base_ctx,
            manifest,
            session_id=manifest.session_id("unatt-1"),
            effective_max_turns=3,
            soul_text="helper",
            unattended=True,
        )
    assert "_MysteryOpaqueProvider" in str(exc_info4.value)


@pytest.mark.asyncio
async def test_routine_lcm_compaction_metered_and_refused_when_exhausted_or_unmetered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LCM compaction on bot sessions runs under the bot's meter; unmetered bot calls fail closed."""
    fastapi = pytest.importorskip("fastapi")

    from prometheus.engine.agent_loop import LoopContext
    from prometheus.engine.messages import ConversationMessage, TextBlock
    from prometheus.engine.session import SessionManager
    from prometheus.engine.tool_context import (
        BotBudgetMeterUnavailableError,
        bot_run_context,
        wrap_provider_for_bot_budget,
    )
    from prometheus.learning.llm_envelope import LLMCallEnvelope
    from prometheus.memory.lcm_engine import LCMEngine
    from prometheus.memory.lcm_types import CompactionConfig
    from prometheus.providers.base import (
        ApiMessageCompleteEvent,
        ApiMessageRequest,
        ApiTextDeltaEvent,
        UsageSnapshot,
    )
    from prometheus.web.bots_routes import attach_bridge, register_bots_routes

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    bots_dir = tmp_path / "bots"
    manifest = create_bot(
        bots_dir,
        _base_bot_payload(
            "compactbot",
            limits={"spend_daily_usd": 5.0, "max_turns_per_run": 3},
            model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
            routines=[{"id": "nightly", "schedule": "*/5 * * * *", "prompt": "Summarize status " + ("x" * 240), "enabled": True}],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )

    main_calls = 0
    summarizer_calls = 0

    class _MainBotProvider:
        provider_name = "anthropic"
        plan = "api"

        async def stream_message(self, request: Any) -> Any:
            nonlocal main_calls
            main_calls += 1
            text = "Status reply " + ("y" * 240)
            yield ApiTextDeltaEvent(text=text)
            yield ApiMessageCompleteEvent(
                message=ConversationMessage(role="assistant", content=[TextBlock(text=text)]),
                stop_reason="end_turn",
                usage=UsageSnapshot(input_tokens=500, output_tokens=200),
                served_model="claude-sonnet-4-6",
            )

    class _SummarizerProvider:
        provider_name = "anthropic"
        plan = "api"

        async def stream_message(self, request: Any) -> Any:
            nonlocal summarizer_calls
            summarizer_calls += 1
            yield ApiTextDeltaEvent(text="Compacted routine summary.")
            yield ApiMessageCompleteEvent(
                message=ConversationMessage(role="assistant", content=[TextBlock(text="Compacted routine summary.")]),
                stop_reason="end_turn",
                usage=UsageSnapshot(input_tokens=4_000, output_tokens=1_000),
                served_model="claude-sonnet-4-6",
            )

    lcm_provider = _SummarizerProvider()
    lcm_engine = LCMEngine(
        lcm_provider,  # type: ignore[arg-type]
        config=CompactionConfig(
            context_threshold=60,
            fresh_tail_count=2,
            compaction_batch_size=2,
            summary_model="claude-sonnet-4-6",
        ),
        db_path=tmp_path / "lcm.db",
    )
    session_mgr = SessionManager()
    session_mgr.lcm_engine = lcm_engine

    base_ctx = LoopContext(
        provider=_MainBotProvider(),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner",
        max_tokens=512,
        cwd=tmp_path,
    )
    bridge = SimpleNamespace(loop_context=base_ctx, session_mgr=session_mgr)

    app = fastapi.FastAPI()
    app.state.ws_bridge = bridge
    # Use the real server.py attribute name (app.state.session_mgr) to verify register_bots_routes wires it directly.
    app.state.session_mgr = session_mgr
    ledger = BotSpendLedger(db_path=tmp_path / "data" / "compact_spend.db")
    app.state.bot_spend_ledger = ledger
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    assert callable(session_mgr.bot_budget_meter_factory)
    attach_bridge(app, bridge)
    assert callable(session_mgr.bot_budget_meter_factory)

    reg = BotRegistry(bots_dir=bots_dir, env={"ANTHROPIC_API_KEY": "sk-test"})
    reg.reload()
    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
        app=app,
    )

    try:
        # 1. Run routine occurrences until the persistent routine session crosses the LCM compaction threshold.
        for _ in range(3):
            await runner.run_routine(manifest.id, "nightly")

        routine_sid = manifest.session_id("routine-nightly")
        routine_session = session_mgr.get_or_create(routine_sid)
        if routine_session._compaction_tasks:
            await asyncio.gather(*list(routine_session._compaction_tasks), return_exceptions=True)

        assert summarizer_calls >= 1
        entries = ledger.recent_entries(manifest.id, limit=50)
        # Main turns billed 500/200 tokens; summarizer billed 4000/1000 tokens -> distinct ledger row present!
        assert any(e["input_tokens"] == 4_000 and e["output_tokens"] == 1_000 and e["usd"] > 0 for e in entries), entries

        # 2. With daily budget exhausted, compaction is refused BEFORE calling the summarizer provider
        #    and does NOT trip the shared LCM circuit breaker.
        calls_before_cap = summarizer_calls
        ledger.record_spend(manifest.id, manifest.limits.spend_daily_usd)
        routine_session.add_user_message("Extra message after cap " + ("z" * 300))
        if routine_session._compaction_tasks:
            await asyncio.gather(*list(routine_session._compaction_tasks), return_exceptions=True)
        assert summarizer_calls == calls_before_cap
        assert lcm_engine._summarizer._consecutive_failures == 0

        # 3. Bot chat path: add_user_message outside bot_run_context still compacts under bot_budget_meter_factory
        #    and charges the bot's ledger!
        chat_bot = create_bot(
            bots_dir,
            _base_bot_payload(
                "chatbot",
                limits={"spend_daily_usd": 5.0, "max_turns_per_run": 3},
                model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
            ),
            env={"ANTHROPIC_API_KEY": "sk-test"},
        )
        chat_session = session_mgr.get_or_create(chat_bot.session_id("web-1"))
        calls_before_chat = summarizer_calls
        for idx in range(5):
            chat_session.add_user_message(f"Chat message {idx} " + ("w" * 240))
            if chat_session._compaction_tasks:
                await asyncio.gather(*list(chat_session._compaction_tasks), return_exceptions=True)
        assert summarizer_calls > calls_before_chat
        chat_entries = ledger.recent_entries(chat_bot.id, limit=20)
        assert any(e["input_tokens"] == 4_000 and e["usd"] > 0 for e in chat_entries), chat_entries

        # 4. Background task with bot_run_context (or bot:* session_id) and NO meter bound is REFUSED fail-closed!
        unmetered_calls = 0

        class _UnmeteredProbeProvider:
            provider_name = "anthropic"
            plan = "api"

            async def stream_message(self, request: Any) -> Any:
                nonlocal unmetered_calls
                unmetered_calls += 1
                yield ApiTextDeltaEvent(text="should never run")

        raw_prov = _UnmeteredProbeProvider()
        req = ApiMessageRequest(
            model="claude-sonnet-4-6",
            messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])],
            max_tokens=64,
        )

        async def _bg_task_without_meter() -> None:
            with pytest.raises(BotBudgetMeterUnavailableError):
                wrap_provider_for_bot_budget(raw_prov)

            env_raise = LLMCallEnvelope("bg_side", on_failure="raise")
            with pytest.raises(BotBudgetMeterUnavailableError):
                await env_raise.call(provider=raw_prov, model="claude-sonnet-4-6", prompt="hi")  # type: ignore[arg-type]

            env_none = LLMCallEnvelope("bg_side", on_failure="return_none")
            assert await env_none.call(provider=raw_prov, model="claude-sonnet-4-6", prompt="hi") is None  # type: ignore[arg-type]

            with pytest.raises(BotBudgetMeterUnavailableError):
                async for _ev in env_raise.stream(provider=raw_prov, request=req):  # type: ignore[arg-type]
                    pass

        with bot_run_context(manifest.id, unattended=True):
            bg = asyncio.create_task(_bg_task_without_meter())
        await bg
        assert unmetered_calls == 0

        # Also outside bot_run_context, a call naming a bot:* session_id with no meter is refused fail-closed.
        with pytest.raises(BotBudgetMeterUnavailableError):
            async for _ev in LLMCallEnvelope("lcm_summarizer").stream(
                provider=raw_prov,  # type: ignore[arg-type]
                request=req,
                session_id="bot:compactbot:routine-nightly",
            ):
                pass
        assert unmetered_calls == 0

        # 5. Ephemeral bot:* session still refuses unmetered summarization even when recorded_session_id -> None.
        from prometheus.memory.lcm_summarize import LCMSummarizer
        from prometheus.memory.lcm_types import MessagePart

        monkeypatch.setattr("prometheus.config.ephemeral.recorded_session_id", lambda _sid: None)
        eph_summarizer = LCMSummarizer(raw_prov, model="claude-sonnet-4-6")  # type: ignore[arg-type]
        with pytest.raises(BotBudgetMeterUnavailableError):
            await eph_summarizer.summarize_messages(
                [MessagePart(role="user", content="hi", session_id="bot:compactbot:ephemeral", turn_index=0)],
                session_id="bot:compactbot:ephemeral",
            )
        assert unmetered_calls == 0
        assert eph_summarizer._consecutive_failures == 0

        # 6. Disabled bot compaction returns early in ChatSession._run_lcm_compaction without invoking maybe_compact.
        disabled_bot = create_bot(
            bots_dir,
            _base_bot_payload("offbot", enabled=False),
            env={"ANTHROPIC_API_KEY": "sk-test"},
        )
        calls_before_disabled = summarizer_calls
        off_session = session_mgr.get_or_create(disabled_bot.session_id("web-1"))
        for idx in range(5):
            off_session.add_user_message(f"Off message {idx} " + ("q" * 240))
            if off_session._compaction_tasks:
                await asyncio.gather(*list(off_session._compaction_tasks), return_exceptions=True)
        assert summarizer_calls == calls_before_disabled

        # 7. Interactive-only subscription provider is refused by _BotBudgetProviderProxy.wrap_provider (B-5).
        from prometheus.bots.manifest import BotPlanNotAllowedError
        from prometheus.bots.runner import _BotBudgetProviderProxy

        class _InteractiveSubProvider:
            provider_name = "anthropic"
            billing_mode = "subscription"

        proxy_meter = _BotBudgetProviderProxy(
            None,
            manifest=manifest,
            spend_ledger=ledger,
            run_id="compact-b5",
        )
        with pytest.raises(BotPlanNotAllowedError):
            proxy_meter.wrap_provider(_InteractiveSubProvider())
    finally:
        lcm_engine.close()


@pytest.mark.asyncio
async def test_compaction_meter_bot_id_match_isinstance_errors_and_late_compaction_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compaction requires matching bot_id meter, refuses via BotGuardRefusalError isinstance, and includes late compaction cost in proxy_cost_usd."""
    fastapi = pytest.importorskip("fastapi")

    from prometheus.bots.manifest import BotPlanNotAllowedError
    from prometheus.bots.runner import _BotBudgetProviderProxy
    from prometheus.bots.runtime import BotBudgetExceededError
    from prometheus.engine.agent_loop import LoopContext
    from prometheus.engine.messages import ConversationMessage, TextBlock
    from prometheus.engine.session import SessionManager
    from prometheus.engine.tool_context import (
        BotBudgetMeterUnavailableError,
        BotGuardRefusalError,
        bot_budget_meter_context,
        bot_run_context,
        wrap_provider_for_bot_budget,
    )
    from prometheus.memory.lcm_engine import LCMEngine
    from prometheus.memory.lcm_summarize import LCMSummarizer
    from prometheus.memory.lcm_types import CompactionConfig, MessagePart
    from prometheus.providers.base import (
        ApiMessageCompleteEvent,
        ApiTextDeltaEvent,
        UsageSnapshot,
    )
    from prometheus.web.bots_routes import attach_bridge, register_bots_routes

    # 1. All bot refusal exceptions share BotGuardRefusalError (matched via isinstance, not class name).
    assert issubclass(BotBudgetExceededError, BotGuardRefusalError)
    assert issubclass(BotBudgetMeterUnavailableError, BotGuardRefusalError)
    assert issubclass(BotPlanNotAllowedError, BotGuardRefusalError)

    class _CustomBotRefusal(BotGuardRefusalError):
        pass

    custom_calls = 0

    class _RefusingProv:
        _is_bot_budget_proxy = True

        async def stream_message(self, request: Any) -> Any:
            nonlocal custom_calls
            custom_calls += 1
            raise _CustomBotRefusal("custom subclass refusal")
            if False:  # pragma: no cover
                yield None

    custom_sum = LCMSummarizer(_RefusingProv(), model="claude-sonnet-4-6")  # type: ignore[arg-type]
    with pytest.raises(_CustomBotRefusal):
        await custom_sum.summarize_messages(
            [MessagePart(role="user", content="hello", session_id="owner", turn_index=0)],
            session_id="owner",
        )
    assert custom_calls == 1  # no retries
    assert custom_sum._consecutive_failures == 0  # did not trip breaker

    # 2. Cross-bot meter mismatch: bot B's meter bound while compacting bot A's session MUST bill A (not B).
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    bots_dir = tmp_path / "bots"
    bot_a = create_bot(
        bots_dir,
        _base_bot_payload(
            "bota",
            limits={"spend_daily_usd": 5.0, "max_turns_per_run": 3},
            model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
            routines=[{"id": "r1", "schedule": "*/5 * * * *", "prompt": "Turn " + ("a" * 240), "enabled": True}],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    bot_b = create_bot(
        bots_dir,
        _base_bot_payload(
            "botb",
            limits={"spend_daily_usd": 5.0, "max_turns_per_run": 3},
            model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )

    summarizer_calls = 0

    class _SlowSummarizerProvider:
        provider_name = "anthropic"
        plan = "api"

        async def stream_message(self, request: Any) -> Any:
            nonlocal summarizer_calls
            await asyncio.sleep(0.05)
            summarizer_calls += 1
            yield ApiTextDeltaEvent(text="Delayed summary.")
            yield ApiMessageCompleteEvent(
                message=ConversationMessage(role="assistant", content=[TextBlock(text="Delayed summary.")]),
                stop_reason="end_turn",
                usage=UsageSnapshot(input_tokens=4_000, output_tokens=1_000),
                served_model="claude-sonnet-4-6",
            )

    class _MainProv:
        provider_name = "anthropic"
        plan = "api"

        async def stream_message(self, request: Any) -> Any:
            text = "Reply " + ("r" * 240)
            yield ApiTextDeltaEvent(text=text)
            yield ApiMessageCompleteEvent(
                message=ConversationMessage(role="assistant", content=[TextBlock(text=text)]),
                stop_reason="end_turn",
                usage=UsageSnapshot(input_tokens=500, output_tokens=200),
                served_model="claude-sonnet-4-6",
            )

    lcm_engine = LCMEngine(
        _SlowSummarizerProvider(),  # type: ignore[arg-type]
        config=CompactionConfig(
            context_threshold=60,
            fresh_tail_count=2,
            compaction_batch_size=2,
            summary_model="claude-sonnet-4-6",
        ),
        db_path=tmp_path / "nits_lcm.db",
    )
    session_mgr = SessionManager()
    session_mgr.lcm_engine = lcm_engine

    base_ctx = LoopContext(
        provider=_MainProv(),  # type: ignore[arg-type]
        model="claude-sonnet-4-6",
        system_prompt="owner",
        max_tokens=512,
        cwd=tmp_path,
    )
    bridge = SimpleNamespace(loop_context=base_ctx, session_mgr=session_mgr)
    app = fastapi.FastAPI()
    app.state.ws_bridge = bridge
    app.state.session_mgr = session_mgr
    ledger = BotSpendLedger(db_path=tmp_path / "data" / "nits_spend.db")
    app.state.bot_spend_ledger = ledger
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    attach_bridge(app, bridge)

    try:
        meter_b = _BotBudgetProviderProxy(
            None,
            manifest=bot_b,
            spend_ledger=ledger,
            run_id="wrong-bot-b",
        )
        # Envelope-level guard also rejects bot B's meter for bot A's session.
        with bot_run_context(bot_b.id, unattended=True), bot_budget_meter_context(meter_b):
            with pytest.raises(BotBudgetMeterUnavailableError, match="does not match"):
                wrap_provider_for_bot_budget(_MainProv(), session_id=bot_a.session_id("chat"))

        # Compaction on bot A's session while bot B's meter is bound falls back to factory -> bills A, 0 on B!
        sess_a = session_mgr.get_or_create(bot_a.session_id("cross-check"))
        with bot_run_context(bot_b.id, unattended=True), bot_budget_meter_context(meter_b):
            for idx in range(5):
                sess_a.add_user_message(f"Msg {idx} " + ("m" * 240))
                if sess_a._compaction_tasks:
                    await asyncio.gather(*list(sess_a._compaction_tasks), return_exceptions=True)
        assert ledger.spent_today(bot_a.id) > 0.0
        assert ledger.spent_today(bot_b.id) == 0.0
        assert ledger.recent_entries(bot_b.id) == []

        # Without a factory, cross-bot mismatch refuses compaction completely (0 new summarizer calls).
        calls_before_nofactory = summarizer_calls
        sess_a.set_bot_budget_meter_factory(None)
        with bot_run_context(bot_b.id, unattended=True), bot_budget_meter_context(meter_b):
            sess_a.add_user_message("Extra " + ("e" * 300))
            if sess_a._compaction_tasks:
                await asyncio.gather(*list(sess_a._compaction_tasks), return_exceptions=True)
        assert summarizer_calls == calls_before_nofactory
        assert ledger.spent_today(bot_b.id) == 0.0

        # 3. Late compaction cost is settled and accounted in BotTurnResult.cost_usd / proxy_cost_usd.
        reg = BotRegistry(bots_dir=bots_dir, env={"ANTHROPIC_API_KEY": "sk-test"})
        reg.reload()
        runner = BotRunner(
            registry=reg,
            spend_ledger=ledger,
            env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
            app=app,
        )
        compaction_turn_matched = False
        for _ in range(3):
            spent_before = ledger.spent_today(bot_a.id)
            calls_before = summarizer_calls
            res = await runner.run_routine(bot_a.id, "r1")
            spent_delta = ledger.spent_today(bot_a.id) - spent_before
            if summarizer_calls > calls_before:
                # Reported turn cost includes BOTH the main turn AND the delayed compaction call!
                assert res.cost_usd == pytest.approx(spent_delta, rel=1e-4)
                compaction_turn_matched = True
        assert compaction_turn_matched is True
    finally:
        lcm_engine.close()


async def _slow_compaction_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, summarizer_sleep: float, timeout_s: float):
    """A bot whose routine session crosses the compaction threshold, a summarizer that takes *summarizer_sleep*
    seconds, and a runner whose unattended run timeout is *timeout_s*."""
    fastapi = pytest.importorskip("fastapi")

    from prometheus.engine.agent_loop import LoopContext
    from prometheus.engine.messages import ConversationMessage, TextBlock
    from prometheus.engine.session import SessionManager
    from prometheus.memory.lcm_engine import LCMEngine
    from prometheus.memory.lcm_types import CompactionConfig
    from prometheus.providers.base import ApiMessageCompleteEvent, ApiTextDeltaEvent, UsageSnapshot
    from prometheus.web.bots_routes import attach_bridge, register_bots_routes

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    bots_dir = tmp_path / "bots"
    manifest = create_bot(
        bots_dir,
        _base_bot_payload(
            "slowbot",
            limits={"spend_daily_usd": 5.0, "max_turns_per_run": 3},
            model={"backend": "anthropic", "plan": "api", "model": "claude-sonnet-4-6"},
            routines=[{"id": "r", "schedule": "*/5 * * * *", "prompt": "Summarize status " + ("x" * 240), "enabled": True}],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    counts = {"main": 0, "sum": 0}

    def _provider(key: str, tin: int, tout: int, sleep: float) -> Any:
        class _P:
            provider_name = "anthropic"
            plan = "api"

            async def stream_message(self, request: Any) -> Any:
                counts[key] += 1
                if sleep:
                    await asyncio.sleep(sleep)
                text = "ok " + ("y" * 240)
                yield ApiTextDeltaEvent(text=text)
                yield ApiMessageCompleteEvent(
                    message=ConversationMessage(role="assistant", content=[TextBlock(text=text)]),
                    stop_reason="end_turn",
                    usage=UsageSnapshot(input_tokens=tin, output_tokens=tout),
                    served_model="claude-sonnet-4-6",
                )

        return _P()

    lcm_engine = LCMEngine(
        _provider("sum", 4_000, 1_000, summarizer_sleep),  # type: ignore[arg-type]
        config=CompactionConfig(context_threshold=60, fresh_tail_count=2, compaction_batch_size=2,
                                summary_model="claude-sonnet-4-6"),
        db_path=tmp_path / "lcm.db",
    )
    session_mgr = SessionManager()
    session_mgr.lcm_engine = lcm_engine
    base_ctx = LoopContext(provider=_provider("main", 500, 200, 0.0), model="claude-sonnet-4-6",  # type: ignore[arg-type]
                           system_prompt="owner", max_tokens=512, cwd=tmp_path)
    bridge = SimpleNamespace(loop_context=base_ctx, session_mgr=session_mgr)
    app = fastapi.FastAPI()
    app.state.ws_bridge = bridge
    app.state.session_mgr = session_mgr
    ledger = BotSpendLedger(db_path=tmp_path / "data" / "slow_spend.db")
    app.state.bot_spend_ledger = ledger
    cfg = {"bots": {"unattended_run_timeout_seconds": timeout_s, "attended_run_timeout_seconds": timeout_s}}
    register_bots_routes(app, config_provider=lambda: cfg, bots_dir=tmp_path / "bots")
    attach_bridge(app, bridge)
    reg = BotRegistry(bots_dir=bots_dir, env={"ANTHROPIC_API_KEY": "sk-test"})
    reg.reload()
    runner = BotRunner(registry=reg, spend_ledger=ledger, config_provider=lambda: cfg,
                       env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"}, app=app)
    return manifest, runner, ledger, session_mgr, lcm_engine, counts


@pytest.mark.asyncio
async def test_slow_compaction_does_not_count_against_the_run_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The settle wait for a turn's compaction sits outside the run's wall-clock cap: a finished reply is returned
    even when the summarizer is slower than the cap, and the reported cost still includes the compaction call."""
    manifest, runner, ledger, session_mgr, lcm_engine, counts = await _slow_compaction_world(
        tmp_path, monkeypatch, summarizer_sleep=1.5, timeout_s=1.0
    )
    try:
        compaction_runs = 0
        for _ in range(4):
            before = counts["sum"]
            spent_before = ledger.spent_today(manifest.id)
            res = await runner.run_routine(manifest.id, "r")   # must not raise TimeoutError
            assert res.reply.startswith("ok ")
            if counts["sum"] > before:
                compaction_runs += 1
                assert res.cost_usd == pytest.approx(ledger.spent_today(manifest.id) - spent_before, rel=1e-4)
        assert compaction_runs >= 1, counts
    finally:
        sess = session_mgr.get_or_create(manifest.session_id("routine-r"))
        if sess._compaction_tasks:
            await asyncio.gather(*list(sess._compaction_tasks), return_exceptions=True)
        lcm_engine.close()


@pytest.mark.asyncio
async def test_the_compaction_settle_is_bounded_and_the_compaction_still_finishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A summarizer slower than the settle bound does not hold the turn: the run returns at the bound, and the
    compaction still completes and bills its own ledger row."""
    import time

    from prometheus.bots import runner as runner_mod

    monkeypatch.setattr(runner_mod, "_COMPACTION_SETTLE_SECONDS", 0.2)
    manifest, runner, ledger, session_mgr, lcm_engine, counts = await _slow_compaction_world(
        tmp_path, monkeypatch, summarizer_sleep=1.2, timeout_s=30.0
    )
    try:
        slow_return = None
        for _ in range(4):
            before = counts["sum"]
            t0 = time.monotonic()
            await runner.run_routine(manifest.id, "r")
            elapsed = time.monotonic() - t0
            if counts["sum"] > before:
                slow_return = elapsed
                break
        assert slow_return is not None and slow_return < 1.0, slow_return   # returned at ~0.2s, not 1.2s+
        sess = session_mgr.get_or_create(manifest.session_id("routine-r"))
        if sess._compaction_tasks:
            await asyncio.gather(*list(sess._compaction_tasks), return_exceptions=True)
        rows = [e for e in ledger.recent_entries(manifest.id, limit=50) if e["input_tokens"] == 4_000]
        assert rows, "the compaction call must still be billed after the turn returned"
    finally:
        lcm_engine.close()


@pytest.mark.asyncio
async def test_bot_routine_scheduler_evaluates_cron_in_configured_timezone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BotRoutineScheduler evaluates cron expressions in gateway.cron_timezone (not UTC).

    In winter (EST = UTC-5), ``0 9 * * *`` must NOT fire at 09:00 UTC (04:00 EST) and
    MUST fire at 14:00 UTC (09:00 EST). Invalid timezone config falls back safely to UTC.
    """
    from prometheus.bots import BotRegistry, BotRoutineScheduler, BotRunner, BotSpendLedger, BotTurnExecution, create_bot
    from prometheus.bots.runner import _resolve_routine_tz

    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    bots_dir = tmp_path / "cfg" / "bots"
    create_bot(
        bots_dir,
        _base_bot_payload(
            "tzbot",
            routines=[{"id": "morning", "schedule": "0 9 * * *", "prompt": "morning brief", "enabled": True}],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    reg = BotRegistry(bots_dir)
    ledger = BotSpendLedger(tmp_path / "data" / "spend.db")
    fired: list[str] = []

    async def _exec(_m, session_id: str, prompt: str, _turns: int, _soul: str, **_kw):
        fired.append(f"{session_id}:{prompt}")
        return BotTurnExecution(reply="ok", model="claude-sonnet-4-6")

    cfg = {"gateway": {"cron_timezone": "America/New_York"}}
    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        config_provider=lambda: cfg,
        env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
        turn_executor=_exec,
    )
    sched = BotRoutineScheduler(runner)
    try:
        # Seed at 08:50 UTC (03:50 EST) on Dec 15, 2026
        await sched.tick(now=datetime(2026, 12, 15, 8, 50, 0, tzinfo=timezone.utc), seed_only=True)

        # 09:00 UTC is 04:00 EST — MUST NOT fire
        d_utc_9 = await sched.tick(now=datetime(2026, 12, 15, 9, 0, 10, tzinfo=timezone.utc))
        assert d_utc_9 == []
        assert fired == []

        # 13:59 UTC is 08:59 EST — still MUST NOT fire
        d_est_859 = await sched.tick(now=datetime(2026, 12, 15, 13, 59, 30, tzinfo=timezone.utc))
        assert d_est_859 == []

        # 14:00 UTC is 09:00 EST — MUST fire exactly once
        d_est_900 = await sched.tick(now=datetime(2026, 12, 15, 14, 0, 10, tzinfo=timezone.utc))
        assert len(d_est_900) == 1
        assert d_est_900[0]["status"] == "dispatched"
        drained = await sched.drain(timeout=5.0)
        assert len(drained) == 1 and drained[0]["status"] == "completed"
        assert len(fired) == 1
        assert fired[0].startswith("bot:tzbot:routine-morning:[Current local date/time: 2026-12-15 09:00 EST (America/New_York)]")
        assert fired[0].endswith("morning brief")

        # Invalid timezone falls back cleanly to UTC without crashing
        assert _resolve_routine_tz({"gateway": {"cron_timezone": "Not/A_Real_Zone"}}) == timezone.utc
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_bot_routine_ticks_on_different_days_write_distinct_dated_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persistent routine sessions receive the current local date/time (gateway.cron_timezone)
    on every tick so consecutive days write distinct dated files instead of reusing a stale date."""
    import re

    from prometheus.bots import BotRegistry, BotRoutineScheduler, BotRunner, BotSpendLedger, BotTurnExecution, create_bot

    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    bots_dir = tmp_path / "cfg" / "bots"
    create_bot(
        bots_dir,
        _base_bot_payload(
            "dailybot",
            routines=[
                {
                    "id": "daily-report",
                    "schedule": "0 9 * * *",
                    "prompt": "Write today's report to reports/report-YYYY-MM-DD.md",
                    "enabled": True,
                },
                {
                    "id": "evening-check",
                    "schedule": "30 21 * * *",
                    "prompt": "Write evening check to reports/evening-YYYY-MM-DD.md",
                    "enabled": True,
                },
            ],
        ),
        env={"ANTHROPIC_API_KEY": "sk-test"},
    )
    reg = BotRegistry(bots_dir)
    ledger = BotSpendLedger(tmp_path / "data" / "spend.db")
    session_messages: dict[str, list[str]] = {}
    written_files: list[Path] = []

    async def _writing_exec(manifest, session_id: str, prompt: str, _turns: int, _soul: str, **_kw):
        # Simulate a persistent routine session accumulating messages across ticks.
        msgs = session_messages.setdefault(session_id, [])
        msgs.append(prompt)
        latest = msgs[-1]
        m = re.search(r"\[Current local date/time:\s*(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2})[^\]]*\]", latest)
        assert m is not None, f"routine tick message missing local date/time header: {latest!r}"
        day_str, time_str = m.group(1), m.group(2)
        prefix = "evening" if "evening" in latest else "report"
        reports_dir = manifest.workspace / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        out_file = reports_dir / f"{prefix}-{day_str}.md"
        out_file.write_text(f"run={len(msgs)} date={day_str} time={time_str}\n", encoding="utf-8")
        written_files.append(out_file)
        return BotTurnExecution(reply=f"wrote {out_file.name}", model="claude-sonnet-4-6")

    cfg = {"gateway": {"cron_timezone": "America/New_York"}}
    runner = BotRunner(
        registry=reg,
        spend_ledger=ledger,
        config_provider=lambda: cfg,
        env_provider=lambda: {"ANTHROPIC_API_KEY": "sk-test"},
        turn_executor=_writing_exec,
    )
    sched = BotRoutineScheduler(runner)
    try:
        # Seed before Day 1 09:00 EST (13:50 UTC = 08:50 EST on Dec 15)
        await sched.tick(now=datetime(2026, 12, 15, 13, 50, 0, tzinfo=timezone.utc), seed_only=True)

        # Day 1 tick: 2026-12-15 09:00 EST (14:00:10 UTC)
        d1 = await sched.tick(now=datetime(2026, 12, 15, 14, 0, 10, tzinfo=timezone.utc), wait=True)
        assert len(d1) == 1 and d1[0]["routine_id"] == "daily-report" and d1[0]["status"] == "completed"

        # Evening tick across UTC midnight: 2026-12-16 02:30:10 UTC == 2026-12-15 21:30 EST
        d_eve = await sched.tick(now=datetime(2026, 12, 16, 2, 30, 10, tzinfo=timezone.utc), wait=True)
        assert len(d_eve) == 1 and d_eve[0]["routine_id"] == "evening-check" and d_eve[0]["status"] == "completed"

        # Day 2 tick: 2026-12-16 09:00 EST (14:00:10 UTC) on the SAME persistent routine session
        d2 = await sched.tick(now=datetime(2026, 12, 16, 14, 0, 10, tzinfo=timezone.utc), wait=True)
        assert len(d2) == 1 and d2[0]["routine_id"] == "daily-report" and d2[0]["status"] == "completed"

        ws_reports = bots_dir / "dailybot" / "workspace" / "reports"
        f_day1 = ws_reports / "report-2026-12-15.md"
        f_day2 = ws_reports / "report-2026-12-16.md"
        f_eve = ws_reports / "evening-2026-12-15.md"

        assert f_day1.is_file()
        assert f_day2.is_file()
        assert f_eve.is_file()
        assert not (ws_reports / "evening-2026-12-16.md").exists()
        assert f_day1.read_text(encoding="utf-8") == "run=1 date=2026-12-15 time=09:00\n"
        assert f_day2.read_text(encoding="utf-8") == "run=2 date=2026-12-16 time=09:00\n"
        assert f_eve.read_text(encoding="utf-8") == "run=1 date=2026-12-15 time=21:30\n"
        assert len(session_messages["bot:dailybot:routine-daily-report"]) == 2
        assert "2026-12-15 09:00 EST (America/New_York)" in session_messages["bot:dailybot:routine-daily-report"][0]
        assert "2026-12-16 09:00 EST (America/New_York)" in session_messages["bot:dailybot:routine-daily-report"][1]
    finally:
        ledger.close()

