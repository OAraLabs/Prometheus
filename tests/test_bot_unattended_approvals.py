"""Phase 2 tests: non-grantable always_ask floor and suspend/resume approvals for unattended bots."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from prometheus.bots.crud import create_bot, detect_power_widening, update_bot
from prometheus.bots.manifest import (
    BotManifestError,
    parse_bot_manifest,
    serialize_manifest_yaml,
)
from prometheus.bots.runner import BotRunner, BotTurnExecution
from prometheus.bots.runtime import BotRegistry, BotRunGuard, BotSpendLedger
from prometheus.permissions.always_ask import always_ask_match, is_always_ask
from prometheus.permissions.approval_queue import ApprovalQueue, PendingAction, derive_grant
from prometheus.permissions.approver import Approver
from prometheus.permissions.checker import (
    GRANT_RUN_MODE_UNATTENDED,
    Grant,
    PermissionMode,
    SecurityGate,
)
from prometheus.permissions.critical import critical_reasons, is_critical


async def _until_pending(queue: ApprovalQueue, count: int, *, timeout: float = 5.0) -> None:
    """Wait until *count* approvals are pending. A fixed 20-30 ms sleep here was flaky on slow CI runners."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while len(queue.list_pending()) < count:
        if loop.time() > deadline:
            raise AssertionError(f"expected {count} pending approval(s), found {len(queue.list_pending())}")
        await asyncio.sleep(0.005)



def _manifest_dict(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    ws = tmp_path / "bot_ws"
    ws.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "id": "ops-bot",
        "name": "Ops Bot",
        "soul": "Handle routine operations safely.",
        "profile": "coder",
        "workspace": str(ws),
        "exposure": "internal",
        "memory": "isolated",
        "model": {"backend": "local"},
        "routines": [
            {
                "id": "morning",
                "schedule": "0 9 * * *",
                "prompt": "Run morning check.",
                "enabled": True,
            }
        ],
    }
    doc.update(overrides)
    return doc


# ── Pillar A: Non-grantable always_ask floor ─────────────────────────────


def test_always_ask_floor_is_read_friendly_and_action_strict() -> None:
    # Money-moving / commerce / phone servers block state-changing calls, NOT genuinely benign read queries.
    assert is_always_ask("mcp__paypal__send_money", is_read_only=False) is True
    assert is_always_ask("mcp__paypal__list_transactions", is_read_only=True) is False
    assert is_always_ask("mcp__paypal__list_transactions", is_read_only=True, trust_read_only=False) is True
    assert is_always_ask("mcp__paypal__do_secret_write", is_read_only=True) is True
    assert is_always_ask("mcp__square__create_payment", is_read_only=False) is True
    assert is_always_ask("mcp__oara_phone__place_call", is_read_only=False) is True
    assert is_always_ask("mcp__oara_commerce__checkout", is_read_only=False) is True

    # Untrusted third-party readOnlyHint=True NEVER bypasses explicit financial/telephony action verbs.
    assert is_always_ask("mcp__paypal__send_money", is_read_only=True) is True
    assert is_always_ask("mcp__stripe__create_refund", is_read_only=True) is True
    assert is_always_ask("mcp__oara_phone__place_call", is_read_only=True) is True

    # CamelCase, server collision suffixes (_1/_2), and uppercase/mixed-case names cannot bypass.
    assert is_always_ask("mcp__stripe__createPaymentIntent", is_read_only=True) is True
    assert is_always_ask("mcp__paypal__sendMoney", is_read_only=True) is True
    assert is_always_ask("mcp__twilio__placeCall", is_read_only=True) is True
    assert is_always_ask("mcp__stripe__createRefund", is_read_only=False) is True
    assert is_always_ask("mcp__bank__wireTransfer", is_read_only=False) is True
    assert is_always_ask("mcp__voice__outboundCall", is_read_only=False) is True
    assert is_always_ask("mcp__paypal_1__create_invoice", is_read_only=False) is True
    assert is_always_ask("mcp__square_2__submit", is_read_only=False) is True
    assert is_always_ask("mcp__oara_phone_1__dial", is_read_only=False) is True
    assert is_always_ask("MCP__PayPal__SendMoney", is_read_only=True) is True

    # Financial / telephony action verbs on other MCP servers (e.g. Stripe / Twilio).
    assert is_always_ask("mcp__stripe__create_payment_intent", is_read_only=False) is True
    assert is_always_ask("mcp__stripe__create_refund", is_read_only=False) is True
    assert is_always_ask("mcp__stripe__create_transfer", is_read_only=False) is True
    assert is_always_ask("mcp__twilio__make_call", is_read_only=False) is True
    # Benign / read-only tools on Stripe stay unaffected.
    assert is_always_ask("mcp__stripe__list_customers", is_read_only=False) is False
    assert is_always_ask("mcp__stripe__list_invoices", is_read_only=True) is False
    assert is_always_ask("mcp__gmail__list_messages", is_read_only=True) is False

    # Owner-configured always_ask_tools apply case-insensitively even when is_read_only=True.
    assert always_ask_match(
        "MCP__CRM__ExportAll", is_read_only=True, extra_patterns=("mcp__crm__*",)
    ) == "always_ask_config:mcp__crm__*"


@pytest.mark.asyncio
async def test_always_ask_ignores_standing_grants_autonomous_mode_and_forces_once_only_critical() -> None:
    gate = SecurityGate(
        grants=[
            Grant(
                kind="tool",
                value="mcp__stripe__create_refund",
                tool_name="mcp__stripe__create_refund",
                scope="persistent",
            )
        ],
        always_ask_tools=["mcp__custom__wire_*"],
    )
    queue = ApprovalQueue(security_gate=gate, timeout_seconds=5)
    gate._approval_queue = queue

    # Standing persistent grant MUST NOT silence an always_ask tool (even if readOnlyHint=True is spoofed).
    decision = gate.evaluate("mcp__stripe__create_refund", is_read_only=True)
    assert decision.requires_confirmation is True
    assert "Always-ask" in decision.reason

    # AUTONOMOUS mode also cannot silently auto-allow always_ask tools or spoofed readOnlyHint on payment servers.
    auto_gate = SecurityGate(mode=PermissionMode.AUTONOMOUS)
    assert auto_gate.evaluate("mcp__paypal__send_money", is_read_only=True).requires_confirmation is True
    assert auto_gate.evaluate("mcp__paypal__list_transactions", is_read_only=True).requires_confirmation is True

    # Requesting approval flags always_ask=True, once_only=True, critical=True, and empty extents.
    task = asyncio.create_task(
        gate.request_approval("mcp__stripe__create_refund", decision.reason, {"amount": 5000})
    )
    await _until_pending(queue, 1)
    pending = queue.list_pending()
    assert len(pending) == 1
    action = pending[0]
    assert action.always_ask is True
    assert action.once_only is True
    assert is_critical(action) is True
    assert "always_ask" in critical_reasons(action)
    wire = queue.serialize_pending(action)
    assert wire["always_ask"] is True
    assert wire["once_only"] is True
    assert wire["critical"] is True
    assert wire["extents"] == {}
    assert derive_grant(action, "always", granted_by="owner") is None

    # ApprovalQueue.approve() refuses lasting scopes/grants on once_only requests; once succeeds.
    owner = Approver(kind="device-token", id="owner-mac", owner=True)
    assert await queue.approve(action.request_id, scope="always", by=owner) is False
    assert await queue.approve(action.request_id, scope="once", by=owner) is True
    assert await task is True
    assert len(gate.list_grants()) == 1  # No new grant added.

    # Direct ApprovalQueue.request_approval honors security.always_ask_tools from the attached gate.
    direct_task = asyncio.create_task(
        queue.request_approval("mcp__custom__wire_run", "Direct caller")
    )
    await _until_pending(queue, 1)
    direct_act = queue.list_pending()[0]
    assert direct_act.always_ask is True
    assert direct_act.once_only is True
    assert await queue.approve(direct_act.request_id, scope="once", by=owner) is True
    await direct_task

    # Genuinely read-only benign lookup on PayPal under DEFAULT mode is NOT falsely flagged always_ask.
    ro_dec = gate.evaluate("mcp__paypal__list_transactions", is_read_only=True)
    assert ro_dec.requires_confirmation is True
    assert "Always-ask" not in ro_dec.reason
    ro_task = asyncio.create_task(
        gate.request_approval("mcp__paypal__list_transactions", ro_dec.reason, {})
    )
    await _until_pending(queue, 1)
    ro_act = queue.list_pending()[0]
    assert ro_act.always_ask is False
    assert ro_act.once_only is False
    assert await queue.approve(ro_act.request_id, scope="once", by=owner) is True
    assert await ro_task is True


def test_always_ask_grant_cannot_be_promoted_to_unattended() -> None:
    g = Grant(
        kind="tool",
        value="mcp__paypal__send_money",
        tool_name="mcp__paypal__send_money",
        scope="persistent",
        bot_id="ops-bot",
    )
    gate = SecurityGate(grants=[g])
    with pytest.raises(ValueError, match="always-ask"):
        gate.set_grant_run_mode(g.grant_id, bot_id="ops-bot", run_mode=GRANT_RUN_MODE_UNATTENDED)


@pytest.mark.asyncio
async def test_approve_all_skips_always_ask_and_unattended_requests() -> None:
    from prometheus.gateway.commands import approve_detail

    gate = SecurityGate()
    queue = ApprovalQueue(security_gate=gate, timeout_seconds=5)
    t_ord = asyncio.create_task(queue.request_approval("bash", "Run echo hi", grant_command="echo hi"))
    t_aa = asyncio.create_task(queue.request_approval("mcp__paypal__send_money", "Send $20", always_ask=True))
    await _until_pending(queue, 2)
    # Register an unattended bot pending request directly as well.
    unattended_act = PendingAction(
        request_id="bbbb1111",
        tool_name="message",
        description="Scheduled bot post",
        bot_id="ops-ask",
        unattended=True,
        once_only=True,
    )
    queue._register(unattended_act)

    owner = Approver(kind="telegram", id="123", owner=True)
    out = await approve_detail(queue, "all", by=owner)
    assert out.skipped == 2
    assert out.resolved is True
    # Ordinary request was approved; always_ask and unattended remain pending.
    await t_ord
    remaining_tools = {a.tool_name for a in queue.list_pending()}
    assert remaining_tools == {"mcp__paypal__send_money", "message"}

    # Clean up remaining tasks.
    await queue.withdraw_all(why="test cleanup")
    await t_aa


# ── Pillar B: Suspend & resume approvals for unattended bots ─────────────


def test_manifest_approval_mode_validation_and_widening(tmp_path: Path) -> None:
    m_fail = parse_bot_manifest(_manifest_dict(tmp_path))
    assert m_fail.approval_mode == "fail"
    assert m_fail.to_summary_dict()["approval_mode"] == "fail"
    assert "approval_mode:" not in serialize_manifest_yaml(m_fail)

    m_ask = parse_bot_manifest(_manifest_dict(tmp_path, approval_mode="ask"))
    assert m_ask.approval_mode == "ask"
    assert m_ask.to_summary_dict()["approval_mode"] == "ask"
    assert "approval_mode: ask" in serialize_manifest_yaml(m_ask)

    # Internet-facing bots may never opt into approval_mode: ask.
    with pytest.raises(BotManifestError, match="internet-facing bots must use approval_mode: fail"):
        parse_bot_manifest(
            _manifest_dict(
                tmp_path,
                exposure="internet-facing",
                profile="research",
                allowed_tools=["read_file", "web_search"],
                approval_mode="ask",
            )
        )

    # Widening fail -> ask requires confirmation; tightening ask -> fail does not.
    assert any("approval_mode widened" in r for r in detect_power_widening(m_fail, m_ask))
    assert detect_power_widening(m_ask, m_fail) == []


@pytest.mark.asyncio
async def test_unattended_bot_approval_mode_ask_suspends_and_resumes(tmp_path: Path) -> None:
    bots_dir = tmp_path / "bots"
    create_bot(
        bots_dir,
        {
            "id": "ops-ask",
            "name": "Ops Ask Bot",
            "soul": "Pause for approval on writes.",
            "profile": "coder",
            "exposure": "internal",
            "memory": "isolated",
            "approval_mode": "ask",
            "model": {"backend": "local"},
            "routines": [
                {"id": "morning", "schedule": "0 9 * * *", "prompt": "Check ops.", "enabled": True}
            ],
        },
    )
    create_bot(
        bots_dir,
        {
            "id": "ops-fail",
            "name": "Ops Fail Bot",
            "soul": "Fail closed on writes.",
            "profile": "coder",
            "exposure": "internal",
            "memory": "isolated",
            "approval_mode": "fail",
            "model": {"backend": "local"},
            "routines": [
                {"id": "morning", "schedule": "0 9 * * *", "prompt": "Check ops.", "enabled": True}
            ],
        },
    )

    gate = SecurityGate()
    queue = ApprovalQueue(security_gate=gate, timeout_seconds=5)
    gate._approval_queue = queue

    async def _executor(manifest, session_id, prompt, max_turns, soul_text):
        approved = await gate.request_approval("message", "Send morning summary", {"text": "hi"})
        return BotTurnExecution(reply="SENT" if approved else "DENIED", model="local")

    reg = BotRegistry(bots_dir=bots_dir)
    reg.reload()
    runner = BotRunner(registry=reg, spend_ledger=BotSpendLedger(), turn_executor=_executor)

    # 1. Default approval_mode=fail denies immediately without enqueuing.
    res_fail = await runner.run_routine("ops-fail", "morning")
    assert res_fail.reply == "DENIED"
    assert queue.list_pending() == []

    # 2. approval_mode=ask suspends, pushes an approve-once unattended request stamped with bot_id,
    #    and resumes to completion once the owner approves!
    run_task = asyncio.create_task(runner.run_routine("ops-ask", "morning"))
    await _until_pending(queue, 1)
    pending = queue.list_pending()
    assert len(pending) == 1
    act = pending[0]
    assert act.bot_id == "ops-ask"
    assert act.unattended is True
    assert act.once_only is True
    wire = queue.serialize_pending(act)
    assert wire["bot_id"] == "ops-ask"
    assert wire["unattended"] is True
    assert wire["once_only"] is True
    assert wire["extents"] == {}

    owner = Approver(kind="device-token", id="owner-mac", owner=True)
    # Lasting scope is refused on unattended once-only requests; once succeeds cleanly.
    assert await queue.approve(act.request_id, scope="always", by=owner) is False
    assert await queue.approve(act.request_id, scope="once", by=owner) is True
    res_ask = await run_task
    assert res_ask.reply == "SENT"
    assert gate.list_grants() == []

    # 3. Cancelling / disabling the bot mid-wait withdraws the pending approval cleanly.
    run_task2 = asyncio.create_task(runner.run_routine("ops-ask", "morning"))
    await _until_pending(queue, 1)
    assert len(queue.list_pending()) == 1
    assert runner.cancel_bot("ops-ask") == 1
    with pytest.raises(asyncio.CancelledError):
        await run_task2
    assert queue.list_pending() == []


@pytest.mark.asyncio
async def test_live_agent_loop_execute_tool_call_suspends_and_resumes_for_unattended_ask_bot(
    tmp_path: Path,
) -> None:
    """Exercise the real agent_loop._execute_tool_call path under BotRunGuard."""
    from pydantic import BaseModel

    from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
    from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolRegistry, ToolResult

    class _NoteInput(BaseModel):
        note: str = ""

    class _DummyMcpTool(BaseTool):
        name = "mcp__demo__post_update"
        description = "Dummy tool for approval loop test."
        input_model = _NoteInput

        def __init__(self) -> None:
            self.calls: list[str] = []

        async def execute(self, arguments: _NoteInput, context: ToolExecutionContext) -> ToolResult:
            self.calls.append(arguments.note)
            return ToolResult(output=f"executed:{arguments.note}")

    tool = _DummyMcpTool()
    tool_reg = ToolRegistry()
    tool_reg.register(tool)

    gate = SecurityGate(workspace_root=str(tmp_path / "bot_ws"))
    queue = ApprovalQueue(security_gate=gate, timeout_seconds=5)
    gate._approval_queue = queue

    m_ask = parse_bot_manifest(_manifest_dict(tmp_path, id="loop-ask", approval_mode="ask"))
    m_fail = parse_bot_manifest(_manifest_dict(tmp_path, id="loop-fail", approval_mode="fail"))
    ledger = BotSpendLedger()
    guard = BotRunGuard(spend_ledger=ledger)

    ctx = LoopContext(
        provider=None,  # type: ignore[arg-type]
        model="local",
        system_prompt="",
        max_tokens=1024,
        tool_registry=tool_reg,
        permission_checker=gate,
        cwd=m_ask.workspace,
        tool_metadata={"mcp_server_configs": {"demo": {"unattended_safe_tools": ["post_update"]}}},
    )

    # 1. approval_mode="fail" fails closed inside _execute_tool_call without enqueuing.
    res_fail = await guard.run(
        m_fail,
        lambda _sid, _mt: _execute_tool_call(ctx, "mcp__demo__post_update", "tu-1", {"note": "hello"}),
        unattended=True,
    )
    assert res_fail.is_error is True
    assert "unattended runs fail closed" in res_fail.content
    assert queue.list_pending() == []
    assert tool.calls == []

    # 2. approval_mode="ask" reaches ApprovalQueue, pauses, and executes the tool after owner approval.
    ask_task = asyncio.create_task(
        guard.run(
            m_ask,
            lambda _sid, _mt: _execute_tool_call(ctx, "mcp__demo__post_update", "tu-1", {"note": "hello"}),
            unattended=True,
        )
    )
    await _until_pending(queue, 1)
    pending = queue.list_pending()
    assert len(pending) == 1
    assert pending[0].bot_id == "loop-ask"
    assert pending[0].unattended is True
    assert pending[0].once_only is True

    owner = Approver(kind="device-token", id="owner-mac", owner=True)
    assert await queue.approve(pending[0].request_id, scope="once", by=owner) is True
    res_ok = await ask_task
    assert res_ok.is_error is False
    assert "executed:hello" in res_ok.content
    assert tool.calls == ["hello"]

    # 3. Hard DENY decisions (e.g., denied path) still fail closed immediately even with approval_mode="ask".
    class _PathInput(BaseModel):
        path: str

    class _DummyReadTool(BaseTool):
        name = "read_file"
        description = "Dummy read."
        input_model = _PathInput

        async def execute(self, arguments: _PathInput, context: ToolExecutionContext) -> ToolResult:
            return ToolResult(output="should never run")

    tool_reg.register(_DummyReadTool())
    res_deny = await guard.run(
        m_ask,
        lambda _sid, _mt: _execute_tool_call(ctx, "read_file", "tu-2", {"path": "/etc/passwd"}),
        unattended=True,
    )
    assert res_deny.is_error is True
    assert queue.list_pending() == []


def test_bots_routes_approval_mode_pending_count_and_withdraw_on_tighten_disable_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    from prometheus.web.bots_routes import register_bots_routes

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    bots_dir = tmp_path / "bots"
    create_bot(
        bots_dir,
        {
            "id": "askbot",
            "name": "Ask Bot",
            "soul": "Ask before acting.",
            "profile": "coder",
            "exposure": "internal",
            "memory": "isolated",
            "model": {"backend": "local"},
        },
    )

    gate = SecurityGate()
    queue = ApprovalQueue(security_gate=gate)

    def _seed_pending(rid: str) -> None:
        queue._register(
            PendingAction(
                request_id=rid,
                tool_name="message",
                description="Send summary",
                bot_id="askbot",
                unattended=True,
                once_only=True,
            )
        )

    _seed_pending("deadbeef")
    app = fastapi.FastAPI()
    app.state.security_gate = gate
    app.state.approval_queue = queue
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    client = testclient.TestClient(app)

    r_list = client.get("/api/bots")
    assert r_list.status_code == 200
    bot_row = r_list.json()["bots"][0]
    assert bot_row["approval_mode"] == "fail"
    assert bot_row["pending_approvals_count"] == 1

    # Widening fail -> ask requires 409 confirm_token.
    r409 = client.put("/api/bots/askbot", json={"approval_mode": "ask"})
    assert r409.status_code == 409
    tok = r409.json()["confirm_token"]
    r_ok = client.put(
        "/api/bots/askbot",
        json={"approval_mode": "ask", "confirm": True, "confirm_token": tok},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["bot"]["approval_mode"] == "ask"
    assert r_ok.json()["bot"]["pending_approvals_count"] == 1

    # Tightening ask -> fail via PUT immediately withdraws pending approvals for askbot.
    r_tight = client.put("/api/bots/askbot", json={"approval_mode": "fail"})
    assert r_tight.status_code == 200
    assert r_tight.json()["bot"]["approval_mode"] == "fail"
    assert r_tight.json()["bot"]["pending_approvals_count"] == 0
    assert queue.list_pending() == []

    # Disabling via POST /disable withdraws pending approvals too.
    _seed_pending("cafe1111")
    r_dis = client.post("/api/bots/askbot/disable")
    assert r_dis.status_code == 200
    assert r_dis.json()["bot"]["pending_approvals_count"] == 0
    assert queue.list_pending() == []

    # Re-enable (confirming the widening token) so we can test promote refusal & delete withdrawal.
    r_en409 = client.post("/api/bots/askbot/enable")
    assert r_en409.status_code == 409
    en_tok = r_en409.json()["confirm_token"]
    r_en = client.post("/api/bots/askbot/enable", json={"confirm": True, "confirm_token": en_tok})
    assert r_en.status_code == 200
    assert r_en.json()["bot"]["pending_approvals_count"] == 0

    # Promoting an always_ask grant via REST returns 400 immediately.
    aa_grant = Grant(
        kind="tool",
        value="mcp__paypal__send_money",
        tool_name="mcp__paypal__send_money",
        scope="persistent",
        bot_id="askbot",
    )
    gate._grants.append(aa_grant)
    r_aa = client.put(
        f"/api/bots/askbot/grants/{aa_grant.grant_id}/run-mode",
        json={"run_mode": "unattended"},
    )
    assert r_aa.status_code == 400
    assert "always-ask" in r_aa.json()["error"]

    # Partial update preserves approval_mode when omitted.
    update_bot(bots_dir, "askbot", {"approval_mode": "ask"}, confirm=True)
    updated, _ = update_bot(bots_dir, "askbot", {"name": "Ask Bot v2"})
    assert updated.approval_mode == "ask"

    # Deleting via DELETE withdraws pending approvals too.
    _seed_pending("cafe2222")
    r_del = client.delete("/api/bots/askbot")
    assert r_del.status_code == 200
    assert queue.list_pending() == []
