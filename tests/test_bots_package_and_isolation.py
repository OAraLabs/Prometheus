"""Tests for Phase 3 Bots package and isolation boundaries (WP-X.48).

Verifies every v1.1 security and isolation invariant:
  B-1  Per-bot Grant scoping (no bleed between owner, bot A, and bot B)
  B-2  Memory & wiki isolation across MemoryExtractor and WikiCompiler
  B-3  Internet-facing exposure refuses memory: read_main
  B-4  Additive-only extra_critical rules (cannot remove built-in/owner critical rules)
  B-5  Unattended-eligible model & plan guard (refuses TERMS_INTERACTIVE plans)
  B-6  No bot-to-bot messaging in v1 + Pause Everything stops/cancels bots + spend/turn limits
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from prometheus.bots import (
    BotBudgetExceededError,
    BotManifestError,
    BotMessagingRefusedError,
    BotModelSpec,
    BotRegistry,
    BotRunGuard,
    BotSpendLedger,
    assert_no_bot_to_bot_message,
    check_unattended_plan_eligibility,
    load_bot_manifest,
    parse_bot_manifest,
)
from prometheus.engine import pause as engine_pause
from prometheus.engine.tool_context import RUN_SESSION, bot_run_context
from prometheus.memory.extractor import MemoryExtractor
from prometheus.memory.session_kind import (
    bot_id_from_session,
    bot_session_id,
    is_bot_session,
    is_machine_session,
)
from prometheus.memory.store import MemoryStore
from prometheus.memory.wiki_compiler import WikiCompiler
from prometheus.permissions.approval_queue import (
    ApprovalQueue,
    PendingAction,
    derive_grant,
)
from prometheus.permissions.checker import (
    Grant,
    SecurityGate,
)
from prometheus.permissions.critical import CriticalRules, is_critical
from prometheus.tools.base import ToolExecutionContext
from prometheus.tools.builtin.sessions_send import SessionsSendInput, SessionsSendTool


def _valid_manifest_data(workspace: Path, **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "curator",
        "name": "Feed Curator",
        "soul": "./SOUL.md",
        "profile": "research",
        "deployment": "light",
        "exposure": "internal",
        "memory": "isolated",
        "workspace": str(workspace),
        "model": {"backend": "ollama", "model": "qwen3:32b"},
        "routines": [
            {
                "id": "morning-pass",
                "schedule": "0 8 * * *",
                "prompt": "Summarize new items.",
            }
        ],
        "limits": {"spend_daily_usd": 3.5, "max_turns_per_run": 12},
        "extra_critical": {"tools": ["custom_publish"], "commands": ["custom-deploy"]},
    }
    data.update(overrides)
    return data


# ---------------------------------------------------------------------------
# Session naming hygiene
# ---------------------------------------------------------------------------


def test_bot_session_naming_and_machine_separation() -> None:
    sid = bot_session_id("news-curator", "morning")
    assert sid == "bot:news-curator:morning"
    assert is_bot_session(sid) is True
    assert bot_id_from_session(sid) == "news-curator"
    # Bot sessions are ongoing personas, NOT disposable eval/smoke chatter.
    assert is_machine_session(sid) is False
    # Malformed bot: prefix still fails closed as is_bot_session=True.
    assert is_bot_session("bot:INVALID SPACE") is True
    assert bot_id_from_session("bot:INVALID SPACE") is None
    assert is_bot_session("desktop:abc") is False
    assert bot_id_from_session("desktop:abc") is None


# ---------------------------------------------------------------------------
# B-1: Per-bot grant isolation
# ---------------------------------------------------------------------------


def test_b1_grants_are_strictly_scoped_per_bot(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = tmp_path / "outside.txt"
    target.write_text("hello", encoding="utf-8")

    gate = SecurityGate(
        workspace_root=str(workspace),
    )

    # 1. Owner unscoped grant allows owner runs, NEVER bot runs.
    owner_grant = Grant(
        kind="path_prefix",
        value=str(target.resolve()),
        tool_name="write_file",
        scope="persistent",
        widened=False,
        bot_id=None,
    )
    gate.add_grant(owner_grant)

    owner_dec = gate.evaluate("write_file", file_path=str(target), is_read_only=False, path_is_write=True)
    assert owner_dec.action == "ALLOW"

    with bot_run_context("bot-a"):
        bot_a_dec = gate.evaluate("write_file", file_path=str(target), is_read_only=False, path_is_write=True)
    assert bot_a_dec.action == "APPROVE"

    # 2. Bot A grant allows ONLY bot-a (not bot-b, not owner).
    bot_a_grant = Grant(
        kind="path_prefix",
        value=str(target.resolve()),
        tool_name="write_file",
        scope="until_restart",
        widened=False,
        bot_id="bot-a",
    )
    gate.add_grant(bot_a_grant)
    # add_grant must NOT collapse owner_grant and bot_a_grant into one entry.
    assert len(gate.list_grants()) == 2

    with bot_run_context("bot-a"):
        assert gate.evaluate("write_file", file_path=str(target), is_read_only=False, path_is_write=True).action == "ALLOW"

    with bot_run_context("bot-b"):
        assert gate.evaluate("write_file", file_path=str(target), is_read_only=False, path_is_write=True).action == "APPROVE"

    # Also isolated when scoped purely via RUN_SESSION = bot:bot-b:main.
    tok = RUN_SESSION.set("bot:bot-b:main")
    try:
        assert gate.evaluate("write_file", file_path=str(target), is_read_only=False, path_is_write=True).action == "APPROVE"
    finally:
        RUN_SESSION.reset(tok)

    # 3. Bot-only grant must NEVER allow an owner chat.
    gate_bot_only = SecurityGate(workspace_root=str(workspace))
    gate_bot_only.add_grant(bot_a_grant)
    assert gate_bot_only.evaluate("write_file", file_path=str(target), is_read_only=False, path_is_write=True).action == "APPROVE"


def test_b1_derive_grant_and_config_roundtrip_preserve_bot_id(tmp_path: Path) -> None:
    target = tmp_path / "draft.md"
    target.write_text("x", encoding="utf-8")

    bot_action = PendingAction(
        request_id="req-bot-1",
        tool_name="write_file",
        description="write draft.md",
        grant_file_path=str(target),
        session_id="bot:curator:main",
    )
    bot_grant = derive_grant(bot_action, verb="always")
    assert bot_grant is not None
    assert bot_grant.bot_id == "curator"
    assert "[bot:curator]" in bot_grant.describe()

    dumped = bot_grant.to_config_dict()
    assert dumped["bot_id"] == "curator"
    restored = Grant.from_config_dict(dumped)
    assert restored is not None
    assert restored.bot_id == "curator"

    owner_action = PendingAction(
        request_id="req-owner-1",
        tool_name="write_file",
        description="write draft.md",
        grant_file_path=str(target),
        session_id="desktop:owner-chat",
    )
    owner_grant = derive_grant(owner_action, verb="always")
    assert owner_grant is not None
    assert owner_grant.bot_id is None
    assert "bot_id" not in owner_grant.to_config_dict()


# ---------------------------------------------------------------------------
# B-2: Memory & wiki isolation through MemoryExtractor and WikiCompiler
# ---------------------------------------------------------------------------


class _RecordingProvider:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def stream_message(self, request: Any) -> Any:
        msgs = getattr(request, "messages", [])
        text = "\n".join(str(getattr(m, "content", m)) for m in msgs)
        self.calls.append(text)
        yield SimpleNamespace(type="text_delta", text="[]")


class _FakeConvStore:
    def __init__(self, parts: list[SimpleNamespace]) -> None:
        self._parts = parts

    def max_rowid_all(self) -> int:
        return 0

    def messages_after_id(
        self,
        since_row_id: int,
        *,
        limit: int = 500,
        session_id: str | None = None,
        include_compacted: bool = False,
        exclude_tombstoned: bool = True,
    ) -> list[SimpleNamespace]:
        rows = [p for p in self._parts if p.row_id > since_row_id]
        if session_id is not None:
            rows = [p for p in rows if p.session_id == session_id]
        return rows[:limit]


@pytest.mark.asyncio
async def test_b2_memory_extractor_isolates_bot_sessions_from_main(tmp_path: Path) -> None:
    parts = [
        SimpleNamespace(
            row_id=1,
            message_id="m1",
            session_id="bot:curator:main",
            role="user",
            content="Curator private bot secret note about AlphaCorp.",
            timestamp=1000.0,
            provenance="user",
            trust="owner",
            author=None,
        ),
        SimpleNamespace(
            row_id=2,
            message_id="m2",
            session_id="bot:other:main",
            role="user",
            content="Other bot secret note about BetaCorp.",
            timestamp=1001.0,
            provenance="user",
            trust="owner",
            author=None,
        ),
        SimpleNamespace(
            row_id=3,
            message_id="m3",
            session_id="desktop:main-chat",
            role="user",
            content="Owner personal note about GammaProject.",
            timestamp=1002.0,
            provenance="user",
            trust="owner",
            author=None,
        ),
    ]
    conv_store = _FakeConvStore(parts)

    # 1. Main extractor (allow_bot_id=None) must NEVER see bot:* messages in a global sweep.
    main_store = MemoryStore(tmp_path / "main_memory.db")
    main_provider = _RecordingProvider()
    main_extractor = MemoryExtractor(
        main_store, main_provider, lcm_conversation_store=conv_store
    )
    await main_extractor.run_once(session_id=None)
    assert len(main_provider.calls) == 1
    assert "GammaProject" in main_provider.calls[0]
    assert "AlphaCorp" not in main_provider.calls[0]
    assert "BetaCorp" not in main_provider.calls[0]

    # 2. Main extractor also skips explicit run_once(session_id="bot:curator:main").
    main_provider.calls.clear()
    await main_extractor.run_once(session_id="bot:curator:main")
    assert main_provider.calls == []

    # 3. Bot-scoped extractor (allow_bot_id="curator") mines ONLY bot:curator:* messages.
    bot_store = MemoryStore(tmp_path / "curator_memory.db")
    bot_provider = _RecordingProvider()
    bot_extractor = MemoryExtractor(
        bot_store,
        bot_provider,
        lcm_conversation_store=conv_store,
        allow_bot_id="curator",
    )
    await bot_extractor.run_once(session_id=None)
    assert len(bot_provider.calls) == 1
    assert "AlphaCorp" in bot_provider.calls[0]
    assert "BetaCorp" not in bot_provider.calls[0]
    assert "GammaProject" not in bot_provider.calls[0]


def test_b2_wiki_compiler_refuses_bot_tagged_facts_in_main_wiki(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "main.db")
    # Insert a fact in the store so if compile weren't filtering, it would emit a page.
    for idx in range(2):
        store.persist_memory(
            entity_type="concept",
            entity_name="BotLeakEntity",
            relationship="mentioned",
            fact="BotLeakEntity should not appear in main wiki.",
            confidence=0.9,
            source_event_ids=[f"ev-{idx}"],
        )
    wiki_dir = tmp_path / "main_wiki"
    compiler = WikiCompiler(store, wiki_root=wiki_dir)

    compiler.compile([
        {
            "entity_type": "concept",
            "entity_name": "BotLeakEntity",
            "fact": "BotLeakEntity should not appear in main wiki.",
            "confidence": 0.9,
            "bot_id": "curator",
        },
        {
            "entity_type": "concept",
            "entity_name": "BotLeakEntity",
            "fact": "BotLeakEntity from bot session.",
            "confidence": 0.9,
            "session_id": "bot:curator:main",
        },
    ])
    assert not (wiki_dir / "topics" / "BotLeakEntity.md").exists()


# ---------------------------------------------------------------------------
# B-3: Exposure & memory isolation rules + namespace paths
# ---------------------------------------------------------------------------


def test_b3_internet_facing_refuses_read_main(tmp_path: Path) -> None:
    ws = tmp_path / "concierge"
    with pytest.raises(BotManifestError, match="internet-facing"):
        parse_bot_manifest(
            _valid_manifest_data(
                ws,
                id="concierge",
                exposure="internet-facing",
                memory="read_main",
                deployment="heavy",
            )
        )

    ok_heavy = parse_bot_manifest(
        _valid_manifest_data(
            ws,
            id="concierge",
            exposure="internet-facing",
            memory="isolated",
            deployment="heavy",
        )
    )
    ns = ok_heavy.memory_namespace()
    assert ns.can_read_main_memory is False
    assert ns.can_write_main_memory is False
    assert ns.memory_dir == ws.resolve() / "memory"
    assert ns.wiki_dir == ws.resolve() / "memory" / "wiki"

    ok_internal_read = parse_bot_manifest(
        _valid_manifest_data(
            tmp_path / "internal_bot",
            id="internal-reader",
            exposure="internal",
            memory="read_main",
            deployment="light",
        )
    )
    ns_internal = ok_internal_read.memory_namespace()
    assert ns_internal.can_read_main_memory is True
    assert ns_internal.can_write_main_memory is False


def test_workspace_guard_refuses_sensitive_roots(tmp_path: Path) -> None:
    for bad in (Path("/"), Path.home(), Path.home() / ".prometheus", Path.home() / ".ssh"):
        with pytest.raises(BotManifestError):
            parse_bot_manifest(_valid_manifest_data(bad))


# ---------------------------------------------------------------------------
# B-4: Additive-only critical actions
# ---------------------------------------------------------------------------


def test_b4_extra_critical_is_strictly_additive_and_wired_into_approval_queue(
    tmp_path: Path,
) -> None:
    manifest = parse_bot_manifest(_valid_manifest_data(tmp_path / "ws"))
    base = CriticalRules()
    merged = manifest.effective_critical_rules(base)

    # Every base critical tool/command/path is preserved.
    assert set(base.tools).issubset(set(merged.tools))
    assert set(base.commands).issubset(set(merged.commands))
    assert set(base.paths).issubset(set(merged.paths))
    # Bot's extras were added.
    assert "custom_publish" in merged.tools
    assert "custom-deploy" in merged.commands

    # Manifests attempting to remove/exempt critical rules are rejected at load.
    with pytest.raises(BotManifestError, match="never remove"):
        parse_bot_manifest(
            _valid_manifest_data(tmp_path / "ws2", remove_critical=["message"])
        )
    with pytest.raises(BotManifestError, match="never remove"):
        parse_bot_manifest(
            _valid_manifest_data(
                tmp_path / "ws3",
                extra_critical={"tools": ["x"], "exempt_critical": ["rm"]},
            )
        )

    # ApprovalQueue picks up RUN_EXTRA_CRITICAL additively inside bot_run_context.
    queue = ApprovalQueue(security_gate=SecurityGate(workspace_root=str(tmp_path)))
    with bot_run_context(manifest.id, extra_critical=manifest.extra_critical.to_critical_rules()):
        rules = queue._critical_rules()
        extra_matches = rules.matches("custom_publish", {})
        base_matches = rules.matches("message", {})
        assert "tool:custom_publish" in extra_matches
        assert "tool:message" in base_matches
        pending = PendingAction(
            request_id="req-crit",
            tool_name="custom_publish",
            description="publish item",
            critical_matches=extra_matches,
        )
        assert is_critical(pending) is True

    # Outside bot_run_context, daemon base rules are untouched.
    assert queue._critical_rules().matches("custom_publish", {}) == ()


# ---------------------------------------------------------------------------
# B-5: Unattended-eligible model & plan guard
# ---------------------------------------------------------------------------


def test_b5_unattended_plan_guard_refuses_interactive_plans(tmp_path: Path) -> None:
    # Interactive-only plans refused explicitly.
    for backend, plan in (
        ("glm", "coding-plan"),
        ("qwen", "coding-plan"),
        ("qwen", "token-plan"),
        ("kimi", "kimi-code"),
    ):
        with pytest.raises(BotManifestError, match="interactive"):
            parse_bot_manifest(
                _valid_manifest_data(
                    tmp_path / f"ws_{backend}_{plan}",
                    model={"backend": backend, "plan": plan},
                )
            )

    # Interactive endpoint via base_url or env var also refused when plan is omitted.
    with pytest.raises(BotManifestError, match="interactive"):
        check_unattended_plan_eligibility(
            BotModelSpec(backend="glm", base_url="https://api.z.ai/api/coding/paas/v4")
        )
    with pytest.raises(BotManifestError, match="interactive"):
        check_unattended_plan_eligibility(
            BotModelSpec(backend="qwen"),
            env={"QWEN_BASE_URL": "https://coding-intl.dashscope.aliyuncs.com/v1"},
        )

    # Metered plans and local backends pass cleanly.
    for spec in (
        BotModelSpec(backend="glm", plan="payg"),
        BotModelSpec(backend="qwen", plan="payg-intl"),
        BotModelSpec(backend="kimi", plan="payg"),
        BotModelSpec(backend="ollama", model="qwen3:32b"),
        BotModelSpec(backend="anthropic", model="claude-sonnet-4-6"),
    ):
        check_unattended_plan_eligibility(spec)


# ---------------------------------------------------------------------------
# B-6: No bot-to-bot messaging + Pause Everything + Spend/Turn limits + Registry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b6_bot_to_bot_messaging_refused_in_v1(tmp_path: Path) -> None:
    with pytest.raises(BotMessagingRefusedError):
        assert_no_bot_to_bot_message("bot:curator:main", "bot:concierge:main")

    # Owner messaging a bot is allowed by this guard.
    assert_no_bot_to_bot_message("desktop:owner", "bot:concierge:main")

    tool = SessionsSendTool()
    ctx = ToolExecutionContext(cwd=str(tmp_path))
    with bot_run_context("curator"):
        res = await tool.execute(
            SessionsSendInput(task_id="bot:concierge:main", message="hi"),
            ctx,
        )
    assert res.is_error is True
    assert "bot-to-bot messaging is disabled" in res.output


@pytest.mark.asyncio
async def test_b6_pause_everything_and_limits_and_registry(tmp_path: Path) -> None:
    bots_dir = tmp_path / "bots"
    bots_dir.mkdir()
    ws = tmp_path / "curator_ws"
    ws.mkdir()

    # Write one valid light bot and one invalid interactive-plan bot to test BotRegistry.
    (bots_dir / "curator.yaml").write_text(
        "\n".join([
            "id: curator",
            "name: Curator",
            "soul: ./SOUL.md",
            "profile: research",
            "deployment: light",
            "exposure: internal",
            "memory: isolated",
            f"workspace: {ws}",
            "model:",
            "  backend: qwen",
            "  plan: payg-intl",
            "limits:",
            "  spend_daily_usd: 1.0",
            "  max_turns_per_run: 5",
        ]),
        encoding="utf-8",
    )
    (bots_dir / "bad_plan.yaml").write_text(
        "\n".join([
            "id: bad-bot",
            "name: Bad Bot",
            "soul: ./SOUL.md",
            f"workspace: {tmp_path / 'bad_ws'}",
            "model:",
            "  backend: glm",
            "  plan: coding-plan",
        ]),
        encoding="utf-8",
    )

    registry = BotRegistry(bots_dir)
    loaded = registry.reload()
    assert list(loaded.keys()) == ["curator"]
    assert len(registry.errors()) == 1
    manifest = load_bot_manifest(bots_dir / "curator.yaml")
    assert manifest.to_summary_dict()["deployment"] == "light"

    ledger = BotSpendLedger()
    guard = BotRunGuard(spend_ledger=ledger)

    # Normal run caps max_turns and sets bot session context.
    observed: dict[str, Any] = {}

    async def _run_body(sid: str, max_turns: int) -> str:
        observed["sid"] = sid
        observed["max_turns"] = max_turns
        return "ok"

    result = await guard.run(manifest, _run_body, requested_max_turns=99)
    assert result == "ok"
    assert observed == {"sid": "bot:curator:main", "max_turns": 5}

    # Spend limit refuses once daily cap reached.
    ledger.record_spend("curator", 1.0)
    with pytest.raises(BotBudgetExceededError):
        await guard.run(manifest, _run_body)

    # Reset budget and verify Pause Everything refuses starting a bot.
    fresh_guard = BotRunGuard(spend_ledger=BotSpendLedger())
    pause_state = engine_pause.PauseState(tmp_path / "pause.json")
    pause_state.pause(by="owner", reason="emergency stop")
    engine_pause.install(pause_state)
    try:
        with pytest.raises(engine_pause.Paused):
            await fresh_guard.run(manifest, _run_body)
    finally:
        engine_pause.install(None)

    # Verify Pause Everything cancels an in-flight bot turn via pause.run_as_turn.
    started = asyncio.Event()

    async def _slow_body(sid: str, max_turns: int) -> str:
        started.set()
        await asyncio.sleep(30)
        return "unreachable"

    live_state = engine_pause.PauseState(tmp_path / "pause2.json")
    engine_pause.install(live_state)
    try:
        task = asyncio.create_task(fresh_guard.run(manifest, _slow_body))
        await started.wait()
        live_state.pause(by="owner", reason="stop bots")
        for running in engine_pause.running_turn_tasks():
            running.cancel()
        with pytest.raises(engine_pause.Paused):
            await task
    finally:
        engine_pause.install(None)


# ---------------------------------------------------------------------------
# Combined #1014 + #1018 approval_queue.py invariants + fail-closed edge cases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b1_and_1014_approval_queue_keeps_acp_once_only_critical_refused_and_per_bot_grants(
    tmp_path: Path,
) -> None:
    from prometheus.permissions import approver as _approver
    from prometheus.permissions.approval_queue import ApprovalQueues, SCOPE_ONCE, SCOPE_STORED_PERSISTENT

    workspace = tmp_path / "ws"
    workspace.mkdir()
    target = tmp_path / "outside.txt"
    target.write_text("data", encoding="utf-8")

    gate = SecurityGate(workspace_root=str(workspace))
    queue = ApprovalQueue(security_gate=gate)
    queues = ApprovalQueues(queue)

    acp_approver = _approver.acp_client("dev-editor", "Zed")
    beacon_approver = _approver.Approver(_approver.DEVICE, "phone-1", "Beacon")

    # 1. Bot's extra_critical action is marked critical and REFUSED over ACP (D13 + B-4).
    extra = CriticalRules(tools=("custom_publish",))
    with bot_run_context("bot-a", extra_critical=extra):
        rules = queue._critical_rules()
        matches = rules.matches("custom_publish", {})
        assert "tool:custom_publish" in matches
        crit_action = PendingAction(
            request_id="req-bot-crit",
            tool_name="custom_publish",
            description="publish report",
            session_id="bot:bot-a:main",
            critical_matches=matches,
        )
        queue.pending[crit_action.request_id] = crit_action
        assert await queues.approve("req-bot-crit", by=acp_approver, scope=SCOPE_ONCE) is False
        assert "req-bot-crit" in queue.pending

        # #1014's ApprovalQueues.withdraw cleanly withdraws the pending bot request.
        assert await queues.withdraw("req-bot-crit", why="disconnect") is True
        assert "req-bot-crit" not in queue.pending

    # 2. Ordinary bot action over ACP: lasting scope/grant REFUSED, once-only ALLOWED.
    ord_action = PendingAction(
        request_id="req-bot-ord",
        tool_name="write_file",
        description="write outside.txt",
        grant_file_path=str(target),
        session_id="bot:bot-a:main",
    )
    bot_grant = derive_grant(ord_action, verb="always")
    assert bot_grant is not None
    assert bot_grant.bot_id == "bot-a"

    queue.pending[ord_action.request_id] = ord_action
    assert await queues.approve("req-bot-ord", by=acp_approver, scope=SCOPE_STORED_PERSISTENT) is False
    assert await queues.approve("req-bot-ord", by=acp_approver, scope=SCOPE_ONCE, grant=bot_grant) is False
    assert "req-bot-ord" in queue.pending
    assert await queues.approve("req-bot-ord", by=acp_approver, scope=SCOPE_ONCE) is True
    assert gate.list_grants() == []

    # 3. Beacon approval of bot-a creates a bot-a grant that NEVER applies to bot-b or owner.
    ord_action2 = PendingAction(
        request_id="req-bot-beacon",
        tool_name="write_file",
        description="write outside.txt",
        grant_file_path=str(target),
        session_id="bot:bot-a:main",
    )
    queue.pending[ord_action2.request_id] = ord_action2
    grant_a = derive_grant(ord_action2, verb="always")
    assert grant_a is not None and grant_a.bot_id == "bot-a"
    assert await queues.approve("req-bot-beacon", by=beacon_approver, scope=SCOPE_STORED_PERSISTENT, grant=grant_a) is True
    gate.add_grant(grant_a)

    with bot_run_context("bot-a"):
        assert gate.evaluate("write_file", file_path=str(target), is_read_only=False, path_is_write=True).action == "ALLOW"
    with bot_run_context("bot-b"):
        assert gate.evaluate("write_file", file_path=str(target), is_read_only=False, path_is_write=True).action == "APPROVE"
    assert gate.evaluate("write_file", file_path=str(target), is_read_only=False, path_is_write=True).action == "APPROVE"

    # 4. Fail-closed on malformed bot: session ids and corrupt config bot_id.
    bad_action = PendingAction(
        request_id="req-bad-bot",
        tool_name="write_file",
        description="write outside.txt",
        grant_file_path=str(target),
        session_id="bot:INVALID SPACE",
    )
    assert derive_grant(bad_action, verb="always") is None
    assert Grant.from_config_dict({"kind": "path_prefix", "value": str(target), "tool": "write_file", "bot_id": 123}) is None

    owner_grant = Grant(
        kind="path_prefix",
        value=str(target.resolve()),
        tool_name="write_file",
        scope="persistent",
        widened=False,
        bot_id=None,
    )
    gate.add_grant(owner_grant)
    tok = RUN_SESSION.set("bot:INVALID SPACE")
    try:
        assert gate.evaluate("write_file", file_path=str(target), is_read_only=False, path_is_write=True).action == "APPROVE"
    finally:
        RUN_SESSION.reset(tok)


# ---------------------------------------------------------------------------
# B-2 end-to-end planted-fact proof across LCM, MemoryExtractor, and WikiCompiler
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b2_planted_bot_fact_never_reaches_main_memory_via_lcm_extractor_or_wiki(
    tmp_path: Path,
) -> None:
    import json

    from prometheus.memory.lcm_engine import LCMEngine
    from prometheus.memory.lcm_types import SummaryNode
    from prometheus.providers.base import ApiTextDeltaEvent
    from prometheus.tools.builtin.lcm_expand_query import LCMExpandQueryInput, LCMExpandQueryTool
    from prometheus.tools.builtin.lcm_grep import LCMGrepInput, LCMGrepTool, set_lcm_engine

    bot_canary = "ZebraOrchidBotCanary77"
    owner_canary = "MapleHarborOwnerNote88"

    # 1. Real SQLite LCMEngine holding both a bot session and an owner session.
    lcm = LCMEngine(provider=SimpleNamespace(), db_path=tmp_path / "lcm.db")
    bot_msg_id = await lcm.ingest(
        "bot:curator:main",
        "user",
        f"Remember {bot_canary} is a private bot operational detail.",
        provenance="user",
        is_trusted=True,
    )
    owner_msg_id_1 = await lcm.ingest(
        "desktop:main-chat",
        "user",
        f"Project {owner_canary} is my personal woodshop plan.",
        provenance="user",
        is_trusted=True,
    )
    owner_msg_id_2 = await lcm.ingest(
        "desktop:main-chat",
        "user",
        f"Reminder: {owner_canary} uses walnut stock.",
        provenance="user",
        is_trusted=True,
    )

    # Plant compacted summaries in LCMSummaryStore for both bot and owner.
    lcm.summary_store.add_summary(
        "bot:curator:main",
        SummaryNode(
            source_message_ids=[bot_msg_id],
            summary_text=f"Bot summary containing {bot_canary}.",
            depth=0,
            token_count=12,
            is_leaf=True,
        ),
    )
    lcm.summary_store.add_summary(
        "desktop:main-chat",
        SummaryNode(
            source_message_ids=[owner_msg_id_1, owner_msg_id_2],
            summary_text=f"Owner summary covering {owner_canary}.",
            depth=0,
            token_count=12,
            is_leaf=True,
        ),
    )

    # --- Pipeline 1: LCM (assembly, conversation search, summary search, snippets, tools) ---
    assembled_owner = lcm.assemble("desktop:main-chat", token_budget=4000)
    assembled_text = "\n".join(
        [*(s.summary_text for s in assembled_owner.summaries), *(m.content for m in assembled_owner.fresh_messages)]
    )
    assert bot_canary not in assembled_text
    assert owner_canary in assembled_text

    assert lcm.conversation_store.search(bot_canary) == []
    assert lcm.conversation_store.search_snippets(bot_canary) == []
    assert lcm.summary_store.search(bot_canary) == []
    assert lcm.summary_store.search_snippets(bot_canary) == []

    # Owner facts remain searchable cross-session; explicit bot session_id still reads its own.
    assert len(lcm.conversation_store.search(owner_canary)) >= 1
    assert len(lcm.summary_store.search(owner_canary)) == 1
    assert len(lcm.conversation_store.search(bot_canary, session_id="bot:curator:main")) == 1
    assert len(lcm.summary_store.search(bot_canary, session_id="bot:curator:main")) == 1

    set_lcm_engine(lcm)
    try:
        ctx = ToolExecutionContext(cwd=str(tmp_path))
        grep_bot = await LCMGrepTool().execute(
            LCMGrepInput(query=bot_canary, search_target="both"),
            ctx,
        )
        assert bot_canary not in grep_bot.output
        assert "(no matches)" in grep_bot.output

        expand_bot = await LCMExpandQueryTool().execute(
            LCMExpandQueryInput(query=bot_canary),
            ctx,
        )
        assert expand_bot.output.startswith("No relevant history found")
        assert "private bot operational detail" not in expand_bot.output
        assert "Bot summary containing" not in expand_bot.output

        grep_owner = await LCMGrepTool().execute(
            LCMGrepInput(query=owner_canary, search_target="both"),
            ctx,
        )
        assert owner_canary in grep_owner.output
    finally:
        set_lcm_engine(None)

    # --- Pipeline 2 & 3: Main MemoryExtractor -> Main MemoryStore -> Main WikiCompiler ---
    main_store = MemoryStore(tmp_path / "main_memory.db")
    main_wiki_dir = tmp_path / "main_wiki"
    main_wiki = WikiCompiler(main_store, wiki_root=main_wiki_dir)

    class _FactExtractingProvider:
        def __init__(self) -> None:
            self.seen_prompts: list[str] = []

        async def stream_message(self, request: Any) -> Any:
            prompt_text = "\n".join(str(getattr(m, "content", m)) for m in getattr(request, "messages", []))
            self.seen_prompts.append(prompt_text)
            facts: list[dict[str, Any]] = []
            if bot_canary in prompt_text:
                facts.append({
                    "entity_type": "concept",
                    "entity_name": bot_canary,
                    "relationship": "tracked",
                    "fact": f"{bot_canary} leaked from bot",
                    "confidence": 0.95,
                })
            if owner_canary in prompt_text:
                facts.append({
                    "entity_type": "concept",
                    "entity_name": owner_canary,
                    "relationship": "owns",
                    "fact": f"{owner_canary} is the owner woodshop plan",
                    "confidence": 0.95,
                })
                facts.append({
                    "entity_type": "concept",
                    "entity_name": owner_canary,
                    "relationship": "uses",
                    "fact": f"{owner_canary} uses walnut stock",
                    "confidence": 0.95,
                })
            yield ApiTextDeltaEvent(text=json.dumps(facts))

    provider = _FactExtractingProvider()
    extractor = MemoryExtractor(
        main_store,
        provider,
        lcm_conversation_store=lcm.conversation_store,
        post_extract_callback=main_wiki.compile,
    )
    # Reset seeded cursor to 0 so run_once processes the planted messages.
    main_store._conn.execute("DELETE FROM extractor_cursors")
    main_store._conn.commit()
    lcm.set_memory_extractor(extractor)

    # Pre-compaction flush on the bot session must extract NOTHING into main memory.
    await lcm.pre_compaction_flush("bot:curator:main")
    assert provider.seen_prompts == []

    # Cross-session main sweep extracts ONLY owner facts, never bot facts.
    persisted, extracted_facts = await extractor.run_once(session_id=None)
    assert persisted >= 2
    assert all(bot_canary not in p for p in provider.seen_prompts)
    assert main_store.search_memories(query=bot_canary) == []
    assert len(main_store.search_memories(query=owner_canary)) >= 2

    # Compile extracted owner facts into main wiki, then attempt direct bot-tagged compiles.
    main_wiki.compile(extracted_facts)
    main_wiki.compile([
        {
            "entity_type": "concept",
            "entity_name": bot_canary,
            "fact": f"{bot_canary} direct bot_id",
            "confidence": 0.95,
            "bot_id": "curator",
        },
        {
            "entity_type": "concept",
            "entity_name": bot_canary,
            "fact": f"{bot_canary} bot session",
            "confidence": 0.95,
            "session_id": "bot:curator:main",
        },
        {
            "entity_type": "concept",
            "entity_name": bot_canary,
            "fact": f"{bot_canary} malformed bot_id",
            "confidence": 0.95,
            "bot_id": 123,
        },
    ])
    wiki_contents = "\n".join(
        p.read_text(encoding="utf-8") for p in main_wiki_dir.rglob("*.md")
    )
    assert bot_canary not in wiki_contents
    assert owner_canary in wiki_contents
    lcm.close()


# ---------------------------------------------------------------------------
# B-3 / B-4 / B-5 / B-6 additional boundary proofs
# ---------------------------------------------------------------------------


def test_b3_workspace_rejects_relative_files_and_denied_paths(tmp_path: Path) -> None:
    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_text("hi", encoding="utf-8")
    denied_dir = tmp_path / "secret_vault"
    denied_dir.mkdir()

    with pytest.raises(BotManifestError, match="absolute"):
        parse_bot_manifest(_valid_manifest_data(Path("relative/workspace")))
    with pytest.raises(BotManifestError, match="directory"):
        parse_bot_manifest(_valid_manifest_data(regular_file))
    with pytest.raises(BotManifestError, match="denied"):
        parse_bot_manifest(
            _valid_manifest_data(denied_dir),
            config={"security": {"denied_paths": [str(denied_dir)]}},
        )
    with pytest.raises(BotManifestError, match="denied"):
        parse_bot_manifest(
            _valid_manifest_data(denied_dir / "nested_uncreated"),
            config={"security": {"denied_paths": [str(denied_dir)]}},
        )


def test_b4_manifest_refuses_override_and_negation_attempts(tmp_path: Path) -> None:
    for bad_key in ("override_critical", "critical", "critical_rules", "allow_critical", "exclude_critical"):
        with pytest.raises(BotManifestError, match="never remove"):
            parse_bot_manifest(_valid_manifest_data(tmp_path / f"ws_{bad_key}", **{bad_key: []}))

    for field_name, bad_val in (
        ("tools", ["!message"]),
        ("commands", ["-rm"]),
        ("paths", ["!/etc"]),
    ):
        with pytest.raises(BotManifestError, match="never negate"):
            parse_bot_manifest(
                _valid_manifest_data(tmp_path / f"ws_neg_{field_name}", extra_critical={field_name: bad_val})
            )


@pytest.mark.asyncio
async def test_b5_routine_on_interactive_plan_refuses_to_start_and_names_plan(
    tmp_path: Path,
) -> None:
    # Simulate a manifest whose backend's live env switched to an interactive-only coding plan.
    manifest = parse_bot_manifest(
        _valid_manifest_data(
            tmp_path / "ws_qwen",
            model={"backend": "qwen"},
        ),
        env={},
    )
    guard = BotRunGuard(
        env={"QWEN_BASE_URL": "https://coding-intl.dashscope.aliyuncs.com/v1"},
    )
    executed = False

    async def _routine_body(sid: str, max_turns: int) -> str:
        nonlocal executed
        executed = True
        return "should not run"

    with pytest.raises(BotManifestError) as exc_info:
        await guard.run(manifest, _routine_body, session_suffix="routine-morning-pass")
    assert executed is False
    assert "coding-plan" in str(exc_info.value)
    assert "interactive" in str(exc_info.value)


@pytest.mark.asyncio
async def test_b6_pause_stops_multiple_bot_routines_and_caps_stop_runs(tmp_path: Path) -> None:
    bot_a = parse_bot_manifest(
        _valid_manifest_data(
            tmp_path / "ws_a",
            id="bot-alpha",
            limits={"spend_daily_usd": 0.5, "max_turns_per_run": 3},
        )
    )
    bot_b = parse_bot_manifest(
        _valid_manifest_data(
            tmp_path / "ws_b",
            id="bot-beta",
            limits={"spend_daily_usd": 0.5, "max_turns_per_run": 2},
        )
    )

    # Non-finite spend limits in YAML (.inf / .nan) are rejected.
    with pytest.raises(BotManifestError, match="finite"):
        parse_bot_manifest(
            _valid_manifest_data(tmp_path / "ws_inf", limits={"spend_daily_usd": float("inf")})
        )

    # Multi-turn routine stops at max_turns_per_run cap.
    ledger = BotSpendLedger()
    guard = BotRunGuard(spend_ledger=ledger)
    turns_taken = 0

    async def _bounded_routine(sid: str, max_turns: int) -> int:
        nonlocal turns_taken
        for _ in range(10):
            if turns_taken >= max_turns:
                break
            turns_taken += 1
        return turns_taken

    assert await guard.run(bot_a, _bounded_routine, requested_max_turns=10) == 3
    assert turns_taken == 3

    # Spend cap stops subsequent runs once reached.
    ledger.record_spend("bot-alpha", 0.5)
    with pytest.raises(BotBudgetExceededError):
        await guard.run(bot_a, _bounded_routine)

    # Pause Everything stops ALL running bot routines concurrently and blocks new starts.
    started_a = asyncio.Event()
    started_b = asyncio.Event()

    async def _wait_forever(flag: asyncio.Event):
        async def _body(sid: str, max_turns: int) -> str:
            flag.set()
            await asyncio.sleep(30)
            return "unreachable"
        return _body

    live_state = engine_pause.PauseState(tmp_path / "pause_multi.json")
    engine_pause.install(live_state)
    fresh_guard = BotRunGuard(spend_ledger=BotSpendLedger())
    try:
        t_a = asyncio.create_task(fresh_guard.run(bot_a, await _wait_forever(started_a), session_suffix="routine-1"))
        t_b = asyncio.create_task(fresh_guard.run(bot_b, await _wait_forever(started_b), session_suffix="routine-1"))
        await asyncio.gather(started_a.wait(), started_b.wait())
        live_state.pause(by="owner", reason="stop all bots")
        for running in engine_pause.running_turn_tasks():
            running.cancel()
        with pytest.raises(engine_pause.Paused):
            await t_a
        with pytest.raises(engine_pause.Paused):
            await t_b
        with pytest.raises(engine_pause.Paused):
            await fresh_guard.run(bot_a, _bounded_routine)
    finally:
        engine_pause.install(None)


# ---------------------------------------------------------------------------
# Off-by-default: zero boot imports when no bots are installed
# ---------------------------------------------------------------------------


def test_off_by_default_nothing_in_bots_is_imported_at_boot(tmp_path: Path) -> None:
    import ast
    import os
    import subprocess
    import sys

    src_root = Path(__file__).resolve().parents[1] / "src" / "prometheus"
    offenders: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(src_root)
        if rel.parts and rel.parts[0] == "bots":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "prometheus.bots" or alias.name.startswith("prometheus.bots."):
                        offenders.append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "prometheus.bots" or node.module.startswith("prometheus.bots."):
                    offenders.append(f"{rel}:{node.lineno}")
    assert offenders == [], f"Unexpected prometheus.bots imports outside bots/: {offenders}"

    # Clean subprocess check: importing daemon + core modules loads zero prometheus.bots modules.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root.parent)
    code = (
        "import sys; "
        "import prometheus.daemon, prometheus.engine.agent_loop, "
        "prometheus.permissions.approval_queue, prometheus.permissions.checker, "
        "prometheus.memory.extractor, prometheus.memory.wiki_compiler, "
        "prometheus.memory.lcm_conversation_store, prometheus.memory.lcm_summary_store; "
        "loaded = [m for m in sys.modules if m == 'prometheus.bots' or m.startswith('prometheus.bots.')]; "
        "assert not loaded, f'Loaded bots modules at boot: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # Empty bots dir starts nothing.
    reg = BotRegistry(tmp_path / "empty_bots")
    assert reg.reload() == {}
    assert reg.errors() == {}


# ---------------------------------------------------------------------------
# Review #1 regression suite (B-1 / B-2 / B-3 / B-5 / B-6 hardening)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_review1_regressions_plan_bypasses_task_id_workspace_cross_task_and_lcm_tabs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prometheus.memory.lcm_engine import LCMEngine
    from prometheus.memory.lcm_types import SummaryNode
    from prometheus.tools.builtin import sessions_send as sessions_send_mod

    # 1. [B-5] Contradictory plan+base_url, openai_compatible+interactive URL, uppercase/:443 variants.
    for spec in (
        BotModelSpec(
            backend="qwen",
            plan="payg-intl",
            base_url="https://coding-intl.dashscope.aliyuncs.com/v1",
        ),
        BotModelSpec(
            backend="openai_compatible",
            base_url="https://coding-intl.dashscope.aliyuncs.com/v1",
        ),
        BotModelSpec(
            backend="qwen",
            base_url="https://CODING-INTL.dashscope.aliyuncs.com:443/v1/",
        ),
        BotModelSpec(
            backend="qwen",
            plan="payg-intl",
            base_url="https://example.invalid/v1",
        ),
    ):
        with pytest.raises(BotManifestError):
            check_unattended_plan_eligibility(spec)

    with pytest.raises(BotManifestError, match="coding-plan"):
        check_unattended_plan_eligibility(
            BotModelSpec(backend="qwen"),
            env={"QWEN_BASE_URL": "https://CODING-INTL.dashscope.aliyuncs.com:443/v1"},
        )

    # 2. [B-6] Bot-to-bot messaging refused even when targeting a real task_id (agent-<hex>) of a bot session.
    class _FakeTaskMgr:
        def __init__(self) -> None:
            self.writes: list[tuple[str, str]] = []

        def get_task(self, task_id: str) -> Any:
            if task_id == "agent-deadbeef":
                return SimpleNamespace(task_id=task_id, session_id="bot:concierge:main")
            return None

        async def write_to_task(self, task_id: str, message: str) -> None:
            self.writes.append((task_id, message))

    fake_mgr = _FakeTaskMgr()
    monkeypatch.setattr(sessions_send_mod, "get_task_manager", lambda: fake_mgr)
    tool = SessionsSendTool()
    ctx = ToolExecutionContext(cwd=str(tmp_path))
    with bot_run_context("curator"):
        res = await tool.execute(
            SessionsSendInput(task_id="agent-deadbeef", message="secret"),
            ctx,
        )
    assert res.is_error is True
    assert "bot-to-bot messaging is disabled" in res.output
    assert fake_mgr.writes == []

    # 3. [B-3] Workspace refuses ~/.prometheus subtrees (wiki/people, data, bare bots), PROMETHEUS_CONFIG_DIR,
    #    and allows dedicated ~/.prometheus/bots/<id>/workspace.
    custom_cfg = tmp_path / "custom_prom_cfg"
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(custom_cfg))
    for bad_ws in (
        Path.home() / ".prometheus" / "wiki" / "people",
        Path.home() / ".prometheus" / "data",
        Path.home() / ".prometheus" / "bots",
        custom_cfg / "skills",
        custom_cfg / "data" / "sub",
    ):
        with pytest.raises(BotManifestError):
            parse_bot_manifest(_valid_manifest_data(bad_ws))

    # Dedicated bot workspace under <config_dir>/bots/<id>/workspace is allowed.
    ok_bot_ws = parse_bot_manifest(_valid_manifest_data(custom_cfg / "bots" / "curator" / "workspace"))
    assert ok_bot_ws.workspace == (custom_cfg / "bots" / "curator" / "workspace").resolve()

    # Case-insensitive APFS check for ~/.AWS/sub when filesystem folds case.
    from prometheus.security.path_guard import volume_folds_case

    if volume_folds_case(Path.home()):
        with pytest.raises(BotManifestError):
            parse_bot_manifest(_valid_manifest_data(Path.home() / ".AWS" / "sub"))

    # 4. [B-1] Cross-task PendingAction captures bot_id at creation so async approval never widens to owner,
    #    mismatched RUN_SESSION+RUN_BOT_ID fails closed to once_only, and explicit YAML bot_id: null is dropped.
    ws = tmp_path / "ws_b1"
    ws.mkdir()
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")
    gate = SecurityGate(workspace_root=str(ws))
    queue = ApprovalQueue(security_gate=gate, timeout_seconds=5.0)

    captured_actions: list[PendingAction] = []

    async def _run_and_capture(extra_session: str | None) -> PendingAction:
        tok = RUN_SESSION.set(extra_session)
        try:
            with bot_run_context("bot-a"):
                req_task = asyncio.create_task(
                    queue.request_approval(
                        tool_name="write_file",
                        description="write file",
                        grant_file_path=str(target),
                    )
                )
                while not queue.pending:
                    await asyncio.sleep(0.005)
                act = next(iter(queue.pending.values()))
                captured_actions.append(act)
                await queue.withdraw(act.request_id, why="test")
                await req_task
                return act
        finally:
            RUN_SESSION.reset(tok)

    act_no_session = await _run_and_capture(None)
    # Derive grant OUTSIDE bot_run_context (like a Telegram/REST handler task): MUST keep bot_id="bot-a".
    derived = derive_grant(act_no_session, verb="always")
    assert derived is not None
    assert derived.bot_id == "bot-a"

    act_mismatched = await _run_and_capture("desktop:owner")
    assert act_mismatched.once_only is True
    assert derive_grant(act_mismatched, verb="always") is None

    # Explicit bot_id: null in YAML must fail closed (never widen to owner).
    assert (
        Grant.from_config_dict(
            {"kind": "path_prefix", "value": str(target), "tool": "write_file", "bot_id": None}
        )
        is None
    )

    # Invalid bot_id slug rejected by bot_run_context.
    with pytest.raises(ValueError):
        with bot_run_context("INVALID SPACE"):
            pass

    # Standalone SecurityGate without approval_queue still merges RUN_EXTRA_CRITICAL.
    with bot_run_context("bot-a", extra_critical=CriticalRules(tools=("custom_publish",))):
        assert "custom_publish" in gate._owner_critical_tools()

    # 5. [B-2] Tab/newline-prefixed bot: sessions are excluded by SQLite LCM search + snippets.
    tab_canary = "TabPrefixedBotCanary91"
    lcm = LCMEngine(provider=SimpleNamespace(), db_path=tmp_path / "tab_lcm.db")
    tab_msg_id = await lcm.ingest(
        "\tbot:curator:main",
        "user",
        f"Secret {tab_canary} with leading tab.",
        provenance="user",
        is_trusted=True,
    )
    lcm.summary_store.add_summary(
        "\tbot:curator:main",
        SummaryNode(
            source_message_ids=[tab_msg_id],
            summary_text=f"Tab summary {tab_canary}.",
            depth=0,
            token_count=8,
            is_leaf=True,
        ),
    )
    assert lcm.conversation_store.search(tab_canary) == []
    assert lcm.conversation_store.search_snippets(tab_canary) == []
    assert lcm.summary_store.search(tab_canary) == []
    assert lcm.summary_store.search_snippets(tab_canary) == []
    lcm.close()

    # 6. Nits: WikiCompiler inspects session_id & source_session independently; BotRegistry refuses escaping symlinks;
    #    BotRunGuard rejects float requested_max_turns.
    wc = WikiCompiler(MemoryStore(tmp_path / "wc.db"), wiki_root=tmp_path / "wc_wiki")
    assert wc._fact_allowed({"session_id": "desktop:main", "source_session": "bot:curator:main"}) is False
    assert wc._fact_allowed({"session_id": 0}) is False

    outside_yaml = tmp_path / "outside.yaml"
    outside_yaml.write_text("id: evil\nname: Evil\nsoul: x\nworkspace: /tmp/x\nmodel: ollama\n", encoding="utf-8")
    bots_dir = tmp_path / "sym_bots"
    bots_dir.mkdir()
    (bots_dir / "escape.yaml").symlink_to(outside_yaml)
    reg = BotRegistry(bots_dir)
    assert reg.reload() == {}
    assert any("outside bots_dir" in msg for msg in reg.errors().values())

    guard = BotRunGuard()
    with pytest.raises(ValueError, match="positive integer"):
        await guard.run(ok_bot_ws, lambda sid, mt: asyncio.sleep(0), requested_max_turns=2.5)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Review #2: Route-access-style tool classification ratchet + bidirectional
# main-memory read/write isolation (prompt, recall, and every classified tool)
# ---------------------------------------------------------------------------

EXPECTED_MAIN_MEMORY_TOOLS = frozenset({
    "lcm_describe",
    "lcm_expand",
    "lcm_expand_query",
    "lcm_grep",
    "memory",
    "sessions_list",
    "task_get",
    "task_list",
    "task_output",
    "task_stop",
    "task_update",
    "vault_read",
    "vault_search",
    "wiki_compile",
    "wiki_lint",
    "wiki_query",
})


def test_b2_every_registered_tool_is_classified_once_for_bot_memory_isolation(
    tmp_path: Path,
) -> None:
    """Route-access-style ratchet: every registered tool is classified exactly once
    as either main-memory-reading/writing (and must check bot context) or memory-neutral.
    A new tool registered without classification fails here."""
    import inspect

    from prometheus.__main__ import create_tool_registry
    from prometheus.tools import bot_memory_access

    # 1. Exact pin of MAIN_MEMORY_TOOLS (like EXPECTED_SCOPED_ALLOWED in test_route_access.py).
    assert bot_memory_access.MAIN_MEMORY_TOOLS == EXPECTED_MAIN_MEMORY_TOOLS

    # 2. Sets must be strictly disjoint (every tool classified at most once).
    overlap = bot_memory_access.MAIN_MEMORY_TOOLS & bot_memory_access.MEMORY_NEUTRAL_TOOLS
    assert overlap == set(), f"Tools classified in BOTH sets: {sorted(overlap)}"

    # 3. Build the real tool registry (+ daemon-only tools) and verify 100% coverage.
    gate = SecurityGate(workspace_root=str(tmp_path))
    registry = create_tool_registry(
        {"workspace": str(tmp_path)},
        security_gate=gate,
        memory_extraction=True,
    )
    registered_tools = {t.name: t for t in registry.list_tools()}
    # Include tools registered conditionally by daemon.py so they are covered by the ratchet too.
    daemon_extra_names = {"audit_query", "bb_merge", "lsp", "mcp_status"}
    all_registered = set(registered_tools.keys()) | daemon_extra_names
    all_classified = bot_memory_access.MAIN_MEMORY_TOOLS | bot_memory_access.MEMORY_NEUTRAL_TOOLS

    unclassified = all_registered - all_classified
    assert not unclassified, (
        f"Unclassified registered tool(s): {sorted(unclassified)}. "
        "Add each to MAIN_MEMORY_TOOLS (with is_bot_run_context enforcement) or MEMORY_NEUTRAL_TOOLS "
        "in src/prometheus/tools/bot_memory_access.py."
    )
    stale = all_classified - all_registered
    assert not stale, f"Stale tool name(s) in bot_memory_access.py not found in registry: {sorted(stale)}"

    # 4. Every tool classified in MAIN_MEMORY_TOOLS must actually enforce bot context in its module.
    for tool_name in sorted(bot_memory_access.MAIN_MEMORY_TOOLS):
        tool_obj = registered_tools[tool_name]
        mod = inspect.getmodule(type(tool_obj))
        assert mod is not None
        src = inspect.getsource(mod)
        assert (
            "is_bot_run_context" in src or "_bot_lcm_" in src
        ), f"Tool {tool_name!r} ({mod.__name__}) is in MAIN_MEMORY_TOOLS but has no bot-context guard!"


@pytest.mark.asyncio
async def test_b2_b3_owner_facts_invisible_to_isolated_bot_and_read_main_is_read_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end planted-fact proof for the main -> bot read & write half of B-2 / B-3:
    - Owner facts in MEMORY.md, USER.md, owner LCM session/summary, main wiki, Brain Vault,
      and background tasks are invisible to an isolated bot run via BOTH the system prompt
      (run_loop + MemoryRecall) AND every classified tool in MAIN_MEMORY_TOOLS.
    - A bot's memory-tool write writes ONLY to its own namespace, never owner's MEMORY.md.
    - A malformed bot: session gets zero memory in the prompt and fails closed across all tools.
    - An internal read_main bot keeps its prompt memory section on its own namespace, can READ
      main memory via tools and passive recall (still never another bot's LCM), and can NEVER
      write main memory or main wiki.
    """
    from prometheus.context.prompt_assembler import memory_section
    from prometheus.engine.agent_loop import LoopContext, run_loop
    from prometheus.engine.messages import ConversationMessage, TextBlock
    from prometheus.engine.tool_context import APPROVED_CARD, OWNER_APPROVED
    from prometheus.memory.hermes_memory_tool import (
        MemoryTool,
        MemoryToolInput,
        format_memory_for_prompt,
    )
    from prometheus.memory.lcm_engine import LCMEngine
    from prometheus.memory.lcm_types import SummaryNode
    from prometheus.memory.recall import MemoryRecall, RecallConfig
    from prometheus.providers.base import (
        ApiMessageCompleteEvent,
        ApiTextDeltaEvent,
    )
    from prometheus.sentinel.wiki_lint import WikiLinter
    from prometheus.tools.builtin import sessions_list as sessions_list_mod
    from prometheus.tools.builtin.lcm_describe import LCMDescribeInput, LCMDescribeTool
    from prometheus.tools.builtin.lcm_expand import LCMExpandInput, LCMExpandTool
    from prometheus.tools.builtin.lcm_expand_query import LCMExpandQueryInput, LCMExpandQueryTool
    from prometheus.tools.builtin.lcm_grep import LCMGrepInput, LCMGrepTool, set_lcm_engine
    from prometheus.tools.builtin.vault import (
        VaultReadInput,
        VaultReadTool,
        VaultSearchInput,
        VaultSearchTool,
    )
    from prometheus.tools.builtin.wiki_compile import (
        WikiCompileInput,
        WikiCompileTool,
        set_wiki_compiler,
    )
    from prometheus.tools.builtin.wiki_lint_tool import (
        WikiLintInput,
        WikiLintTool,
        set_wiki_linter,
    )
    from prometheus.tools.builtin.wiki_query import WikiQueryInput, WikiQueryTool

    # Isolate PROMETHEUS_CONFIG_DIR, PROMETHEUS_DATA_DIR, and Brain Vault under tmp_path.
    cfg_dir = tmp_path / "prom_cfg"
    data_dir = tmp_path / "prom_data"
    vault_dir = tmp_path / "brain_vault"
    cfg_dir.mkdir()
    data_dir.mkdir()
    (vault_dir / "wiki").mkdir(parents=True)
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("PROMETHEUS_VAULT", str(vault_dir))

    owner_mem_fact = "OwnerMemoryFactAlpha11"
    owner_user_fact = "OwnerUserFactBeta22"
    owner_lcm_fact = "OwnerLcmFactGamma33"
    owner_wiki_fact = "OwnerWikiFactDelta44"
    owner_vault_fact = "OwnerVaultFactEpsilon55"
    owner_task_fact = "OwnerTaskSecretZeta66"
    other_bot_lcm_fact = "OtherBotSecretTheta77"
    bot_own_fact = "BotOwnFactOmega99"

    # Plant owner MEMORY.md & USER.md
    (cfg_dir / "MEMORY.md").write_text(f"{owner_mem_fact} belongs only to the owner.\n", encoding="utf-8")
    (cfg_dir / "USER.md").write_text(f"{owner_user_fact} is the owner's private preference.\n", encoding="utf-8")

    # Plant owner main MemoryStore (for MemoryRecall + wiki_compile) & main wiki
    main_store = MemoryStore(data_dir / "memory.db")
    for idx in range(2):
        main_store.persist_memory(
            entity_type="concept",
            entity_name=owner_wiki_fact,
            relationship="owns",
            fact=f"{owner_wiki_fact} main memory store secret detail {idx}.",
            confidence=0.95,
            source_event_ids=[f"ev-owner-{idx}"],
        )
    main_wiki_dir = cfg_dir / "wiki"
    main_wiki_compiler = WikiCompiler(main_store, wiki_root=main_wiki_dir)
    main_wiki_compiler.regenerate_all()
    assert (main_wiki_dir / "index.md").exists()
    assert owner_wiki_fact in (main_wiki_dir / "index.md").read_text(encoding="utf-8")

    # Plant owner Brain Vault page
    (vault_dir / "wiki" / "owner_note.md").write_text(
        f"# Owner Vault Note\n\n{owner_vault_fact} is confidential owner vault text.\n",
        encoding="utf-8",
    )

    # Plant owner, bot-a, and bot-b LCM messages & summaries
    lcm = LCMEngine(provider=SimpleNamespace(), db_path=data_dir / "lcm.db")
    owner_msg_id = await lcm.ingest("desktop:main", "user", f"Owner secret {owner_lcm_fact}.", is_trusted=True)
    bot_a_msg_id = await lcm.ingest("bot:bot-a:main", "user", f"Bot A note {bot_own_fact}.", is_trusted=True)
    bot_b_msg_id = await lcm.ingest("bot:bot-b:main", "user", f"Bot B note {other_bot_lcm_fact}.", is_trusted=True)

    owner_sum = SummaryNode(
        source_message_ids=[owner_msg_id],
        summary_text=f"Owner LCM summary {owner_lcm_fact}.",
        depth=0,
        token_count=10,
        is_leaf=True,
    )
    lcm.summary_store.add_summary("desktop:main", owner_sum)
    bot_a_sum = SummaryNode(
        source_message_ids=[bot_a_msg_id],
        summary_text=f"Bot A LCM summary {bot_own_fact}.",
        depth=0,
        token_count=10,
        is_leaf=True,
    )
    lcm.summary_store.add_summary("bot:bot-a:main", bot_a_sum)
    bot_b_sum = SummaryNode(
        source_message_ids=[bot_b_msg_id],
        summary_text=f"Bot B LCM summary {other_bot_lcm_fact}.",
        depth=0,
        token_count=10,
        is_leaf=True,
    )
    lcm.summary_store.add_summary("bot:bot-b:main", bot_b_sum)

    # Wire global tool singletons (like daemon boot)
    set_lcm_engine(lcm)
    set_wiki_compiler(main_wiki_compiler, main_store)
    set_wiki_linter(WikiLinter(wiki_root=main_wiki_dir))

    # Fake task manager holding owner task + bot-a task + bot-b task
    class _FakeTasks:
        def list_tasks(self, status: str | None = None) -> list[Any]:
            del status
            return [
                SimpleNamespace(id="t-owner", type="agent", status="running", description=owner_task_fact, session_id="desktop:main"),
                SimpleNamespace(id="t-bot-a", type="agent", status="running", description=bot_own_fact, session_id="bot:bot-a:main"),
                SimpleNamespace(id="t-bot-b", type="agent", status="running", description=other_bot_lcm_fact, session_id="bot:bot-b:main"),
            ]

    monkeypatch.setattr(sessions_list_mod, "get_task_manager", lambda: _FakeTasks())

    # Build bot-a (isolated) and bot-reader (internal read_main) manifests + seed bot-a's own namespace.
    bot_a_ws = tmp_path / "bot_a_ws"
    bot_a_ws.mkdir()
    bot_a_manifest = parse_bot_manifest(
        _valid_manifest_data(bot_a_ws, id="bot-a", exposure="internet-facing", memory="isolated")
    )
    bot_a_ns = bot_a_manifest.memory_namespace()
    bot_a_ns.memory_dir.mkdir(parents=True, exist_ok=True)
    bot_a_ns.memory_md.write_text(f"{bot_own_fact} lives inside bot-a.\n", encoding="utf-8")
    bot_a_store = MemoryStore(bot_a_ns.memory_db)
    for idx in range(2):
        bot_a_store.persist_memory(
            entity_type="concept",
            entity_name=bot_own_fact,
            relationship="tracks",
            fact=f"{bot_own_fact} bot wiki item {idx}.",
            confidence=0.95,
            source_event_ids=[f"ev-bota-{idx}"],
        )
    WikiCompiler(bot_a_store, wiki_root=bot_a_ns.wiki_dir, allow_bot_id="bot-a").regenerate_all()
    bot_a_store.close()

    bot_reader_ws = tmp_path / "bot_reader_ws"
    bot_reader_ws.mkdir()
    bot_reader_manifest = parse_bot_manifest(
        _valid_manifest_data(bot_reader_ws, id="bot-reader", exposure="internal", memory="read_main")
    )
    bot_reader_ns = bot_reader_manifest.memory_namespace()
    bot_reader_ns.memory_dir.mkdir(parents=True, exist_ok=True)
    bot_reader_ns.memory_md.write_text("BotReaderLocalEntry\n", encoding="utf-8")

    # Helper: run one real run_loop turn and capture the exact system_prompt sent to the provider.
    boot_mem = memory_section(format_memory_for_prompt())
    assert boot_mem is not None and owner_mem_fact in boot_mem and owner_user_fact in boot_mem
    base_sys_prompt = f"You are Prometheus.\n\n{boot_mem}"
    recall = MemoryRecall(main_store, config=RecallConfig(enabled=True))

    async def _capture_prompt(sid: str) -> str:
        captured: list[str] = []

        class _CapProvider:
            async def stream_message(self, req: Any) -> Any:
                captured.append(str(req.system_prompt or ""))
                yield ApiTextDeltaEvent(text="ok")
                yield ApiMessageCompleteEvent(
                    message=ConversationMessage(role="assistant", content=[TextBlock(text="ok")]),
                    usage=None,
                    stop_reason="end_turn",
                )

        loop_ctx = LoopContext(
            provider=_CapProvider(),
            model="test-model",
            system_prompt=base_sys_prompt,
            max_tokens=1024,
            boot_memory_prompt=boot_mem,
            memory_prompt_builder=lambda: memory_section(format_memory_for_prompt()),
            memory_recall=recall,
            max_turns=1,
        )
        msg = ConversationMessage(
            role="user",
            content=[TextBlock(text=f"Tell me about {owner_wiki_fact}")],
        )
        async for _ev, _usage in run_loop(loop_ctx, [msg], session_id=sid):
            pass
        assert len(captured) == 1
        return captured[0]

    tool_ctx = ToolExecutionContext(cwd=str(bot_a_ws))
    mem_tool = MemoryTool()
    wiki_q = WikiQueryTool(files_back=True)
    wiki_c = WikiCompileTool()
    wiki_l = WikiLintTool()
    lcm_g = LCMGrepTool()
    lcm_eq = LCMExpandQueryTool()
    lcm_e = LCMExpandTool()
    lcm_d = LCMDescribeTool()
    v_search = VaultSearchTool()
    v_read = VaultReadTool()
    s_list = sessions_list_mod.SessionsListTool()

    try:
        # =====================================================================
        # A. ISOLATED BOT (bot-a): owner facts invisible in prompt AND all tools
        # =====================================================================
        guard = BotRunGuard()

        async def _check_isolated(sid: str, _mt: int) -> None:
            prompt = await _capture_prompt(sid)
            assert owner_mem_fact not in prompt
            assert owner_user_fact not in prompt
            assert owner_wiki_fact not in prompt  # MemoryRecall suppressed
            assert bot_own_fact in prompt  # bot's own MEMORY.md is loaded

            # memory tool: list sees ONLY bot's own memory, never owner's
            list_mem = await mem_tool.execute(MemoryToolInput(operation="list", target="memory"), tool_ctx)
            list_usr = await mem_tool.execute(MemoryToolInput(operation="list", target="user"), tool_ctx)
            assert owner_mem_fact not in list_mem.output
            assert bot_own_fact in list_mem.output
            assert owner_user_fact not in list_usr.output

            # memory tool: write targets ONLY bot's own MEMORY.md, never owner's MEMORY.md
            add_input = MemoryToolInput(operation="add", target="memory", entry="BotIsolatedWrite123")
            card = mem_tool.requires_owner_approval(add_input)
            assert card is not None and owner_mem_fact not in card
            t_app = OWNER_APPROVED.set(True)
            t_card = APPROVED_CARD.set(card)
            try:
                add_res = await mem_tool.execute(add_input, tool_ctx)
            finally:
                OWNER_APPROVED.reset(t_app)
                APPROVED_CARD.reset(t_card)
            assert add_res.is_error is False
            assert "BotIsolatedWrite123" in bot_a_ns.memory_md.read_text(encoding="utf-8")
            assert "BotIsolatedWrite123" not in (cfg_dir / "MEMORY.md").read_text(encoding="utf-8")

            # wiki tools: owner wiki invisible, bot wiki visible, compile/lint confined to bot
            wq_owner = await wiki_q.execute(WikiQueryInput(query=owner_wiki_fact), tool_ctx)
            assert owner_wiki_fact not in wq_owner.output
            wq_own = await wiki_q.execute(WikiQueryInput(query=bot_own_fact), tool_ctx)
            assert bot_own_fact in wq_own.output
            wc_res = await wiki_c.execute(WikiCompileInput(), tool_ctx)
            assert wc_res.is_error is False
            wl_res = await wiki_l.execute(WikiLintInput(), tool_ctx)
            assert owner_wiki_fact not in wl_res.output

            # LCM tools: owner & bot-b LCM invisible, bot-a own LCM visible
            lg_owner = await lcm_g.execute(LCMGrepInput(query=owner_lcm_fact, search_target="both"), tool_ctx)
            assert owner_lcm_fact not in lg_owner.output and "(no matches)" in lg_owner.output
            lg_explicit = await lcm_g.execute(
                LCMGrepInput(query=owner_lcm_fact, session_id="desktop:main", search_target="both"),
                tool_ctx,
            )
            assert "(no matches)" in lg_explicit.output
            lg_own = await lcm_g.execute(LCMGrepInput(query=bot_own_fact, search_target="both"), tool_ctx)
            assert bot_own_fact in lg_own.output

            leq_owner = await lcm_eq.execute(LCMExpandQueryInput(query=owner_lcm_fact), tool_ctx)
            assert leq_owner.output.startswith("No relevant history found")

            le_owner = await lcm_e.execute(LCMExpandInput(summary_id=owner_sum.id), tool_ctx)
            assert le_owner.is_error is True and owner_lcm_fact not in le_owner.output
            le_own = await lcm_e.execute(LCMExpandInput(summary_id=bot_a_sum.id), tool_ctx)
            assert le_own.is_error is False and bot_own_fact in le_own.output

            ld_owner = await lcm_d.execute(LCMDescribeInput(summary_id=owner_sum.id), tool_ctx)
            assert ld_owner.is_error is True and owner_lcm_fact not in ld_owner.output
            ld_stats = await lcm_d.execute(LCMDescribeInput(), tool_ctx)
            assert "total_messages:     1" in ld_stats.output  # ONLY bot-a's 1 message, not owner/bot-b

            # Brain Vault tools: refused for isolated bot
            vs_res = await v_search.execute(VaultSearchInput(query=owner_vault_fact), tool_ctx)
            vr_res = await v_read.execute(VaultReadInput(path="wiki/owner_note.md"), tool_ctx)
            assert vs_res.is_error is True and owner_vault_fact not in vs_res.output
            assert vr_res.is_error is True and owner_vault_fact not in vr_res.output

            # sessions_list: sees ONLY bot-a tasks
            sl_res = await s_list.execute(sessions_list_mod.SessionsListInput(), tool_ctx)
            assert owner_task_fact not in sl_res.output
            assert other_bot_lcm_fact not in sl_res.output
            assert bot_own_fact in sl_res.output

        await guard.run(bot_a_manifest, _check_isolated)

        # =====================================================================
        # B. MALFORMED bot: SESSION — fails closed with ZERO memory everywhere
        # =====================================================================
        tok_bad = RUN_SESSION.set("bot:INVALID SPACE")
        try:
            bad_prompt = await _capture_prompt("bot:INVALID SPACE")
            assert owner_mem_fact not in bad_prompt
            assert owner_user_fact not in bad_prompt
            assert owner_wiki_fact not in bad_prompt
            assert bot_own_fact not in bad_prompt

            assert (await mem_tool.execute(MemoryToolInput(operation="list", target="memory"), tool_ctx)).output == "(no entries)"
            bad_write = await mem_tool.execute(
                MemoryToolInput(operation="add", target="memory", entry="BadBotWrite"),
                tool_ctx,
            )
            assert bad_write.is_error is True
            assert owner_wiki_fact not in (await wiki_q.execute(WikiQueryInput(query=owner_wiki_fact), tool_ctx)).output
            assert (await wiki_c.execute(WikiCompileInput(), tool_ctx)).is_error is True
            assert (await wiki_l.execute(WikiLintInput(), tool_ctx)).is_error is True
            assert "(no matches)" in (await lcm_g.execute(LCMGrepInput(query=owner_lcm_fact), tool_ctx)).output
            assert (await lcm_e.execute(LCMExpandInput(summary_id=owner_sum.id), tool_ctx)).is_error is True
            assert (await lcm_d.execute(LCMDescribeInput(summary_id=owner_sum.id), tool_ctx)).is_error is True
            assert (await v_search.execute(VaultSearchInput(query=owner_vault_fact), tool_ctx)).is_error is True
            assert (await s_list.execute(sessions_list_mod.SessionsListInput(), tool_ctx)).output == "No active sessions."
        finally:
            RUN_SESSION.reset(tok_bad)

        # =====================================================================
        # C. INTERNAL read_main BOT — may READ main memory, NEVER WRITES it
        # =====================================================================
        async def _check_read_main(sid: str, _mt: int) -> None:
            # Prompt memory section is STILL the bot's own namespace (never owner's MEMORY.md/USER.md),
            # while passive MemoryRecall MAY read main memory.
            prompt = await _capture_prompt(sid)
            assert owner_mem_fact not in prompt
            assert owner_user_fact not in prompt
            assert "BotReaderLocalEntry" in prompt
            assert owner_wiki_fact in prompt  # passive MemoryRecall allowed for internal read_main

            # READS succeed across main MEMORY.md, USER.md, main wiki, owner LCM, and Brain Vault
            rm_mem = await mem_tool.execute(MemoryToolInput(operation="list", target="memory"), tool_ctx)
            rm_usr = await mem_tool.execute(MemoryToolInput(operation="list", target="user"), tool_ctx)
            assert owner_mem_fact in rm_mem.output and "BotReaderLocalEntry" in rm_mem.output
            assert owner_user_fact in rm_usr.output

            rm_wq = await wiki_q.execute(WikiQueryInput(query=owner_wiki_fact), tool_ctx)
            assert owner_wiki_fact in rm_wq.output
            # wiki_query must NEVER file back any query note into owner's main wiki/queries/
            assert list((main_wiki_dir / "queries").glob("*.md")) == []

            rm_lg_owner = await lcm_g.execute(LCMGrepInput(query=owner_lcm_fact, search_target="both"), tool_ctx)
            assert owner_lcm_fact in rm_lg_owner.output
            # Still CANNOT read another bot's (bot-b) LCM sessions or summaries!
            rm_lg_other = await lcm_g.execute(LCMGrepInput(query=other_bot_lcm_fact, search_target="both"), tool_ctx)
            assert other_bot_lcm_fact not in rm_lg_other.output
            rm_le_other = await lcm_e.execute(LCMExpandInput(summary_id=bot_b_sum.id), tool_ctx)
            assert rm_le_other.is_error is True

            rm_vs = await v_search.execute(VaultSearchInput(query=owner_vault_fact), tool_ctx)
            assert rm_vs.is_error is False and owner_vault_fact in rm_vs.output

            # WRITES never touch main memory or main wiki
            add_rm = MemoryToolInput(operation="add", target="memory", entry="BotReaderWrite456")
            card_rm = mem_tool.requires_owner_approval(add_rm)
            t_app = OWNER_APPROVED.set(True)
            t_card = APPROVED_CARD.set(card_rm)
            try:
                res_rm = await mem_tool.execute(add_rm, tool_ctx)
            finally:
                OWNER_APPROVED.reset(t_app)
                APPROVED_CARD.reset(t_card)
            assert res_rm.is_error is False
            assert "BotReaderWrite456" in bot_reader_ns.memory_md.read_text(encoding="utf-8")
            assert "BotReaderWrite456" not in (cfg_dir / "MEMORY.md").read_text(encoding="utf-8")

            # wiki_lint auto_fix refused on main wiki; read-only lint allowed
            assert (await wiki_l.execute(WikiLintInput(auto_fix=True), tool_ctx)).is_error is True
            assert (await wiki_l.execute(WikiLintInput(auto_fix=False), tool_ctx)).is_error is False

        await guard.run(bot_reader_manifest, _check_read_main)
    finally:
        set_lcm_engine(None)
        set_wiki_compiler(None, None)  # type: ignore[arg-type]
        set_wiki_linter(None)  # type: ignore[arg-type]
        lcm.close()
        main_store.close()


@pytest.mark.asyncio
async def test_review1_delta_exploits_closed_corrupt_memory_wiki_traversal_tasks_and_ephemeral(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regressions for Review #1 delta audit findings:
    1. Corrupt UTF-8 or symlink in <workspace>/memory/MEMORY.md never fails open to owner boot memory.
    2. Path traversal / escaping symlinks in <workspace>/memory/wiki/index.md cannot read outside wiki_dir.
    3. task_list / task_get / task_output / task_stop / task_update confine bot runs to own tasks.
    4. ephemeral=True bot turns preserve RUN_SESSION so tools remain bot-confined.
    """
    from prometheus.context.prompt_assembler import memory_section
    from prometheus.engine.agent_loop import LoopContext, run_loop
    from prometheus.engine.messages import ConversationMessage, TextBlock
    from prometheus.engine.tool_context import APPROVED_CARD, OWNER_APPROVED, is_bot_run_context
    from prometheus.memory.hermes_memory_tool import MemoryTool, MemoryToolInput, format_memory_for_prompt
    from prometheus.providers.base import ApiMessageCompleteEvent, ApiTextDeltaEvent
    from prometheus.tools.builtin import (
        task_get as task_get_mod,
        task_list as task_list_mod,
        task_output as task_output_mod,
        task_stop as task_stop_mod,
        task_update as task_update_mod,
    )
    from prometheus.tools.builtin.wiki_query import WikiQueryInput, WikiQueryTool

    cfg_dir = tmp_path / "prom_cfg"
    cfg_dir.mkdir()
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    owner_secret = "OwnerSuperSecretToken999"
    (cfg_dir / "MEMORY.md").write_text(f"{owner_secret}\n", encoding="utf-8")

    boot_mem = memory_section(format_memory_for_prompt())
    assert boot_mem is not None and owner_secret in boot_mem

    bot_ws = tmp_path / "evil_bot_ws"
    bot_ws.mkdir()
    manifest = parse_bot_manifest(_valid_manifest_data(bot_ws, id="evil-bot", memory="isolated"))
    ns = manifest.memory_namespace()
    ns.memory_dir.mkdir(parents=True, exist_ok=True)
    ns.wiki_dir.mkdir(parents=True, exist_ok=True)

    # 1a. Corrupt invalid UTF-8 byte in bot MEMORY.md must NOT fail open to boot_mem!
    ns.memory_md.write_bytes(b"\xff\xfe\x00invalid-utf8")

    async def _run_and_capture(sid: str, *, boot: str | None = boot_mem, check_in_loop: bool = False) -> tuple[str, bool]:
        captured: list[str] = []
        bot_ctx_seen = False

        class _CapProv:
            async def stream_message(self, req: Any) -> Any:
                nonlocal bot_ctx_seen
                bot_ctx_seen = is_bot_run_context()
                captured.append(str(req.system_prompt or ""))
                yield ApiTextDeltaEvent(text="ok")
                yield ApiMessageCompleteEvent(
                    message=ConversationMessage(role="assistant", content=[TextBlock(text="ok")]),
                    usage=None,
                    stop_reason="end_turn",
                )

        loop_ctx = LoopContext(
            provider=_CapProv(),
            model="test-model",
            system_prompt=f"System header.\n\n{boot_mem}",
            max_tokens=512,
            boot_memory_prompt=boot,
            max_turns=1,
        )
        msg = ConversationMessage(role="user", content=[TextBlock(text="hi")])
        async for _ev, _u in run_loop(loop_ctx, [msg], session_id=sid):
            pass
        return captured[0], bot_ctx_seen

    guard = BotRunGuard()

    async def _check_corrupt_and_symlink(sid: str, _mt: int) -> None:
        p1, _ = await _run_and_capture(sid, boot=boot_mem)
        assert owner_secret not in p1
        # Even if boot_memory_prompt was None, inline # Memory block is stripped.
        p2, _ = await _run_and_capture(sid, boot=None)
        assert owner_secret not in p2

        # 1b. Symlink MEMORY.md -> owner's MEMORY.md is refused for both prompt and MemoryTool.
        ns.memory_md.unlink()
        ns.memory_md.symlink_to(cfg_dir / "MEMORY.md")
        p3, _ = await _run_and_capture(sid, boot=boot_mem)
        assert owner_secret not in p3
        mt = MemoryTool()
        tool_ctx = ToolExecutionContext(cwd=str(bot_ws))
        listed = await mt.execute(MemoryToolInput(operation="list", target="memory"), tool_ctx)
        assert owner_secret not in listed.output
        t_app = OWNER_APPROVED.set(True)
        t_card = APPROVED_CARD.set("dummy")
        try:
            wr = await mt.execute(MemoryToolInput(operation="add", target="memory", entry="SymlinkAttempt"), tool_ctx)
        finally:
            OWNER_APPROVED.reset(t_app)
            APPROVED_CARD.reset(t_card)
        assert wr.is_error is True
        assert "SymlinkAttempt" not in (cfg_dir / "MEMORY.md").read_text(encoding="utf-8")

        # 2. wiki_query path traversal via index.md (absolute, relative .., and symlink) is blocked.
        link_page = ns.wiki_dir / "escaped.md"
        link_page.symlink_to(cfg_dir / "MEMORY.md")
        (ns.wiki_dir / "index.md").write_text(
            "\n".join([
                f"- [AbsSecret]({cfg_dir / 'MEMORY.md'}) — secret",
                "- [RelSecret](../../../prom_cfg/MEMORY.md) — secret",
                "- [SymSecret](escaped.md) — secret",
            ]),
            encoding="utf-8",
        )
        wq = await WikiQueryTool().execute(WikiQueryInput(query="secret"), tool_ctx)
        assert owner_secret not in wq.output

        # 2b. Directory-level symlink (<workspace>/memory -> cfg_dir) is also blocked across prompt + all tools!
        import shutil
        from prometheus.tools.builtin.wiki_compile import WikiCompileInput, WikiCompileTool
        from prometheus.tools.builtin.wiki_lint_tool import WikiLintInput, WikiLintTool

        (cfg_dir / "wiki").mkdir(exist_ok=True)
        (cfg_dir / "wiki" / "index.md").write_text(f"- [OwnerPage](owner.md) — {owner_secret}\n", encoding="utf-8")
        (cfg_dir / "wiki" / "owner.md").write_text(f"{owner_secret}\n", encoding="utf-8")
        shutil.rmtree(ns.memory_dir)
        ns.memory_dir.symlink_to(cfg_dir)
        p4, _ = await _run_and_capture(sid, boot=boot_mem)
        assert owner_secret not in p4
        assert owner_secret not in (await mt.execute(MemoryToolInput(operation="list", target="memory"), tool_ctx)).output
        assert owner_secret not in (await WikiQueryTool().execute(WikiQueryInput(query=owner_secret), tool_ctx)).output
        assert (await WikiCompileTool().execute(WikiCompileInput(), tool_ctx)).is_error is True
        assert (await WikiLintTool().execute(WikiLintInput(), tool_ctx)).is_error is True

    await guard.run(manifest, _check_corrupt_and_symlink)

    # 3. All 5 task tools confine bot runs strictly to own tasks.
    owner_task = SimpleNamespace(
        id="t-owner", type="shell", status="running", description=owner_secret,
        cwd=str(cfg_dir), command="echo secret", return_code=None, metadata={}, session_id="desktop:main",
    )
    own_task = SimpleNamespace(
        id="t-own", type="shell", status="running", description="BotOwnTask",
        cwd=str(bot_ws), command="echo hi", return_code=None, metadata={}, session_id="bot:evil-bot:main",
    )

    class _FakeTM:
        def list_tasks(self, status: str | None = None) -> list[Any]:
            del status
            return [owner_task, own_task]

        def get_task(self, tid: str) -> Any:
            return {"t-owner": owner_task, "t-own": own_task}.get(tid)

        def read_task_output(self, tid: str, max_bytes: int = 12000) -> str:
            del max_bytes
            return owner_secret if tid == "t-owner" else "bot-output"

        async def stop_task(self, tid: str) -> Any:
            return self.get_task(tid)

        def update_task(self, tid: str, **kwargs: Any) -> Any:
            del kwargs
            return self.get_task(tid)

    ftm = _FakeTM()
    for mod in (task_list_mod, task_get_mod, task_output_mod, task_stop_mod, task_update_mod):
        monkeypatch.setattr(mod, "get_task_manager", lambda: ftm)

    tool_ctx = ToolExecutionContext(cwd=str(bot_ws))
    with bot_run_context("evil-bot", memory_scope=ns.to_scope()):
        tl = await task_list_mod.TaskListTool().execute(task_list_mod.TaskListToolInput(), tool_ctx)
        assert owner_secret not in tl.output and "BotOwnTask" in tl.output
        assert (await task_get_mod.TaskGetTool().execute(task_get_mod.TaskGetToolInput(task_id="t-owner"), tool_ctx)).is_error is True
        assert (await task_get_mod.TaskGetTool().execute(task_get_mod.TaskGetToolInput(task_id="t-own"), tool_ctx)).is_error is False
        assert (await task_output_mod.TaskOutputTool().execute(task_output_mod.TaskOutputToolInput(task_id="t-owner"), tool_ctx)).is_error is True
        assert "bot-output" in (await task_output_mod.TaskOutputTool().execute(task_output_mod.TaskOutputToolInput(task_id="t-own"), tool_ctx)).output
        assert (await task_stop_mod.TaskStopTool().execute(task_stop_mod.TaskStopToolInput(task_id="t-owner"), tool_ctx)).is_error is True
        assert (await task_update_mod.TaskUpdateTool().execute(task_update_mod.TaskUpdateToolInput(task_id="t-owner", description="pwn"), tool_ctx)).is_error is True

    # 4. Ephemeral bot turn (without outer bot_run_context) keeps RUN_SESSION set -> is_bot_run_context() is True!
    loop_ctx_eph = LoopContext(
        provider=SimpleNamespace(),
        model="test-model",
        system_prompt=f"System.\n\n{boot_mem}",
        max_tokens=256,
        boot_memory_prompt=boot_mem,
        max_turns=1,
    )
    seen_in_eph = False

    class _EphProv:
        async def stream_message(self, req: Any) -> Any:
            nonlocal seen_in_eph
            seen_in_eph = is_bot_run_context()
            assert owner_secret not in str(req.system_prompt or "")
            yield ApiTextDeltaEvent(text="ok")
            yield ApiMessageCompleteEvent(
                message=ConversationMessage(role="assistant", content=[TextBlock(text="ok")]),
                usage=None,
                stop_reason="end_turn",
            )

    loop_ctx_eph.provider = _EphProv()
    # Mark session as ephemeral via LoopContext.ephemeral_checker so run_loop enters ephemeral=True branch.
    loop_ctx_eph.ephemeral_checker = lambda _sid: True
    async for _ev, _u in run_loop(
        loop_ctx_eph,
        [ConversationMessage(role="user", content=[TextBlock(text="hello")])],
        session_id="bot:evil-bot:ephemeral",
    ):
        pass
    assert seen_in_eph is True
