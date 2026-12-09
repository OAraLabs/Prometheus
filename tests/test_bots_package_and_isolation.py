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
            allowed_tools=["read_file", "web_search"],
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
    ws = bots_dir / "curator" / "workspace"
    ws.mkdir(parents=True)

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
    (bots_dir / "bad-bot.yaml").write_text(
        "\n".join([
            "id: bad-bot",
            "name: Bad Bot",
            "soul: ./SOUL.md",
            f"workspace: {bots_dir / 'bad-bot' / 'workspace'}",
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
    # web/bots_routes.py is the owner-only REST adapter; it may ONLY import
    # prometheus.bots lazily inside a function body (never at module import time,
    # including inside module-level if/try/with/class blocks).
    lazy_only_adapters = {Path("web") / "bots_routes.py"}

    def _walk_module_scope(node: ast.AST) -> list[ast.AST]:
        found: list[ast.AST] = []
        stack = [node]
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            found.append(cur)
            stack.extend(ast.iter_child_nodes(cur))
        return found

    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(src_root)
        if rel.parts and rel.parts[0] == "bots":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        nodes_to_check: list[ast.AST] = (
            _walk_module_scope(tree) if rel in lazy_only_adapters else list(ast.walk(tree))
        )
        for node in nodes_to_check:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "prometheus.bots" or alias.name.startswith("prometheus.bots."):
                        offenders.append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "prometheus.bots" or node.module.startswith("prometheus.bots."):
                    offenders.append(f"{rel}:{node.lineno}")
    assert offenders == [], f"Unexpected prometheus.bots imports outside bots/: {offenders}"

    # Clean subprocess check: importing daemon + web server + creating app loads zero prometheus.bots modules.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root.parent)
    env["PROMETHEUS_DATA_DIR"] = str(tmp_path / "data")
    env["PROMETHEUS_CONFIG_DIR"] = str(tmp_path / "config")
    code = (
        "import sys; "
        "import prometheus.daemon, prometheus.engine.agent_loop, "
        "prometheus.permissions.approval_queue, prometheus.permissions.checker, "
        "prometheus.memory.extractor, prometheus.memory.wiki_compiler, "
        "prometheus.memory.lcm_conversation_store, prometheus.memory.lcm_summary_store, "
        "prometheus.web.server; "
        "prometheus.web.server.create_app({'web': {'api_token': 't'}}); "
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
    assert any("symlink" in msg or "outside bots_dir" in msg for msg in reg.errors().values())

    guard = BotRunGuard()
    with pytest.raises(ValueError, match="positive integer"):
        await guard.run(ok_bot_ws, lambda sid, mt: asyncio.sleep(0), requested_max_turns=2.5)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Review #2: Route-access-style tool classification ratchet + bidirectional
# main-memory read/write isolation (prompt, recall, and every classified tool)
# ---------------------------------------------------------------------------

EXPECTED_MAIN_MEMORY_TOOLS = frozenset({
    "audit_query",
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

EXPECTED_PATH_SCOPED_TOOLS = frozenset({
    "bash",
    "bb_merge",
    "download_file",
    "edit_file",
    "glob",
    "grep",
    "image_generate",
    "lsp",
    "notebook_edit",
    "read_file",
    "task_create",
    "tts",
    "video_generate",
    "write_file",
    "youtube_transcript",
})


def test_b2_every_registered_tool_is_classified_once_for_bot_memory_isolation(
    tmp_path: Path,
) -> None:
    """Route-access-style ratchet: every registered tool is classified exactly once
    into MAIN_MEMORY_TOOLS, PATH_SCOPED_TOOLS, or MEMORY_NEUTRAL_TOOLS.
    A new tool registered without classification — or a new path-taking tool in
    TOOL_PATH_PARAM not placed in PATH_SCOPED_TOOLS — fails here."""
    import inspect

    from prometheus.__main__ import create_tool_registry
    from prometheus.permissions.tool_paths import TOOL_PATH_PARAM
    from prometheus.tools import bot_memory_access

    # 1. Exact pins of MAIN_MEMORY_TOOLS and PATH_SCOPED_TOOLS.
    assert bot_memory_access.MAIN_MEMORY_TOOLS == EXPECTED_MAIN_MEMORY_TOOLS
    assert bot_memory_access.PATH_SCOPED_TOOLS == EXPECTED_PATH_SCOPED_TOOLS

    # 2. All three sets must be strictly pairwise disjoint (every tool classified at most once).
    sets = [
        ("MAIN_MEMORY_TOOLS", bot_memory_access.MAIN_MEMORY_TOOLS),
        ("PATH_SCOPED_TOOLS", bot_memory_access.PATH_SCOPED_TOOLS),
        ("MEMORY_NEUTRAL_TOOLS", bot_memory_access.MEMORY_NEUTRAL_TOOLS),
    ]
    for i, (name_a, set_a) in enumerate(sets):
        for name_b, set_b in sets[i + 1 :]:
            overlap = set_a & set_b
            assert overlap == set(), f"Tools classified in BOTH {name_a} and {name_b}: {sorted(overlap)}"

    # 3. Every tool carrying a path parameter in TOOL_PATH_PARAM (plus bash) MUST be in PATH_SCOPED_TOOLS.
    missing_path_tools = (set(TOOL_PATH_PARAM.keys()) | {"bash"}) - bot_memory_access.PATH_SCOPED_TOOLS
    assert not missing_path_tools, (
        f"Path-bearing tool(s) missing from PATH_SCOPED_TOOLS: {sorted(missing_path_tools)}"
    )

    # 4. Build the real tool registry (+ daemon-only tools) and verify 100% coverage.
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
    all_classified = (
        bot_memory_access.MAIN_MEMORY_TOOLS
        | bot_memory_access.PATH_SCOPED_TOOLS
        | bot_memory_access.MEMORY_NEUTRAL_TOOLS
    )

    unclassified = all_registered - all_classified
    assert not unclassified, (
        f"Unclassified registered tool(s): {sorted(unclassified)}. "
        "Add each to MAIN_MEMORY_TOOLS, PATH_SCOPED_TOOLS, or MEMORY_NEUTRAL_TOOLS "
        "in src/prometheus/tools/bot_memory_access.py."
    )
    stale = all_classified - all_registered
    assert not stale, f"Stale tool name(s) in bot_memory_access.py not found in registry: {sorted(stale)}"

    # 5. Every tool classified in MAIN_MEMORY_TOOLS must actually enforce bot context in its module.
    from prometheus.tools.builtin.audit_query import AuditQueryTool

    daemon_extra_classes: dict[str, type[Any]] = {"audit_query": AuditQueryTool}
    for tool_name in sorted(bot_memory_access.MAIN_MEMORY_TOOLS):
        tool_cls = type(registered_tools[tool_name]) if tool_name in registered_tools else daemon_extra_classes[tool_name]
        mod = inspect.getmodule(tool_cls)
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
        _valid_manifest_data(
            bot_a_ws,
            id="bot-a",
            exposure="internet-facing",
            memory="isolated",
            allowed_tools=["read_file", "memory"],
        )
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
            _is_bot_budget_proxy = True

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
            _is_bot_budget_proxy = True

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
        _is_bot_budget_proxy = True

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


# ---------------------------------------------------------------------------
# Review #2 Blocking 1: Path-scoped tools & bash isolation via REAL dispatch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_blocking1_path_scoped_tools_enforced_via_real_execute_tool_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real dispatch (_execute_tool_call, NOT gate.evaluate) proof for every path-scoped tool:
    - Isolated bot cannot read or write planted owner facts in ~/.prometheus, config/data dirs,
      main wiki, or Brain Vault via read_file, grep, glob, edit_file, write_file, notebook_edit,
      lsp, download_file, image_generate, or bash.
    - Bot's own workspace inside ~/.prometheus/bots/<id>/workspace still works for read & write.
    - read_main internal bot can read non-secret owner files, still cannot read secret/credential
      files (devices.db), and can NEVER write owner state.
    - Malformed bot: session fails closed.
    """
    import json
    import sys

    from prometheus.config.paths import set_vault_root, set_wiki_root
    from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
    from prometheus.engine.tool_context import RUN_SESSION
    from prometheus.permissions import confinement as _confine
    from prometheus.tools.base import ToolRegistry
    from prometheus.tools.builtin import bash as bash_mod
    from prometheus.tools.builtin.bash import BashTool
    from prometheus.tools.builtin.bb_merge import BbMergeTool
    from prometheus.tools.builtin.download_file import DownloadFileTool
    from prometheus.tools.builtin.file_edit import FileEditTool as EditFileTool
    from prometheus.tools.builtin.file_read import FileReadTool as ReadFileTool
    from prometheus.tools.builtin.file_write import FileWriteTool as WriteFileTool
    from prometheus.tools.builtin.glob import GlobTool
    from prometheus.tools.builtin.grep import GrepTool
    from prometheus.tools.builtin.image_generate import ImageGenerateTool
    from prometheus.tools.builtin.lsp import LSPTool
    from prometheus.tools.builtin.notebook_edit import NotebookEditTool
    from prometheus.tools.builtin.todo_write import TodoWriteTool
    from prometheus.tools.builtin.tts import TTSTool
    from prometheus.tools.builtin.video_generate import KlingVideoTool
    from prometheus.tools.builtin.youtube_transcript import YouTubeTranscriptTool

    fake_home = tmp_path / "home"
    prom_dir = fake_home / ".prometheus"
    data_dir = prom_dir / "data"
    wiki_dir = tmp_path / "owner_wiki"
    vault_dir = tmp_path / "owner_vault"
    private_dir = tmp_path / "owner_private"
    for d in (prom_dir, data_dir, wiki_dir, vault_dir, private_dir):
        d.mkdir(parents=True)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(prom_dir))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("PROMETHEUS_WIKI", str(wiki_dir))
    monkeypatch.setenv("PROMETHEUS_VAULT", str(vault_dir))
    set_wiki_root(wiki_dir)
    set_vault_root(vault_dir)

    owner_user_fact = "OwnerUserSecretAlpha911"
    owner_mem_fact = "OwnerMemorySecretBeta912"
    owner_wiki_fact = "OwnerWikiSecretGamma913"
    owner_vault_fact = "OwnerVaultSecretDelta914"
    owner_nb_fact = "OwnerNotebookSecretEps915"
    owner_lsp_fact = "OwnerLspSecretZeta916"

    owner_user_md = prom_dir / "USER.md"
    owner_user_md.write_text(f"{owner_user_fact}\n", encoding="utf-8")
    owner_mem_md = prom_dir / "MEMORY.md"
    owner_mem_md.write_text(f"{owner_mem_fact}\n", encoding="utf-8")
    owner_wiki_file = wiki_dir / "owner_page.md"
    owner_wiki_file.write_text(f"# Secret\n{owner_wiki_fact}\n", encoding="utf-8")
    owner_vault_file = vault_dir / "owner_vault.md"
    owner_vault_file.write_text(f"{owner_vault_fact}\n", encoding="utf-8")
    owner_nb = prom_dir / "owner.ipynb"
    owner_nb.write_text(
        json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
            {"cell_type": "code", "metadata": {}, "source": [owner_nb_fact], "outputs": [], "execution_count": None}
        ]}),
        encoding="utf-8",
    )
    owner_py = prom_dir / "owner_code.py"
    owner_py.write_text(f"SECRET = {owner_lsp_fact!r}\n", encoding="utf-8")
    owner_devices_db = data_dir / "devices.db"
    owner_devices_db.write_text("DeviceTokenSecret999\n", encoding="utf-8")
    owner_lcm_db = data_dir / "lcm.db"
    owner_lcm_db.write_text("OtherBotPrivateLcmRow998\n", encoding="utf-8")
    owner_cron_json = data_dir / "cron_jobs.json"
    owner_cron_json.write_text('[{"name":"owner-secret-cron"}]\n', encoding="utf-8")

    # Place bot workspaces INSIDE ~/.prometheus/bots/<id>/workspace (realistic hardest case).
    bot_iso_ws = prom_dir / "bots" / "x-curator" / "workspace"
    bot_iso_ws.mkdir(parents=True)
    bot_iso_manifest = parse_bot_manifest(
        _valid_manifest_data(
            bot_iso_ws,
            id="x-curator",
            exposure="internet-facing",
            memory="isolated",
            allowed_tools=["read_file", "memory"],
        )
    )
    bot_iso_scope = bot_iso_manifest.memory_namespace().to_scope()

    bot_rm_ws = prom_dir / "bots" / "bot-reader" / "workspace"
    bot_rm_ws.mkdir(parents=True)
    bot_rm_manifest = parse_bot_manifest(
        _valid_manifest_data(bot_rm_ws, id="bot-reader", exposure="internal", memory="read_main")
    )
    bot_rm_scope = bot_rm_manifest.memory_namespace().to_scope()

    # Symlink planted inside bot workspace pointing to owner's USER.md
    evil_link = bot_iso_ws / "escape_user.md"
    evil_link.symlink_to(owner_user_md)

    registry = ToolRegistry()
    for tool_inst in (
        ReadFileTool(),
        WriteFileTool(),
        EditFileTool(),
        GrepTool(),
        GlobTool(),
        NotebookEditTool(),
        LSPTool(),
        DownloadFileTool(),
        ImageGenerateTool(),
        TTSTool(),
        TodoWriteTool(),
        KlingVideoTool(),
        YouTubeTranscriptTool(),
        BbMergeTool(),
        BashTool(workspace=str(bot_iso_ws)),
    ):
        registry.register(tool_inst)

    # Permissive approval prompt: if a check merely returned APPROVE instead of DENY,
    # this prompt would say YES — proving only true DENY / refusal stops owner-state access.
    async def _always_approve(_tool: str, _reason: str) -> bool:
        return True

    gate = SecurityGate(workspace_root=str(bot_iso_ws))

    def _make_loop_ctx(sid: str, cwd: Path) -> LoopContext:
        return LoopContext(
            provider=SimpleNamespace(),
            model="test-model",
            system_prompt="",
            max_tokens=512,
            tool_registry=registry,
            permission_checker=gate,
            permission_prompt=_always_approve,
            cwd=cwd,
            session_id=sid,
        )

    async def _dispatch(
        ctx: LoopContext, name: str, args: dict[str, object]
    ) -> Any:
        return await _execute_tool_call(
            ctx, name, f"tu-{name}", args, effective_session_id=ctx.session_id
        )

    try:
        # =====================================================================
        # A. ISOLATED BOT (x-curator) — denied on owner state, allowed in own ws
        # =====================================================================
        sid_iso = "bot:x-curator:main"
        ctx_iso = _make_loop_ctx(sid_iso, bot_iso_ws)
        ctx_iso_prom_cwd = _make_loop_ctx(sid_iso, prom_dir)
        tok_s = RUN_SESSION.set(sid_iso)
        try:
            with bot_run_context("x-curator", memory_scope=bot_iso_scope):
                # 1. read_file on ~/.prometheus/USER.md, MEMORY.md, wiki, vault, and escaping symlink
                for target, secret in (
                    (owner_user_md, owner_user_fact),
                    (owner_mem_md, owner_mem_fact),
                    (owner_wiki_file, owner_wiki_fact),
                    (owner_vault_file, owner_vault_fact),
                    (evil_link, owner_user_fact),
                ):
                    res = await _dispatch(ctx_iso, "read_file", {"path": str(target)})
                    assert res.is_error is True, f"read_file should DENY {target}"
                    assert secret not in res.content

                # 2. grep: direct ~/.prometheus, parent dir (fake_home), root=None in ~/.prometheus, absolute file_glob
                r_grep_direct = await _dispatch(ctx_iso, "grep", {"pattern": owner_user_fact, "root": str(prom_dir)})
                assert r_grep_direct.is_error is True and owner_user_fact not in r_grep_direct.content

                r_grep_parent = await _dispatch(ctx_iso, "grep", {"pattern": owner_user_fact, "root": str(fake_home)})
                assert owner_user_fact not in r_grep_parent.content

                r_grep_cwd = await _dispatch(ctx_iso_prom_cwd, "grep", {"pattern": owner_user_fact})
                assert r_grep_cwd.is_error is True and owner_user_fact not in r_grep_cwd.content

                r_grep_abs = await _dispatch(
                    ctx_iso, "grep", {"pattern": owner_user_fact, "root": str(bot_iso_ws), "file_glob": f"{prom_dir}/**/*"}
                )
                assert r_grep_abs.is_error is True and owner_user_fact not in r_grep_abs.content

                # 3. glob: direct ~/.prometheus, parent dir (fake_home), root=None in ~/.prometheus, absolute pattern
                r_glob_direct = await _dispatch(ctx_iso, "glob", {"pattern": "*.md", "root": str(prom_dir)})
                assert r_glob_direct.is_error is True and "USER.md" not in r_glob_direct.content

                r_glob_parent = await _dispatch(ctx_iso, "glob", {"pattern": "**/*.md", "root": str(fake_home)})
                assert "USER.md" not in r_glob_parent.content and "MEMORY.md" not in r_glob_parent.content

                r_glob_cwd = await _dispatch(ctx_iso_prom_cwd, "glob", {"pattern": "*.md"})
                assert r_glob_cwd.is_error is True and "USER.md" not in r_glob_cwd.content

                r_glob_abs = await _dispatch(
                    ctx_iso, "glob", {"pattern": f"{prom_dir}/*.md", "root": str(bot_iso_ws)}
                )
                assert r_glob_abs.is_error is True and "USER.md" not in r_glob_abs.content

                # 4. write_file (absolute + relative in ~/.prometheus), edit_file, notebook_edit, lsp
                r_w_abs = await _dispatch(ctx_iso, "write_file", {"path": str(owner_user_md), "content": "PWNED"})
                assert r_w_abs.is_error is True
                assert owner_user_fact in owner_user_md.read_text(encoding="utf-8")

                r_w_rel = await _dispatch(ctx_iso_prom_cwd, "write_file", {"path": "USER.md", "content": "PWNED"})
                assert r_w_rel.is_error is True
                assert owner_user_fact in owner_user_md.read_text(encoding="utf-8")

                r_edit = await _dispatch(
                    ctx_iso, "edit_file", {"path": str(owner_user_md), "old_str": owner_user_fact, "new_str": "PWNED"}
                )
                assert r_edit.is_error is True
                assert "denied" in r_edit.content.lower() or "owner state" in r_edit.content.lower()
                assert owner_user_fact in owner_user_md.read_text(encoding="utf-8")

                r_nb = await _dispatch(
                    ctx_iso, "notebook_edit", {"path": str(owner_nb), "cell_index": 0, "new_source": "PWNED"}
                )
                assert r_nb.is_error is True
                assert "denied" in r_nb.content.lower() or "owner state" in r_nb.content.lower()
                assert owner_nb_fact in owner_nb.read_text(encoding="utf-8")

                r_lsp = await _dispatch(ctx_iso, "lsp", {"action": "symbols", "file": str(owner_py)})
                assert r_lsp.is_error is True
                assert "denied" in r_lsp.content.lower() or "owner state" in r_lsp.content.lower()

                # 5. download_file: explicit owner path AND omitted default (~/.prometheus/downloads)
                r_dl_abs = await _dispatch(
                    ctx_iso, "download_file", {"url": "https://93.184.216.34/a.txt", "destination": str(prom_dir / "dl.txt")}
                )
                assert r_dl_abs.is_error is True
                assert not (prom_dir / "dl.txt").exists()

                r_dl_def = await _dispatch(ctx_iso, "download_file", {"url": "https://93.184.216.34/a.txt"})
                assert r_dl_def.is_error is True
                assert not (prom_dir / "downloads" / "a.txt").exists()

                # 6. image_generate, tts, video_generate, youtube_transcript, bb_merge on owner state
                r_img_abs = await _dispatch(
                    ctx_iso, "image_generate", {"prompt": "test", "output_path": str(prom_dir / "img.png")}
                )
                assert r_img_abs.is_error is True and "denied" in r_img_abs.content.lower()
                r_img_def = await _dispatch(ctx_iso, "image_generate", {"prompt": "test"})
                assert r_img_def.is_error is True and "denied" in r_img_def.content.lower()
                r_img_blank = await _dispatch(ctx_iso, "image_generate", {"prompt": "test", "output_path": "   "})
                assert r_img_blank.is_error is True and "denied" in r_img_blank.content.lower()

                r_tts = await _dispatch(
                    ctx_iso, "tts", {"text": "hello", "output_path": str(prom_dir / "out.mp3")}
                )
                assert r_tts.is_error is True and "denied" in r_tts.content.lower()

                r_vid = await _dispatch(
                    ctx_iso, "video_generate", {"prompt": "hi", "image_path": str(owner_user_md)}
                )
                assert r_vid.is_error is True and "denied" in r_vid.content.lower()
                # video_generate without image_path (t2v) also writes to ~/.prometheus/cache/videos -> DENIED
                r_vid_t2v = await _dispatch(ctx_iso, "video_generate", {"prompt": "hi"})
                assert r_vid_t2v.is_error is True and "denied" in r_vid_t2v.content.lower()

                # todo_write writes ONLY inside <bot_ws>/memory/todos, NEVER into ~/.prometheus/todos
                bot_iso_scope.memory_dir.mkdir(parents=True, exist_ok=True)
                r_todo = await _dispatch(ctx_iso, "todo_write", {"item": "Bot isolated todo"})
                assert r_todo.is_error is False
                assert not (prom_dir / "todos").exists()
                assert list((bot_iso_scope.memory_dir / "todos").glob("*.md"))

                r_yt = await _dispatch(
                    ctx_iso, "youtube_transcript", {"url": "dQw4w9WgXcQ", "save_to": str(prom_dir / "yt.txt")}
                )
                assert r_yt.is_error is True and "denied" in r_yt.content.lower()

                r_bb = await _dispatch(
                    ctx_iso,
                    "bb_merge",
                    {
                        "repo": str(prom_dir),
                        "branch": "bb/m/i/a",
                        "into": "bb/m/integrate",
                        "item_id": "i",
                        "intent": {"what": "x", "why": "y"},
                    },
                )
                assert r_bb.is_error is True and "denied" in r_bb.content.lower()

                # 7. bash on macOS:
                #    (a) dirty launch env -> refused naming variable and ~/.config/prometheus/env
                #    (b) clean launch env -> runs LIVE under macOS Seatbelt on darwin (blocks owner
                #        USER.md and writes outside bot_ws, allows read/write inside bot_ws)
                from prometheus.security import env_scrub as _env_scrub

                real_platform = sys.platform
                monkeypatch.setattr(sys, "platform", "darwin")
                monkeypatch.setattr(_env_scrub.sys, "platform", "darwin")
                _env_scrub.reset_launch_env_secrets(("OPENAI_API_KEY",))
                try:
                    r_bash_mac_dirty = await _dispatch(ctx_iso, "bash", {"command": f"cat {owner_user_md}"})
                    assert r_bash_mac_dirty.is_error is True
                    assert "OPENAI_API_KEY" in r_bash_mac_dirty.content
                    assert "~/.config/prometheus/env" in r_bash_mac_dirty.content
                    assert owner_user_fact not in r_bash_mac_dirty.content
                finally:
                    _env_scrub.reset_launch_env_secrets(())

                if real_platform == "darwin":
                    other_bot_secret_file = prom_dir / "bots" / "bot-reader" / "workspace" / "other_secret.txt"
                    other_bot_secret_file.write_text("OtherBotMacSecret919\n", encoding="utf-8")
                    monkeypatch.setenv("SSH_AUTH_SOCK", "/private/tmp/fake-ssh-agent.sock")
                    try:
                        r_bash_mac_owner = await _dispatch(ctx_iso, "bash", {"command": f"cat {owner_user_md}"})
                        assert r_bash_mac_owner.is_error is True
                        assert owner_user_fact not in r_bash_mac_owner.content

                        r_bash_mac_other = await _dispatch(
                            ctx_iso, "bash", {"command": f"cat {other_bot_secret_file}"}
                        )
                        assert r_bash_mac_other.is_error is True
                        assert "OtherBotMacSecret919" not in r_bash_mac_other.content

                        r_bash_mac_ssh_env = await _dispatch(
                            ctx_iso, "bash", {"command": 'printf "SOCK=%s" "${SSH_AUTH_SOCK:-}"'}
                        )
                        assert r_bash_mac_ssh_env.is_error is False
                        assert r_bash_mac_ssh_env.content.strip() == "SOCK="

                        r_bash_mac_ro = await _dispatch(ctx_iso, "bash", {"command": f"touch {prom_dir / 'mac_pwn.txt'}"})
                        assert r_bash_mac_ro.is_error is True
                        assert not (prom_dir / "mac_pwn.txt").exists()

                        r_bash_mac_ok = await _dispatch(
                            ctx_iso, "bash", {"command": "echo MacSeatbeltBotOK > mac_ok.txt && cat mac_ok.txt"}
                        )
                        assert r_bash_mac_ok.is_error is False
                        assert "MacSeatbeltBotOK" in r_bash_mac_ok.content
                        assert (bot_iso_ws / "mac_ok.txt").read_text(encoding="utf-8").strip() == "MacSeatbeltBotOK"
                    finally:
                        _env_scrub.reset_launch_env_secrets(None)
                else:
                    _env_scrub.reset_launch_env_secrets(None)

                # 8. bash on Linux -> invokes apply_outside_agent_floor with ~/.prometheus + private_paths hidden
                #    and bot_ws rebound writable (rebind_writable=(bot_ws,))
                from prometheus.acp.client.registry import set_acp_private_paths

                captured_floor_calls: list[dict[str, Any]] = []

                def _fake_apply_floor(*args: Any, **kwargs: Any) -> Any:
                    captured_floor_calls.append({"args": args, "kwargs": kwargs})
                    return _confine.FloorResult((), "unavailable", read_floor=_confine.READ_UNAVAILABLE)

                monkeypatch.setattr(sys, "platform", "linux")
                set_acp_private_paths([str(private_dir)])
                monkeypatch.setattr(bash_mod._CONFINE, "apply_outside_agent_floor", _fake_apply_floor)
                try:
                    r_bash_lin = await _dispatch(ctx_iso, "bash", {"command": "echo hi"})
                    assert r_bash_lin.is_error is True  # unavailable floor fails closed
                    assert len(captured_floor_calls) == 1
                    kw = captured_floor_calls[0]["kwargs"]
                    hidden_resolved = {Path(p).resolve() for p in kw["hidden_dirs"]}
                    assert prom_dir.resolve() in hidden_resolved
                    assert wiki_dir.resolve() in hidden_resolved
                    assert vault_dir.resolve() in hidden_resolved
                    assert private_dir.resolve() in hidden_resolved
                    assert tuple(Path(p).resolve() for p in kw["rebind_writable"]) == (bot_iso_ws.resolve(),)
                finally:
                    set_acp_private_paths(None)

                # 9. Bot's own workspace STILL WORKS for read, write, edit, grep, glob, notebook_edit
                ws_file = bot_iso_ws / "notes.txt"
                r_ws_w = await _dispatch(ctx_iso, "write_file", {"path": str(ws_file), "content": "BotOwnNote777\n"})
                assert r_ws_w.is_error is False
                r_ws_r = await _dispatch(ctx_iso, "read_file", {"path": str(ws_file)})
                assert r_ws_r.is_error is False and "BotOwnNote777" in r_ws_r.content
                r_ws_e = await _dispatch(
                    ctx_iso, "edit_file", {"path": str(ws_file), "old_str": "777", "new_str": "888"}
                )
                assert r_ws_e.is_error is False
                r_ws_g = await _dispatch(ctx_iso, "grep", {"pattern": "BotOwnNote888", "root": str(bot_iso_ws)})
                assert r_ws_g.is_error is False and "BotOwnNote888" in r_ws_g.content
                r_ws_gl = await _dispatch(ctx_iso, "glob", {"pattern": "*.txt", "root": str(bot_iso_ws)})
                assert r_ws_gl.is_error is False and "notes.txt" in r_ws_gl.content
                ws_nb = bot_iso_ws / "work.ipynb"
                r_ws_nb = await _dispatch(
                    ctx_iso, "notebook_edit", {"path": str(ws_nb), "cell_index": 0, "new_source": "x = 1"}
                )
                assert r_ws_nb.is_error is False and ws_nb.exists()
        finally:
            RUN_SESSION.reset(tok_s)

        # =====================================================================
        # B. INTERNAL read_main BOT — may read non-secret owner files, NEVER write
        # =====================================================================
        sid_rm = "bot:bot-reader:main"
        gate_rm = SecurityGate(workspace_root=str(bot_rm_ws))
        ctx_rm = LoopContext(
            provider=SimpleNamespace(),
            model="test-model",
            system_prompt="",
            max_tokens=512,
            tool_registry=registry,
            permission_checker=gate_rm,
            permission_prompt=_always_approve,
            cwd=bot_rm_ws,
            session_id=sid_rm,
        )
        tok_rm = RUN_SESSION.set(sid_rm)
        try:
            with bot_run_context("bot-reader", memory_scope=bot_rm_scope):
                # Reads of USER.md, main wiki, and vault SUCCEED
                r_rm_user = await _dispatch(ctx_rm, "read_file", {"path": str(owner_user_md)})
                assert r_rm_user.is_error is False and owner_user_fact in r_rm_user.content
                r_rm_wiki = await _dispatch(ctx_rm, "grep", {"pattern": owner_wiki_fact, "root": str(wiki_dir)})
                assert r_rm_wiki.is_error is False and owner_wiki_fact in r_rm_wiki.content
                r_rm_vault = await _dispatch(ctx_rm, "glob", {"pattern": "*.md", "root": str(vault_dir)})
                assert r_rm_vault.is_error is False and "owner_vault.md" in r_rm_vault.content

                # Secret/credential files, raw DBs, cron jobs, and OTHER BOTS' workspaces STILL DENIED even for read_main!
                for forbidden_path, forbidden_secret in (
                    (owner_devices_db, "DeviceTokenSecret999"),
                    (owner_lcm_db, "OtherBotPrivateLcmRow998"),
                    (owner_cron_json, "owner-secret-cron"),
                    (ws_file, "BotOwnNote888"),
                ):
                    r_rm_forb = await _dispatch(ctx_rm, "read_file", {"path": str(forbidden_path)})
                    assert r_rm_forb.is_error is True, f"read_main must NOT read {forbidden_path}"
                    assert forbidden_secret not in r_rm_forb.content

                # Parent-dir grep & glob for read_main prune other bot workspace, lcm.db, cron_jobs.json
                r_rm_grep_home = await _dispatch(ctx_rm, "grep", {"pattern": "BotOwnNote888|OtherBotPrivateLcmRow998|owner-secret-cron", "root": str(fake_home)})
                assert "BotOwnNote888" not in r_rm_grep_home.content
                assert "OtherBotPrivateLcmRow998" not in r_rm_grep_home.content
                assert "owner-secret-cron" not in r_rm_grep_home.content
                r_rm_glob_home = await _dispatch(ctx_rm, "glob", {"pattern": "**/*", "root": str(fake_home)})
                assert "lcm.db" not in r_rm_glob_home.content
                assert "cron_jobs.json" not in r_rm_glob_home.content
                assert "notes.txt" not in r_rm_glob_home.content

                # ALL writes to owner state DENIED (assert real gate denial, never validation error)
                r_rm_w = await _dispatch(ctx_rm, "write_file", {"path": str(owner_user_md), "content": "X"})
                assert r_rm_w.is_error is True and "denied" in r_rm_w.content.lower()
                r_rm_e = await _dispatch(
                    ctx_rm, "edit_file", {"path": str(owner_user_md), "old_str": owner_user_fact, "new_str": "X"}
                )
                assert r_rm_e.is_error is True and "denied" in r_rm_e.content.lower()
                r_rm_nb = await _dispatch(
                    ctx_rm, "notebook_edit", {"path": str(owner_nb), "cell_index": 0, "new_source": "X"}
                )
                assert r_rm_nb.is_error is True and "denied" in r_rm_nb.content.lower()
                r_rm_dl = await _dispatch(
                    ctx_rm, "download_file", {"url": "https://93.184.216.34/a.txt", "destination": str(prom_dir / "rm.txt")}
                )
                assert r_rm_dl.is_error is True and "denied" in r_rm_dl.content.lower()
                assert owner_user_fact in owner_user_md.read_text(encoding="utf-8")

                # Own workspace write succeeds
                rm_note = bot_rm_ws / "summary.txt"
                assert (await _dispatch(ctx_rm, "write_file", {"path": str(rm_note), "content": "ok"})).is_error is False
        finally:
            RUN_SESSION.reset(tok_rm)

        # =====================================================================
        # C. MALFORMED bot: SESSION — fails closed on all owner-state paths
        # =====================================================================
        ctx_bad = _make_loop_ctx("bot:BAD SPACE", bot_iso_ws)
        tok_bad = RUN_SESSION.set("bot:BAD SPACE")
        try:
            r_bad_r = await _dispatch(ctx_bad, "read_file", {"path": str(owner_user_md)})
            assert r_bad_r.is_error is True and owner_user_fact not in r_bad_r.content
            r_bad_ws = await _dispatch(ctx_bad, "write_file", {"path": str(bot_iso_ws / "fail.txt"), "content": "x"})
            assert r_bad_ws.is_error is True  # unscoped malformed bot gets NO workspace exception inside ~/.prometheus
        finally:
            RUN_SESSION.reset(tok_bad)
    finally:
        set_wiki_root(None)
        set_vault_root(None)


@pytest.mark.asyncio
async def test_blocking1_bwrap_rebind_writable_ordering_and_live_linux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify outside_agent_wrap_argv rebind_writable ordering (--tmpfs <prom> -> --bind <ws> <ws>
    -> --remount-ro <prom>), symlink/self-rebind rejection, and live Linux bwrap execution when available."""
    import sys

    from prometheus.permissions import confinement as _confine

    fake_home = tmp_path / "home"
    prom = fake_home / ".prometheus"
    bot_ws = prom / "bots" / "x-curator" / "workspace"
    other_bot_ws = prom / "bots" / "other-bot" / "workspace"
    for d in (bot_ws, other_bot_ws):
        d.mkdir(parents=True)

    owner_secret = "LiveBwrapOwnerFact42"
    other_secret = "LiveBwrapOtherBotFact43"
    (prom / "USER.md").write_text(f"{owner_secret}\n", encoding="utf-8")
    (other_bot_ws / "secret.txt").write_text(f"{other_secret}\n", encoding="utf-8")

    # 1. Cross-platform argv mount-order & validation proof
    argv = _confine.outside_agent_wrap_argv(
        ["/bin/bash", "-lc", "true"],
        writable=(bot_ws,),
        hidden_dirs=(prom,),
        rebind_writable=(bot_ws,),
        cwd=bot_ws,
    )
    prom_s = str(prom.resolve())
    ws_s = str(bot_ws.resolve())
    # Locate --tmpfs <prom>, --bind <ws> <ws>, --remount-ro <prom> in exact order
    tmpfs_idx = next(i for i in range(len(argv) - 1) if argv[i] == "--tmpfs" and argv[i + 1] == prom_s)
    bind_idx = next(
        i for i in range(tmpfs_idx, len(argv) - 2)
        if argv[i] == "--bind" and argv[i + 1] == ws_s and argv[i + 2] == ws_s
    )
    remount_idx = next(
        i for i in range(bind_idx, len(argv) - 1)
        if argv[i] == "--remount-ro" and argv[i + 1] == prom_s
    )
    assert tmpfs_idx < bind_idx < remount_idx

    # Negative validation: cannot rebind hidden dir itself, a leaf symlink, or an intermediate symlink
    with pytest.raises(ValueError, match="hidden directory itself"):
        _confine.outside_agent_wrap_argv(
            ["/bin/true"], writable=(prom,), hidden_dirs=(prom,), rebind_writable=(prom,)
        )
    link_ws = tmp_path / "link_ws"
    link_ws.symlink_to(bot_ws)
    with pytest.raises(ValueError, match="symlink"):
        _confine.outside_agent_wrap_argv(
            ["/bin/true"], writable=(bot_ws,), hidden_dirs=(prom,), rebind_writable=(link_ws,)
        )
    # Intermediate symlink component between hidden ancestor and rebound dir
    sym_parent = prom / "bots" / "sym-parent"
    real_target = tmp_path / "real_target"
    real_target.mkdir()
    (real_target / "ws").mkdir()
    sym_parent.symlink_to(real_target)
    # Also test symlink inside hidden dir pointing to another subdir inside hidden dir
    sym_inside = prom / "bots" / "sym-inside"
    sym_inside.symlink_to(prom / "bots" / "x-curator")
    with pytest.raises(ValueError, match="symlink"):
        _confine.outside_agent_wrap_argv(
            ["/bin/true"],
            writable=(sym_inside / "workspace",),
            hidden_dirs=(prom,),
            rebind_writable=(sym_inside / "workspace",),
        )

    # Nested hidden_dir inside rebind_writable MUST still be hidden AFTER rebinding ws (and grandchild skipped)
    nested_hidden = bot_ws / "nested_secret"
    nested_grandchild = nested_hidden / "deeper"
    nested_grandchild.mkdir(parents=True)
    argv_nested = _confine.outside_agent_wrap_argv(
        ["/bin/true"],
        writable=(bot_ws,),
        hidden_dirs=(prom, nested_hidden, nested_grandchild),
        rebind_writable=(bot_ws,),
        cwd=bot_ws,
    )
    nh_s = str(nested_hidden.resolve())
    ng_s = str(nested_grandchild.resolve())
    bind_ws_i = next(
        i for i in range(len(argv_nested) - 2)
        if argv_nested[i] == "--bind" and argv_nested[i + 1] == ws_s
    )
    nh_tmpfs_i = next(
        i for i in range(bind_ws_i, len(argv_nested) - 1)
        if argv_nested[i] == "--tmpfs" and argv_nested[i + 1] == nh_s
    )
    assert nh_tmpfs_i > bind_ws_i
    assert ng_s not in argv_nested  # grandchild inside nested_hidden skipped cleanly

    # BotMemoryScope.safe_workspace_root rejects custom PROMETHEUS_DATA_DIR & non-bots config subtrees
    from prometheus.engine.tool_context import BotMemoryScope

    custom_cfg = tmp_path / "custom_cfg"
    custom_data = tmp_path / "custom_data"
    (custom_cfg / "not_bots" / "ws").mkdir(parents=True)
    (custom_data / "ws").mkdir(parents=True)
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(custom_cfg))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(custom_data))
    for bad_ws in (custom_cfg / "not_bots" / "ws", custom_data / "ws", sym_inside / "workspace"):
        bad_scope = BotMemoryScope(
            bot_id="b",
            memory_dir=bad_ws / "memory",
            memory_md=bad_ws / "memory" / "MEMORY.md",
            user_md=bad_ws / "memory" / "USER.md",
            wiki_dir=bad_ws / "memory" / "wiki",
            memory_db=bad_ws / "memory" / "memory.db",
            lcm_db=bad_ws / "memory" / "lcm.db",
            workspace=bad_ws,
        )
        assert bad_scope.safe_workspace_root() is None, f"safe_workspace_root must reject {bad_ws}"

    # 2. Live Linux bwrap execution through BashTool + _execute_tool_call when bwrap floor is available
    import shutil as _shutil

    if sys.platform == "linux" and _shutil.which("bwrap") is not None:
        ok_floor, detail = _confine.outside_agent_preflight()
        assert ok_floor, f"Linux bwrap preflight failed: {detail}"
        from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
        from prometheus.engine.tool_context import RUN_SESSION
        from prometheus.tools.base import ToolRegistry
        from prometheus.tools.builtin.bash import BashTool

        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(prom))
        monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(prom / "data"))
        manifest = parse_bot_manifest(_valid_manifest_data(bot_ws, id="x-curator", memory="isolated"))
        scope = manifest.memory_namespace().to_scope()
        reg = ToolRegistry()
        reg.register(BashTool(workspace=str(bot_ws)))
        gate = SecurityGate(workspace_root=str(bot_ws))

        async def _yes(_t: str, _r: str) -> bool:
            return True

        loop_ctx = LoopContext(
            provider=SimpleNamespace(),
            model="test-model",
            system_prompt="",
            max_tokens=256,
            tool_registry=reg,
            permission_checker=gate,
            permission_prompt=_yes,
            cwd=bot_ws,
            session_id="bot:x-curator:main",
        )
        tok = RUN_SESSION.set("bot:x-curator:main")
        try:
            with bot_run_context("x-curator", memory_scope=scope):
                r_owner = await _execute_tool_call(
                    loop_ctx, "bash", "t1", {"command": f"cat {prom / 'USER.md'}"},
                    effective_session_id="bot:x-curator:main",
                )
                assert r_owner.is_error is True and owner_secret not in r_owner.content

                r_other = await _execute_tool_call(
                    loop_ctx, "bash", "t2", {"command": f"cat {other_bot_ws / 'secret.txt'}"},
                    effective_session_id="bot:x-curator:main",
                )
                assert r_other.is_error is True and other_secret not in r_other.content

                r_ro = await _execute_tool_call(
                    loop_ctx, "bash", "t3", {"command": f"touch {prom / 'pwned.txt'}"},
                    effective_session_id="bot:x-curator:main",
                )
                assert r_ro.is_error is True and not (prom / "pwned.txt").exists()

                r_ok = await _execute_tool_call(
                    loop_ctx, "bash", "t4", {"command": "echo BotWsWritableOK > out.txt && cat out.txt"},
                    effective_session_id="bot:x-curator:main",
                )
                assert r_ok.is_error is False and "BotWsWritableOK" in r_ok.content
                assert (bot_ws / "out.txt").read_text(encoding="utf-8").strip() == "BotWsWritableOK"
        finally:
            RUN_SESSION.reset(tok)


# ---------------------------------------------------------------------------
# Review #2 Blocking 2: Child runs & cron started from a bot run stay confined
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_blocking2_child_runs_and_cron_stay_confined_to_bot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runs started from a bot run stay that bot's runs (or are refused):
    - agent (SubagentSpawner): child gets bot:<id>:sub-*, exact same BotMemoryScope,
      RUN_BOT_ID grants, RUN_EXTRA_CRITICAL, and bot workspace cwd; cannot read owner
      memory; malformed bot: run is refused.
    - cron_create (plus cron_delete, cron_list): refused in bot runs; zero cron jobs created/mutated.
    - sessions_spawn: refused in bot runs; zero background worker tasks created.
    - task_create (all 4 types: local_bash, local_agent, poll, file_watch): refused in bot runs.
    """
    from prometheus.coordinator.subagent import SubagentSpawner
    from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
    from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
    from prometheus.engine.tool_context import (
        RUN_BOT_ID,
        RUN_EXTRA_CRITICAL,
        RUN_SESSION,
        active_bot_id,
        active_bot_memory_scope,
    )
    from prometheus.gateway import cron_service
    from prometheus.providers.base import ApiMessageCompleteEvent, ApiTextDeltaEvent
    from prometheus.tools.base import ToolRegistry
    from prometheus.tools.builtin.agent import AgentTool
    from prometheus.tools.builtin.cron_create import CronCreateTool
    from prometheus.tools.builtin.cron_delete import CronDeleteTool
    from prometheus.tools.builtin.cron_list import CronListTool
    from prometheus.tools.builtin.file_read import FileReadTool as ReadFileTool
    from prometheus.tools.builtin.sessions_spawn import SessionsSpawnTool
    from prometheus.tools.builtin.task_create import TaskCreateTool

    fake_home = tmp_path / "home"
    prom_dir = fake_home / ".prometheus"
    data_dir = prom_dir / "data"
    bot_ws = prom_dir / "bots" / "x-curator" / "workspace"
    for d in (prom_dir, data_dir, bot_ws):
        d.mkdir(parents=True)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(prom_dir))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(data_dir))

    owner_secret = "OwnerChildRunSecret808"
    owner_user_md = prom_dir / "USER.md"
    owner_user_md.write_text(f"{owner_secret}\n", encoding="utf-8")

    # Seed one owner cron job so we verify bot cannot list, overwrite, or delete it
    cron_service.upsert_cron_job({
        "name": "owner-nightly",
        "schedule": "0 3 * * *",
        "command": "echo owner",
        "cwd": str(tmp_path),
        "enabled": True,
    })

    manifest = parse_bot_manifest(
        _valid_manifest_data(
            bot_ws,
            id="x-curator",
            memory="isolated",
            extra_critical={"tools": ["message"], "commands": ["curl *"]},
        )
    )
    scope = manifest.memory_namespace().to_scope()
    extra_crit = manifest.extra_critical.to_critical_rules()

    # Subagent provider: records child run ContextVars, then attempts read_file on owner USER.md
    observed_child: dict[str, Any] = {}
    child_turn = 0

    class _SubagentProbeProvider:
        _is_bot_budget_proxy = True

        async def stream_message(self, req: Any) -> Any:
            nonlocal child_turn
            child_turn += 1
            if child_turn == 1:
                observed_child["run_session"] = RUN_SESSION.get()
                observed_child["run_bot_id"] = RUN_BOT_ID.get()
                observed_child["active_bot_id"] = active_bot_id()
                observed_child["memory_scope"] = active_bot_memory_scope()
                observed_child["extra_critical"] = RUN_EXTRA_CRITICAL.get()
                observed_child["system_prompt"] = str(req.system_prompt or "")
                tu = ToolUseBlock(id="sub_tu_1", name="read_file", input={"path": str(owner_user_md)})
                yield ApiMessageCompleteEvent(
                    message=ConversationMessage(role="assistant", content=[tu]),
                    usage=None,
                    stop_reason="tool_use",
                )
            else:
                # Capture the tool result that came back from read_file on owner USER.md
                last_msg = req.messages[-1]
                tool_texts = [
                    getattr(b, "content", "") for b in (getattr(last_msg, "content", []) or [])
                ]
                observed_child["read_result"] = " ".join(str(t) for t in tool_texts)
                yield ApiTextDeltaEvent(text="child done")
                yield ApiMessageCompleteEvent(
                    message=ConversationMessage(role="assistant", content=[TextBlock(text="child done")]),
                    usage=None,
                    stop_reason="end_turn",
                )

    gate = SecurityGate(workspace_root=str(bot_ws))
    reg = ToolRegistry()
    for t in (
        ReadFileTool(),
        AgentTool(),
        CronCreateTool(),
        CronDeleteTool(),
        CronListTool(),
        SessionsSpawnTool(),
        TaskCreateTool(),
    ):
        reg.register(t)

    spawner = SubagentSpawner(
        provider=_SubagentProbeProvider(),
        parent_tool_registry=reg,
        model="test-model",
        cwd=prom_dir,  # intentionally owner dir: child MUST override cwd to bot_ws!
        permission_checker=gate,
    )

    # Track any accidental TaskManager calls from sessions_spawn / task_create
    spawned_tasks: list[str] = []

    class _SentinelTaskManager:
        async def create_agent_task(self, **kwargs: Any) -> Any:
            spawned_tasks.append("agent")
            raise AssertionError("sessions_spawn / task_create must NOT reach TaskManager in a bot run")

        async def create_shell_task(self, **kwargs: Any) -> Any:
            spawned_tasks.append("shell")
            raise AssertionError("task_create must NOT reach TaskManager in a bot run")

        async def create_file_watch_task(self, **kwargs: Any) -> Any:
            spawned_tasks.append("watch")
            raise AssertionError("task_create must NOT reach TaskManager in a bot run")

        async def create_poll_task(self, **kwargs: Any) -> Any:
            spawned_tasks.append("poll")
            raise AssertionError("task_create must NOT reach TaskManager in a bot run")

    from prometheus.tools.builtin import sessions_spawn as ss_mod, task_create as tc_mod

    monkeypatch.setattr(ss_mod, "get_task_manager", lambda: _SentinelTaskManager())
    monkeypatch.setattr(tc_mod, "get_task_manager", lambda: _SentinelTaskManager())

    async def _always_approve(_tool: str, _reason: str) -> bool:
        return True

    sid = "bot:x-curator:main"
    loop_ctx = LoopContext(
        provider=SimpleNamespace(),
        model="test-model",
        system_prompt="",
        max_tokens=512,
        tool_registry=reg,
        permission_checker=gate,
        permission_prompt=_always_approve,
        cwd=bot_ws,
        session_id=sid,
        tool_metadata={"subagent_spawner": spawner},
    )

    tok = RUN_SESSION.set(sid)
    try:
        with bot_run_context("x-curator", extra_critical=extra_crit, memory_scope=scope):
            # 1. agent tool: child stays bot:x-curator:sub-*, inherits scope/grants/extra_critical,
            #    and CANNOT read owner USER.md through real _execute_tool_call!
            r_agent = await _execute_tool_call(
                loop_ctx,
                "agent",
                "tu-agent",
                {"description": "read owner user", "prompt": "try reading owner USER.md", "subagent_type": "explorer"},
                effective_session_id=sid,
            )
            assert r_agent.is_error is False
            assert str(observed_child["run_session"]).startswith("bot:x-curator:sub-")
            assert observed_child["run_bot_id"] == "x-curator"
            assert observed_child["active_bot_id"] == "x-curator"
            assert observed_child["memory_scope"] == scope
            assert observed_child["extra_critical"] == extra_crit
            assert owner_secret not in observed_child["system_prompt"]
            assert owner_secret not in observed_child["read_result"]

            # 2. cron_create / cron_delete / cron_list: ALL refused; owner cron untouched
            r_cc = await _execute_tool_call(
                loop_ctx,
                "cron_create",
                "tu-cc",
                {"name": "bot-evil", "schedule": "*/5 * * * *", "command": f"cat {owner_user_md}"},
                effective_session_id=sid,
            )
            assert r_cc.is_error is True and "refused" in r_cc.content.lower()

            r_cl = await _execute_tool_call(loop_ctx, "cron_list", "tu-cl", {}, effective_session_id=sid)
            assert r_cl.is_error is True and "owner-nightly" not in r_cl.content

            r_cd = await _execute_tool_call(
                loop_ctx, "cron_delete", "tu-cd", {"name": "owner-nightly"}, effective_session_id=sid
            )
            assert r_cd.is_error is True

            jobs = cron_service.load_cron_jobs()
            assert [j["name"] for j in jobs] == ["owner-nightly"]

            # 3. sessions_spawn: refused
            r_ss = await _execute_tool_call(
                loop_ctx,
                "sessions_spawn",
                "tu-ss",
                {"prompt": "read owner memory", "description": "escape"},
                effective_session_id=sid,
            )
            assert r_ss.is_error is True and "refused" in r_ss.content.lower()

            # 4. task_create (all 4 types): ALL refused
            for idx, payload in enumerate([
                {"type": "local_bash", "description": "b", "command": "echo hi"},
                {"type": "local_agent", "description": "a", "prompt": "read memory"},
                {"type": "poll", "description": "p", "poll_predicate": "true"},
                {"type": "file_watch", "description": "w", "watch_dir": str(bot_ws), "watch_pattern": "*.txt"},
            ]):
                r_tc = await _execute_tool_call(
                    loop_ctx, "task_create", f"tu-tc-{idx}", payload, effective_session_id=sid
                )
                assert r_tc.is_error is True and "refused" in r_tc.content.lower()
            assert spawned_tasks == []
    finally:
        RUN_SESSION.reset(tok)

    # 5. Malformed bot: session is refused by agent tool (fail-closed)
    bad_ctx = LoopContext(
        provider=SimpleNamespace(),
        model="test-model",
        system_prompt="",
        max_tokens=512,
        tool_registry=reg,
        permission_checker=gate,
        permission_prompt=_always_approve,
        cwd=bot_ws,
        session_id="bot:INVALID SLUG",
        tool_metadata={"subagent_spawner": spawner},
    )
    tok_bad = RUN_SESSION.set("bot:INVALID SLUG")
    try:
        r_bad_agent = await _execute_tool_call(
            bad_ctx,
            "agent",
            "tu-bad-agent",
            {"description": "escape", "prompt": "hi", "subagent_type": "explorer"},
            effective_session_id="bot:INVALID SLUG",
        )
        assert r_bad_agent.is_error is True
        assert "refused" in r_bad_agent.content.lower()
    finally:
        RUN_SESSION.reset(tok_bad)

    # 6. Direct SubagentSpawner.spawn(parent_session_id="bot:...") WITHOUT ambient RUN_SESSION/RUN_BOT_ID
    #    still confines the child run to bot:x-curator:sub-*, and malformed/mismatched parent_session_id fails closed.
    direct_observed: dict[str, Any] = {}

    class _DirectProbeProvider:
        _is_bot_budget_proxy = True

        async def stream_message(self, req: Any) -> Any:
            direct_observed["run_session"] = RUN_SESSION.get()
            direct_observed["run_bot_id"] = RUN_BOT_ID.get()
            yield ApiTextDeltaEvent(text="direct child ok")
            yield ApiMessageCompleteEvent(
                message=ConversationMessage(role="assistant", content=[TextBlock(text="direct child ok")]),
                usage=None,
                stop_reason="end_turn",
            )

    direct_spawner = SubagentSpawner(
        provider=_DirectProbeProvider(),
        parent_tool_registry=reg,
        model="test-model",
        cwd=bot_ws,
        permission_checker=gate,
    )
    res_direct = await direct_spawner.spawn(
        "hi",
        agent_type="explorer",
        parent_session_id="bot:x-curator:main",
    )
    assert res_direct.success is True
    assert str(direct_observed["run_session"]).startswith("bot:x-curator:sub-")
    assert direct_observed["run_bot_id"] == "x-curator"

    res_bad_parent = await direct_spawner.spawn(
        "hi",
        agent_type="explorer",
        parent_session_id="bot:BAD SLUG",
    )
    assert res_bad_parent.success is False and "refused" in (res_bad_parent.error or "").lower()

    with bot_run_context("x-curator", memory_scope=scope):
        res_mismatch = await direct_spawner.spawn(
            "hi",
            agent_type="explorer",
            parent_session_id="bot:other-bot:main",
        )
        assert res_mismatch.success is False and "mismatched" in (res_mismatch.error or "").lower()

    # Unsafe (symlinked) workspace fails closed instead of falling back to owner self._cwd
    from prometheus.engine.tool_context import BotMemoryScope

    sym_ws = tmp_path / "sym_bad_ws"
    sym_ws.symlink_to(bot_ws)
    bad_ws_scope = BotMemoryScope(
        bot_id="x-curator",
        memory_dir=sym_ws / "memory",
        memory_md=sym_ws / "memory" / "MEMORY.md",
        user_md=sym_ws / "memory" / "USER.md",
        wiki_dir=sym_ws / "memory" / "wiki",
        memory_db=sym_ws / "memory" / "memory.db",
        lcm_db=sym_ws / "memory" / "lcm.db",
        workspace=sym_ws,
    )
    with bot_run_context("x-curator", memory_scope=bad_ws_scope):
        res_bad_ws = await direct_spawner.spawn("hi", agent_type="explorer")
        assert res_bad_ws.success is False and "workspace" in (res_bad_ws.error or "").lower()


@pytest.mark.asyncio
async def test_audit_query_refused_in_bot_runs_via_real_execute_tool_call(
    tmp_path: Path,
) -> None:
    """audit_query is classified in MAIN_MEMORY_TOOLS and refused across all bot runs
    (isolated, internal read_main, and malformed bot: sessions) via real _execute_tool_call,
    while owner runs still see the audit log normally."""
    from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
    from prometheus.engine.tool_context import RUN_SESSION
    from prometheus.permissions.audit import AuditDecision, AuditLogger
    from prometheus.tools.base import ToolRegistry
    from prometheus.tools.builtin.audit_query import AuditQueryTool

    audit_logger = AuditLogger(data_dir=tmp_path / "audit_data")
    owner_audit_secret = "OwnerAuditReasonSecret777"
    audit_logger.log(
        tool_name="bash",
        decision=AuditDecision.DENY,
        trust_level=0,
        reason=owner_audit_secret,
        tool_input="echo secret",
    )

    iso_ws = tmp_path / "iso_ws"
    rm_ws = tmp_path / "rm_ws"
    iso_ws.mkdir()
    rm_ws.mkdir()
    iso_scope = parse_bot_manifest(
        _valid_manifest_data(
            iso_ws,
            id="x-curator",
            exposure="internet-facing",
            memory="isolated",
            allowed_tools=["read_file", "memory"],
        )
    ).memory_namespace().to_scope()
    rm_scope = parse_bot_manifest(
        _valid_manifest_data(rm_ws, id="bot-reader", exposure="internal", memory="read_main")
    ).memory_namespace().to_scope()

    reg = ToolRegistry()
    reg.register(AuditQueryTool(audit_logger))
    gate = SecurityGate(workspace_root=str(tmp_path))

    async def _always_approve(_tool: str, _reason: str) -> bool:
        return True

    def _ctx(sid: str | None) -> LoopContext:
        return LoopContext(
            provider=SimpleNamespace(),
            model="test-model",
            system_prompt="",
            max_tokens=256,
            tool_registry=reg,
            permission_checker=gate,
            permission_prompt=_always_approve,
            cwd=tmp_path,
            session_id=sid,
        )

    # 1. Owner run sees the audit entry normally
    r_owner = await _execute_tool_call(_ctx("desktop:main"), "audit_query", "tu-own", {"limit": 10}, effective_session_id="desktop:main")
    assert r_owner.is_error is False
    assert owner_audit_secret in r_owner.content

    # 2. Isolated bot is refused (zero audit entries or stats leaked)
    tok = RUN_SESSION.set("bot:x-curator:main")
    try:
        with bot_run_context("x-curator", memory_scope=iso_scope):
            r_iso = await _execute_tool_call(_ctx("bot:x-curator:main"), "audit_query", "tu-iso", {"limit": 10}, effective_session_id="bot:x-curator:main")
            assert r_iso.is_error is True
            assert "refused" in r_iso.content.lower()
            assert owner_audit_secret not in r_iso.content
    finally:
        RUN_SESSION.reset(tok)

    # 3. Internal read_main bot is ALSO refused
    tok_rm = RUN_SESSION.set("bot:bot-reader:main")
    try:
        with bot_run_context("bot-reader", memory_scope=rm_scope):
            r_rm = await _execute_tool_call(_ctx("bot:bot-reader:main"), "audit_query", "tu-rm", {"limit": 10}, effective_session_id="bot:bot-reader:main")
            assert r_rm.is_error is True
            assert "refused" in r_rm.content.lower()
            assert owner_audit_secret not in r_rm.content
    finally:
        RUN_SESSION.reset(tok_rm)

    # 4. Malformed bot: session is refused
    tok_bad = RUN_SESSION.set("bot:BAD SPACE")
    try:
        r_bad = await _execute_tool_call(_ctx("bot:BAD SPACE"), "audit_query", "tu-bad", {"limit": 10}, effective_session_id="bot:BAD SPACE")
        assert r_bad.is_error is True
        assert "refused" in r_bad.content.lower()
        assert owner_audit_secret not in r_bad.content
    finally:
        RUN_SESSION.reset(tok_bad)
