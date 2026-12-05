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
