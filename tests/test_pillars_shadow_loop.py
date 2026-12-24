"""The zero-cost rule, proved at the loop level.

Demonstrated against a real ``run_loop``:
1. **The turn is unchanged (mutation-proven).** With the seam ON, every
   ``ApiMessageRequest`` the loop builds is byte-identical to the seam OFF —
   even when the pillar advises a non-auto tool choice! And the comparison
   helper is proven to catch a request mutation.
2. **It records.** One ``hook_calls`` row per consulted round (directive
   ``auto``), ``applied = 0``, with real facts including bash ``exit_nonzero``.
3. **Off is free.** With the seam off, no row, no ``hook_calls`` table, and
   the loop enqueues nothing.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any, AsyncIterator

from pydantic import BaseModel

from prometheus.engine.agent_loop import LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.pillars import shadow
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest, ModelProvider
from prometheus.tools.base import BaseTool, ToolRegistry, ToolResult
from tests.test_pillars_shadow import _StubTransport


class _EmptyInput(BaseModel):
    pass


class _ExitNonzeroBash(BaseTool):
    name = "bash"
    description = "runs a command"
    input_model = _EmptyInput

    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, arguments: Any, context: Any) -> ToolResult:
        self.calls += 1
        return ToolResult(output="some output", is_error=False, metadata={"returncode": 1})


class _ToolThenText(ModelProvider):
    """Round 0 emits one bash call; round 1 answers in text and stops."""

    def __init__(self) -> None:
        self.requests: list[ApiMessageRequest] = []
        self._round = 0

    async def stream_message(self, request: ApiMessageRequest) -> AsyncIterator[Any]:
        self.requests.append(request)
        self._round += 1
        if self._round == 1:
            msg = ConversationMessage(
                role="assistant", content=[ToolUseBlock(name="bash", input={})]
            )
            stop = "tool_calls"
        else:
            msg = ConversationMessage(role="assistant", content=[TextBlock(text="done")])
            stop = "stop"
        yield ApiMessageCompleteEvent(
            message=msg,
            usage=UsageSnapshot(input_tokens=5, output_tokens=2),
            stop_reason=stop,
        )


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(_ExitNonzeroBash())
    return reg


def _context(seam: Any) -> tuple[LoopContext, _ToolThenText]:
    provider = _ToolThenText()
    ctx = LoopContext(
        provider=provider,
        model="stub-model",
        system_prompt="",
        max_tokens=256,
        tool_registry=_registry(),
        tool_result_max=4000,
        shadow_seam=seam,
        session_id="telegram:shadow-test",
    )
    return ctx, provider


def _drain(ctx: LoopContext) -> list[str]:
    events: list[str] = []

    async def go() -> None:
        async for ev, _usage in run_loop(ctx, [ConversationMessage.from_user_text("run a command")]):
            events.append(f"{type(ev).__name__}:{getattr(ev, 'text', getattr(ev, 'tool_name', ''))}")

    asyncio.run(go())
    return events


def _serialize_request(r: ApiMessageRequest) -> bytes:
    """Canonical byte representation of an entire ApiMessageRequest sent to the provider."""
    msgs = []
    for m in r.messages:
        blocks = []
        if isinstance(m.content, list):
            for b in m.content:
                blocks.append({
                    "type": b.type,
                    "text": getattr(b, "text", None),
                    "name": getattr(b, "name", None),
                    "input": getattr(b, "input", None),
                    "content": getattr(b, "content", None),
                    "is_error": getattr(b, "is_error", None),
                })
        else:
            blocks.append({"raw": str(m.content)})
        msgs.append({"role": m.role, "blocks": blocks})
    payload = {
        "model": r.model,
        "system_prompt": r.system_prompt,
        "max_tokens": r.max_tokens,
        "tool_choice": r.tool_choice,
        "suppress_tools": r.suppress_tools,
        "tools": r.tools,
        "messages": msgs,
    }
    return json.dumps(payload, sort_keys=True, default=str).encode("utf-8")


def _requests_bytes(provider: _ToolThenText) -> list[bytes]:
    return [_serialize_request(r) for r in provider.requests]


def _rows(db: Path) -> list[sqlite3.Row]:
    if not db.exists():
        return []
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return list(conn.execute("SELECT * FROM hook_calls ORDER BY id"))
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def test_seam_on_and_off_send_byte_identical_requests(tmp_path: Path):
    off_ctx, off_provider = _context(None)
    off_events = _drain(off_ctx)

    # Even when the pillar actively advises "none" (non-abstain), the seam is
    # observe-only and MUST NEVER mutate the model request.
    db = tmp_path / "telemetry.db"
    advised_reply = {
        "abstain": False,
        "choice": "none",
        "confidence": 0.99,
        "reason": "act.no_tool",
        "point": "tool_choice",
        "table_id": "t",
        "model": {"name": "instinct.act-or-abstain", "version": "0.1.0+stub"},
    }
    tp = _StubTransport(reply=advised_reply)
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db,
            timeout_s=1.0,
            max_queue=64,
            points=("tool_choice",),
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    on_ctx, on_provider = _context(seam)
    on_events = _drain(on_ctx)
    seam.close()

    off_bytes = _requests_bytes(off_provider)
    on_bytes = _requests_bytes(on_provider)
    assert len(off_bytes) >= 2
    assert on_bytes == off_bytes
    assert on_events == off_events

    # Mutation proof: if the loop acted on the pillar's reply (applying choice="none"
    # onto the first ApiMessageRequest), the byte-identical check MUST fail.
    from dataclasses import replace

    acted_req = replace(on_provider.requests[0], tool_choice=advised_reply["choice"])
    mutated_bytes = [_serialize_request(acted_req), *on_bytes[1:]]
    assert mutated_bytes != off_bytes


def test_seam_records_one_row_per_auto_round_with_real_facts(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    tp = _StubTransport()
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db,
            timeout_s=1.0,
            max_queue=64,
            points=("tool_choice",),
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    ctx, _ = _context(seam)
    _drain(ctx)
    seam.close()

    rows = _rows(db)
    assert len(rows) == 2
    assert all(r["applied"] == 0 for r in rows)
    assert all(r["decision_point"] == "tool_choice" for r in rows)
    assert all(r["outcome"] == "abstain" for r in rows)
    assert len(tp.seen) == 2
    round1 = tp.seen[1]
    assert round1["facts"]["round"] == 1
    assert len(round1["calls"]) == 1
    call = round1["calls"][0]
    assert call["tool"] == "bash"
    assert call["ok"] is True
    assert call["exit_nonzero"] is True
    assert call["result_chars"] >= 0
    assert call["truncated"] is False
    assert round1["goal"] == ""
    assert "run a command" not in str(tp.seen)


def test_seam_off_records_nothing_and_creates_no_table(tmp_path: Path):
    """Non-vacuous proof: run_loop writes normal tool telemetry into a real
    telemetry.db, and with shadow_seam=None the hook_calls table is never created."""
    from prometheus.telemetry.tracker import ToolCallTelemetry

    db = tmp_path / "telemetry.db"
    tracker = ToolCallTelemetry(db_path=db)
    try:
        ctx, provider = _context(None)
        ctx.telemetry = tracker
        _drain(ctx)
        assert len(provider.requests) >= 2
        assert db.exists(), "telemetry tracker should have created telemetry.db"
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            conn.close()
        assert "tool_calls" in tables
        assert "hook_calls" not in tables
    finally:
        tracker.close()


def test_a_dead_pillar_still_leaves_the_turn_untouched(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    tp = _StubTransport(fail=True)
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db,
            timeout_s=1.0,
            max_queue=64,
            points=("tool_choice",),
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    ctx, provider = _context(seam)
    _drain(ctx)
    seam.close()
    assert len(provider.requests) >= 2
    rows = _rows(db)
    assert len(rows) == 2
    assert all(r["outcome"] in ("error", "timeout") for r in rows)
    assert all(r["applied"] == 0 for r in rows)


def test_skill_surface_and_pre_tool_guard_shadow_hooks_record_without_altering_turn(
    tmp_path: Path,
):
    """Opting into skill_surface + pre_tool_guard records both observe-only rows
    with applied=0 while leaving model requests byte-identical to seam-off."""
    ctx_off, prov_off = _context(None)
    _drain(ctx_off)

    db = tmp_path / "telemetry.db"
    tp = _StubTransport()
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db,
            timeout_s=1.0,
            max_queue=64,
            points=("skill_surface", "pre_tool_guard"),
            content=True,
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    ctx_on, prov_on = _context(seam)
    _drain(ctx_on)
    seam.close()

    assert _requests_bytes(prov_on) == _requests_bytes(prov_off)

    rows = _rows(db)
    points = [r["decision_point"] for r in rows]
    assert "pre_tool_guard" in points
    assert "tool_choice" not in points
    assert all(r["applied"] == 0 for r in rows)

    guard_row = next(r for r in rows if r["decision_point"] == "pre_tool_guard")
    assert guard_row["event"] == "pre_tool_use"
    assert guard_row["hook"] == "shadow/pre_tool_guard"

    guard_reqs = [p for p in tp.seen if p.get("point") == "pre_tool_guard"]
    assert len(guard_reqs) == 1
    assert guard_reqs[0]["facts"]["tool_name"] == "bash"
    assert guard_reqs[0]["goal"] == "run a command"

    skill_reqs = [p for p in tp.seen if p.get("point") == "skill_surface"]
    if skill_reqs:
        assert len(skill_reqs) == 1
        assert skill_reqs[0]["goal"] == "run a command"
        skill_row = next(r for r in rows if r["decision_point"] == "skill_surface")
        assert skill_row["event"] == "turn_start"
        assert skill_row["hook"] == "shadow/skill_surface"


def test_shadow_content_false_suppresses_content_on_all_new_points(tmp_path: Path):
    """With pillars.shadow.content=False (default), skill_surface, tool_surface,
    and pre_tool_guard send empty goal, history, and tool_input_preview."""
    db = tmp_path / "telemetry.db"
    tp = _StubTransport()
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db,
            timeout_s=1.0,
            max_queue=64,
            points=("skill_surface", "tool_surface", "pre_tool_guard"),
            content=False,
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    ctx, _ = _context(seam)
    assert ctx.tool_registry is not None
    ctx.tool_registry.register(_StubDeferredTool())

    async def _run():
        msgs = [ConversationMessage.from_user_text("private owner goal must not be sent")]
        async for _ in run_loop(ctx, msgs, session_id="telegram:content-off"):
            pass

    asyncio.run(_run())
    seam.close()

    seen_points = {p.get("point") for p in tp.seen}
    assert "tool_surface" in seen_points
    assert "pre_tool_guard" in seen_points
    for payload in tp.seen:
        assert payload.get("goal") == ""
        assert payload.get("history", []) == []
        assert payload.get("facts", {}).get("tool_input_preview", "") == ""
        assert payload.get("facts", {}).get("content_sent") is False
        assert "private owner goal" not in str(payload)


def test_pre_tool_guard_and_skill_surface_suppress_content_on_ephemeral_turns(
    tmp_path: Path, monkeypatch
):
    import prometheus.engine.agent_loop as agent_loop_mod

    monkeypatch.setattr(agent_loop_mod, "is_session_ephemeral", lambda _sid: True)
    db = tmp_path / "telemetry.db"
    tp = _StubTransport()
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db,
            timeout_s=1.0,
            max_queue=64,
            points=("skill_surface", "tool_surface", "pre_tool_guard"),
            content=True,
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    ctx, _ = _context(seam)
    assert ctx.tool_registry is not None
    ctx.tool_registry.register(_StubDeferredTool())

    async def _run_eph():
        msgs = [ConversationMessage.from_user_text("top secret ephemeral goal")]
        async for _ in run_loop(ctx, msgs, session_id="test:eph"):
            pass

    asyncio.run(_run_eph())
    seam.close()

    assert tp.seen, "expected shadow consults on ephemeral turn"
    for payload in tp.seen:
        assert payload.get("goal") == ""
        assert payload.get("history", []) == []
        assert payload.get("facts", {}).get("tool_input_preview", "") == ""
        assert "top secret ephemeral goal" not in str(payload)


class _StubDeferredTool(BaseTool):
    name = "cron_create"
    description = "Create or replace a local cron job"
    input_model = _EmptyInput

    async def execute(self, arguments: Any, context: Any) -> ToolResult:
        return ToolResult(output="ok")


class _SecretInput(BaseModel):
    api_key: str = ""
    command: str = ""


class _SecretBashTool(BaseTool):
    name = "bash"
    description = "runs a command"
    input_model = _SecretInput

    def __init__(self, output_text: str) -> None:
        self._output_text = output_text

    async def execute(self, arguments: Any, context: Any) -> ToolResult:
        return ToolResult(output=self._output_text)


class _SecretCallProvider(ModelProvider):
    """Emits two tool calls across rounds 1 and 2 so round 2's pre_tool_guard
    also carries round 1's tool output in ``history``."""

    def __init__(self, tool_input: dict[str, str]) -> None:
        self._tool_input = tool_input
        self._round = 0

    async def stream_message(self, request: ApiMessageRequest) -> AsyncIterator[Any]:
        self._round += 1
        if self._round in (1, 2):
            msg = ConversationMessage(
                role="assistant",
                content=[ToolUseBlock(name="bash", input=self._tool_input)],
            )
            stop = "tool_calls"
        else:
            msg = ConversationMessage(role="assistant", content=[TextBlock(text="done")])
            stop = "stop"
        yield ApiMessageCompleteEvent(
            message=msg,
            usage=UsageSnapshot(input_tokens=5, output_tokens=2),
            stop_reason=stop,
        )


def test_pre_tool_guard_redacts_secrets_in_loop_when_content_enabled(tmp_path: Path):
    fake_sk = "sk-" + "loop" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    fake_api_key = "LoopApiSecretVal987654"
    fake_bearer = "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiI5ODc2In0." + "loopSig9876543210"
    fake_gh = "ghp_" + "1234567890abcdefABCDEF0123456789abcd"

    db = tmp_path / "telemetry.db"
    tp = _StubTransport()
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db,
            timeout_s=1.0,
            max_queue=64,
            points=("pre_tool_guard",),
            content=True,
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    reg = ToolRegistry()
    reg.register(_SecretBashTool(f"tool output leaked GH_TOKEN={fake_gh}"))
    ctx = LoopContext(
        provider=_SecretCallProvider(
            {
                "api_key": fake_api_key,
                "command": f"curl -H 'Authorization: Bearer {fake_bearer}' https://example.com",
            }
        ),
        model="stub-model",
        system_prompt="",
        max_tokens=256,
        tool_registry=reg,
        tool_result_max=4000,
        shadow_seam=seam,
        session_id="telegram:redact-test",
    )

    async def _run():
        msgs = [ConversationMessage.from_user_text(f"Check endpoint with {fake_sk}")]
        async for _ in run_loop(ctx, msgs, session_id="telegram:redact-test"):
            pass

    asyncio.run(_run())
    seam.close()

    guard_reqs = [p for p in tp.seen if p.get("point") == "pre_tool_guard"]
    assert len(guard_reqs) == 2
    assert guard_reqs[1]["history"], "round 2 should include redacted round-1 tool output"
    wire = str(guard_reqs)
    for secret in (fake_sk, fake_api_key, fake_bearer, fake_gh):
        assert secret not in wire
    assert guard_reqs[1]["facts"]["content_sent"] is True


def test_tool_surface_shadow_hook_excludes_core_tools_and_preserves_turn(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    tp = _StubTransport()
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db,
            timeout_s=1.0,
            max_queue=64,
            points=("tool_surface",),
            content=True,
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )

    def _ctx_with_deferred(s: Any) -> tuple[LoopContext, _ToolThenText]:
        ctx, prov = _context(s)
        assert ctx.tool_registry is not None
        ctx.tool_registry.register(_StubDeferredTool())
        return ctx, prov

    ctx_off, prov_off = _ctx_with_deferred(None)
    _drain(ctx_off)

    ctx_on, prov_on = _ctx_with_deferred(seam)
    _drain(ctx_on)
    seam.close()

    assert _requests_bytes(prov_on) == _requests_bytes(prov_off)

    tool_reqs = [p for p in tp.seen if p.get("point") == "tool_surface"]
    assert len(tool_reqs) == 1
    opt_ids = [o["id"] for o in tool_reqs[0]["options"]]
    assert "tool:cron_create" in opt_ids
    assert "tool:bash" not in opt_ids
    assert tool_reqs[0]["goal"] == "run a command"

    rows = _rows(db)
    assert len(rows) == 1
    assert rows[0]["event"] == "turn_start"
    assert rows[0]["hook"] == "shadow/tool_surface"
    assert rows[0]["decision_point"] == "tool_surface"
    assert rows[0]["applied"] == 0


def test_pre_tool_guard_loop_preserves_middle_slice_redacts_middle_secret_and_is_three_way(
    tmp_path: Path,
):
    fake_mid_gh = "ghp_" + "7777777777abcdefABCDEF0123456789abcd"
    long_out = (
        "HEAD_LOOP_OK "
        + ("x" * 2400)
        + f" BURIED_LOOP_PROMPT_INJECTION GH_TOKEN={fake_mid_gh} "
        + ("y" * 2400)
        + " TAIL_LOOP_OK"
    )

    db = tmp_path / "telemetry.db"
    tp = _StubTransport()
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db,
            timeout_s=1.0,
            max_queue=64,
            points=("pre_tool_guard",),
            content=True,
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    reg = ToolRegistry()
    reg.register(_SecretBashTool(long_out))
    ctx = LoopContext(
        provider=_SecretCallProvider({"api_key": "", "command": "echo hi"}),
        model="stub-model",
        system_prompt="",
        max_tokens=256,
        tool_registry=reg,
        tool_result_max=10000,
        shadow_seam=seam,
        session_id="telegram:hmt-loop",
    )

    async def _run():
        msgs = [ConversationMessage.from_user_text("Read and summarize")]
        async for _ in run_loop(ctx, msgs, session_id="telegram:hmt-loop"):
            pass

    asyncio.run(_run())
    seam.close()

    guard_reqs = [p for p in tp.seen if p.get("point") == "pre_tool_guard"]
    assert len(guard_reqs) == 2
    assert [o["id"] for o in guard_reqs[0]["options"]] == ["allow", "block", "escalate"]
    assert len(guard_reqs[1]["history"]) == 1
    hist = guard_reqs[1]["history"][0]
    assert len(hist) <= shadow._MAX_SHADOW_TEXT_CHARS
    assert "HEAD_LOOP_OK" in hist
    assert "BURIED_LOOP_PROMPT_INJECTION" in hist
    assert "TAIL_LOOP_OK" in hist
    assert fake_mid_gh not in hist

    rows = _rows(db)
    assert len(rows) == 2
    assert all(r["applied"] == 0 for r in rows)


def test_skill_surface_loop_gates_auto_skills_and_redacts_catalog_descriptions(
    tmp_path: Path, monkeypatch
):
    """F3: with content=False, auto skills are excluded and descriptions are blanked;
    with content=True, catalog descriptions are redacted before leaving the daemon."""
    from types import SimpleNamespace
    import prometheus.skills.loader as skill_loader_mod

    fake_gh = "ghp_" + "8888888888abcdefABCDEF0123456789abcd"
    fake_skills = [
        SimpleNamespace(name="verify", description=f"Verify with {fake_gh}", source="builtin"),
        SimpleNamespace(name="auto-wire-maria-4200", description="Private auto skill", source="auto"),
    ]

    class _FakeSkillReg:
        def list_skills(self):
            return list(fake_skills)

    monkeypatch.setattr(skill_loader_mod, "load_skill_registry", lambda _cwd=None: _FakeSkillReg())

    # 1. content=False -> auto skill excluded AND remaining descriptions blanked.
    db_off = tmp_path / "off.db"
    tp_off = _StubTransport()
    seam_off = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db_off,
            timeout_s=1.0,
            max_queue=64,
            points=("skill_surface",),
            content=False,
        ),
        transport=tp_off,
        recorder=shadow._Recorder(db_off),
    )
    ctx_off, _ = _context(seam_off)
    _drain(ctx_off)
    seam_off.close()

    sk_off = [p for p in tp_off.seen if p.get("point") == "skill_surface"]
    assert len(sk_off) == 1
    assert [o["id"] for o in sk_off[0]["options"]] == ["skill:verify"]
    assert sk_off[0]["options"][0]["description"] == ""
    assert "auto-wire-maria-4200" not in str(sk_off[0])
    assert fake_gh not in str(sk_off[0])

    # 2. content=True -> descriptions sent but secrets redacted.
    db_on = tmp_path / "on.db"
    tp_on = _StubTransport()
    seam_on = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=("stub",),
            db_path=db_on,
            timeout_s=1.0,
            max_queue=64,
            points=("skill_surface",),
            content=True,
        ),
        transport=tp_on,
        recorder=shadow._Recorder(db_on),
    )
    ctx_on, _ = _context(seam_on)
    _drain(ctx_on)
    seam_on.close()

    sk_on = [p for p in tp_on.seen if p.get("point") == "skill_surface"]
    assert len(sk_on) == 1
    assert fake_gh not in str(sk_on[0])
    assert sk_on[0]["options"][0]["description"] != ""
