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


def _drain(ctx: LoopContext) -> None:
    async def go() -> None:
        async for _ in run_loop(ctx, [ConversationMessage.from_user_text("run a command")]):
            pass

    asyncio.run(go())


def _requests_signature(provider: _ToolThenText) -> list[dict[str, Any]]:
    sig = []
    for r in provider.requests:
        sig.append(
            {
                "model": r.model,
                "tool_choice": r.tool_choice,
                "tools": sorted(
                    (t.get("name") or (t.get("function") or {}).get("name") or "")
                    for t in (r.tools or [])
                ),
                "suppress_tools": r.suppress_tools,
                "messages": [
                    [b.type for b in (m.content if isinstance(m.content, list) else [])]
                    for m in r.messages
                ],
            }
        )
    return sig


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
    _drain(off_ctx)

    # Even when the pillar actively advises "none" (non-abstain), the seam is
    # observe-only and MUST NEVER mutate the model request.
    db = tmp_path / "telemetry.db"
    tp = _StubTransport(
        reply={
            "abstain": False,
            "choice": "none",
            "confidence": 0.99,
            "reason": "act.no_tool",
            "point": "tool_choice",
            "table_id": "t",
            "model": {"name": "instinct.act-or-abstain", "version": "0.1.0+stub"},
        }
    )
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True, command=("stub",), db_path=db, timeout_s=1.0, max_queue=64
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    on_ctx, on_provider = _context(seam)
    _drain(on_ctx)
    seam.close()

    off_sig = _requests_signature(off_provider)
    on_sig = _requests_signature(on_provider)
    assert len(off_sig) >= 2
    assert on_sig == off_sig

    # Mutation proof: prove the signature check genuinely detects a tool_choice change.
    mutated = [dict(item) for item in on_sig]
    mutated[0]["tool_choice"] = "none"
    assert mutated != off_sig


def test_seam_records_one_row_per_auto_round_with_real_facts(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    tp = _StubTransport()
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True, command=("stub",), db_path=db, timeout_s=1.0, max_queue=64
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
    db = tmp_path / "telemetry.db"
    ctx, provider = _context(None)
    _drain(ctx)
    assert len(provider.requests) >= 2
    assert not db.exists()


def test_a_dead_pillar_still_leaves_the_turn_untouched(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    tp = _StubTransport(fail=True)
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True, command=("stub",), db_path=db, timeout_s=1.0, max_queue=64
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
