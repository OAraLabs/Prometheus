"""Regression tests for `oara --once` abnormal-stop exit codes and prose+malformed recovery."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel

from prometheus.__main__ import run_once
from prometheus.engine.agent_loop import LoopContext, _StopReason, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.stream_events import AssistantTurnComplete
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
    ModelProvider,
)
from prometheus.tools.base import BaseTool, ToolRegistry, ToolResult


class _EmptyInput(BaseModel):
    pass


class _EchoTool(BaseTool):
    name = "echo"
    description = "echoes ok"
    input_model = _EmptyInput

    async def execute(self, arguments, context):  # noqa: ANN001
        return ToolResult(output="ok")


class _ScriptedProvider(ModelProvider):
    """Yields scripted (text, tool_uses, dropped_malformed) turns."""

    def __init__(self, script: list[tuple[str, list[ToolUseBlock], int]]) -> None:
        self._script = list(script)
        self.calls = 0

    async def stream_message(self, request: ApiMessageRequest):
        self.calls += 1
        text, tool_uses, dropped = self._script.pop(0) if self._script else ("done", [], 0)
        if text:
            yield ApiTextDeltaEvent(text=text)
        blocks: list = []
        if text:
            blocks.append(TextBlock(text=text))
        blocks.extend(tool_uses)
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=blocks),
            usage=UsageSnapshot(input_tokens=10, output_tokens=10),
            stop_reason="stop",
            dropped_malformed=dropped,
        )


def _ctx(provider: ModelProvider, *, max_turns: int = 10, max_tool_iterations: int = 10) -> LoopContext:
    reg = ToolRegistry()
    reg.register(_EchoTool())
    return LoopContext(
        provider=provider,
        model="stub",
        system_prompt="You are a test.",
        max_tokens=256,
        max_turns=max_turns,
        max_tool_iterations=max_tool_iterations,
        tool_registry=reg,
    )


# ── run_once exit codes ──────────────────────────────────────────────────────


def test_run_once_returns_zero_on_normal_completion(capsys):
    provider = _ScriptedProvider([("All done.", [], 0)])
    rc = asyncio.run(run_once(_ctx(provider), "say hi"))
    out = capsys.readouterr()
    assert rc == 0
    assert "All done." in out.out
    assert out.err == ""


def test_run_once_returns_nonzero_on_empty_response(capsys):
    provider = _ScriptedProvider([("", [], 0), ("", [], 0)])
    rc = asyncio.run(run_once(_ctx(provider), "say hi"))
    out = capsys.readouterr()
    assert rc == 1
    assert _StopReason.EMPTY_RESPONSE in out.err


def test_run_once_returns_nonzero_on_circuit_breaker_from_prose_plus_malformed(capsys):
    """Repeated partial prose + dropped malformed tool calls trip the breaker
    and cause `run_once` to exit non-zero instead of silently succeeding."""
    provider = _ScriptedProvider([
        ("Let me run echo...", [], 1),
        ("Let me run echo...", [], 1),
        ("Let me run echo...", [], 1),
    ])
    rc = asyncio.run(run_once(_ctx(provider), "run echo"))
    out = capsys.readouterr()
    assert rc == 1
    assert provider.calls == 3
    assert _StopReason.CIRCUIT_BREAKER in out.err


def test_run_once_returns_nonzero_on_iteration_limit(capsys):
    call = ToolUseBlock(id="call_1", name="echo", input={})
    provider = _ScriptedProvider([
        ("", [call], 0),
        ("", [ToolUseBlock(id="call_2", name="echo", input={})], 0),
    ])
    rc = asyncio.run(run_once(_ctx(provider, max_tool_iterations=1), "loop"))
    out = capsys.readouterr()
    assert rc == 1
    assert _StopReason.ITERATION_LIMIT in out.err


def test_run_once_returns_nonzero_on_max_turns_exhausted(capsys):
    provider = _ScriptedProvider([
        ("", [ToolUseBlock(id="call_1", name="echo", input={})], 0),
        ("", [ToolUseBlock(id="call_2", name="echo", input={})], 0),
    ])
    rc = asyncio.run(run_once(_ctx(provider, max_turns=1), "loop"))
    out = capsys.readouterr()
    assert rc == 1
    assert "max_turns" in out.err


@pytest.mark.parametrize(
    "stop_reason",
    [
        _StopReason.EMPTY_RESPONSE,
        _StopReason.CIRCUIT_BREAKER,
        _StopReason.ITERATION_LIMIT,
        _StopReason.CONTEXT_OVERFLOW,
        _StopReason.CONTEXT_PREFLIGHT,
        _StopReason.DEGENERATE_OUTPUT,
        _StopReason.BOUNDARY_ESCAPE,
        _StopReason.REPEAT_DETECTOR,
        _StopReason.DIVERGENCE_HALT,
        _StopReason.FORCED_TOOL_NOT_HONORED,
        "output_truncated",
    ],
)
def test_run_once_returns_nonzero_for_every_abnormal_stop_reason(monkeypatch, capsys, stop_reason):
    import prometheus.__main__ as main_mod

    async def _fake_loop(context, messages, **kw):  # noqa: ANN001
        msg = ConversationMessage(role="assistant", content=[TextBlock(text="stopped")])
        yield AssistantTurnComplete(
            message=msg,
            usage=UsageSnapshot(input_tokens=1, output_tokens=1),
            stop_reason=stop_reason,
        ), UsageSnapshot(input_tokens=1, output_tokens=1)

    monkeypatch.setattr(main_mod, "run_loop", _fake_loop)
    rc = asyncio.run(run_once(_ctx(_ScriptedProvider([])), "q"))
    out = capsys.readouterr()
    assert rc == 1
    assert stop_reason in out.err


# ── prose + dropped_malformed recovery ───────────────────────────────────────


def test_prose_plus_dropped_malformed_recovers_with_valid_tool_call():
    """Model emits partial prose + malformed dropped tool call on round 1,
    receives structured feedback, calls `echo` cleanly on round 2, then finishes."""
    provider = _ScriptedProvider([
        ("Checking now...", [], 1),
        ("", [ToolUseBlock(id="call_ok", name="echo", input={})], 0),
        ("Echo returned ok.", [], 0),
    ])
    messages = [ConversationMessage.from_user_text("check")]

    async def _run():
        return [ev async for ev, _ in run_loop(_ctx(provider), messages)]

    events = asyncio.run(_run())
    assert provider.calls == 3
    completes = [e for e in events if isinstance(e, AssistantTurnComplete)]
    assert completes[-1].stop_reason is None
    assert completes[-1].message.text == "Echo returned ok."
    assert any(
        m.role == "user" and m.provenance == "orchestrator" and "malformed tool call" in m.text
        for m in messages
    )
