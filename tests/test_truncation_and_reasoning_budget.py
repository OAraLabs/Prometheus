"""Regression tests for output-limit truncation handling and bounded reasoning budget.

Covers:
1. #813 preservation: LOCAL_OUTPUT_CAP stays 4096 when thinking is suppressed,
   and stays 4096 on 32K windows even with thinking enabled so the 80%
   compaction line stays in charge.
2. Thinking-enabled local scaling on 64K/128K measured windows while keeping
   ``window - cap - 2000 >= compaction_threshold(window)``.
3. Configurable ``model.max_tokens`` and ``model.reasoning_budget`` on llama.cpp,
   and guaranteed answer/tool-call reserve via ``compute_reasoning_budget``.
4. Mid-reasoning ``finish_reason=length`` truncation: discards the truncated raw
   reasoning block (never commits it as a completed turn or continues it),
   retries with increased headroom + bounded reasoning budget, and fails loudly
   with ``_StopReason.OUTPUT_TRUNCATED`` once retries or context headroom are
   exhausted.
5. Mid-answer ``finish_reason=length`` truncation: appends a continuation nudge
   counted against context, succeeds on recovery, and fails loudly with
   ``_StopReason.OUTPUT_TRUNCATED`` on exhaustion or full context.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx

from prometheus.context.compactor import compaction_threshold
from prometheus.engine.agent_loop import LoopContext, _StopReason, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.stream_events import AssistantTurnComplete, RoundDiscarded
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
    ModelProvider,
)
from prometheus.providers.llama_cpp import LlamaCppProvider
from prometheus.providers.output_caps import (
    LOCAL_OUTPUT_CAP,
    OutputCaps,
    compute_reasoning_budget,
)
from prometheus.providers.registry import ProviderRegistry
from prometheus.telemetry.outcomes import ERROR_TERMINAL_REASONS, turn_end_outcome
from prometheus.tools.base import ToolRegistry


# ── Helpers ──────────────────────────────────────────────────────────────────


class _ScriptedProvider(ModelProvider):
    """Returns a scripted sequence of (text, stop_reason, truncated_mid_reasoning)."""

    provider_name = "llama_cpp"

    def __init__(
        self,
        steps: list[tuple[str, str | None, bool]],
        *,
        suppress_thinking: bool = False,
    ) -> None:
        self._steps = list(steps)
        self._suppress_thinking = suppress_thinking
        self.requests: list[ApiMessageRequest] = []

    async def stream_message(self, request: ApiMessageRequest):
        self.requests.append(request)
        idx = min(len(self.requests) - 1, len(self._steps) - 1)
        text, stop_reason, mid_reasoning = self._steps[idx]
        if text:
            yield ApiTextDeltaEvent(text=text)
        msg = ConversationMessage(
            role="assistant",
            content=[TextBlock(text=text)] if text else [],
        )
        yield ApiMessageCompleteEvent(
            message=msg,
            usage=UsageSnapshot(input_tokens=100, output_tokens=request.max_tokens),
            stop_reason=stop_reason,
            truncated_mid_reasoning=mid_reasoning,
        )


class _MeasuredCompactor:
    """Stub compactor reporting a measured window and recording planned caps."""

    def __init__(self, window: int, *, estimated: int = 1000) -> None:
        self.window = window
        self.estimated = estimated
        self.planned: list[int] = []

    def limit_for(self, model, backend=None):  # noqa: ANN001
        return self.window

    def is_measured(self, model, backend=None):  # noqa: ANN001
        return True

    def estimate_total(self, system_prompt, messages, tools_chars=0):  # noqa: ANN001
        return self.estimated

    async def apply(self, messages, *, max_tokens=None, **kw):  # noqa: ANN001
        if max_tokens is not None:
            self.planned.append(max_tokens)
        return messages


def _llama_sse(
    *,
    content: str = "",
    reasoning: str = "",
    finish: str = "stop",
    completion_tokens: int = 64,
) -> str:
    base = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1790000000,
        "model": "served-local",
    }
    deltas: list[dict] = []
    if reasoning:
        deltas.append({"role": "assistant", "reasoning_content": reasoning})
    if content:
        deltas.append({"role": "assistant", "content": content})
    chunks = [
        {**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
        for d in deltas
    ]
    chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    chunks.append(
        {
            **base,
            "choices": [],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": completion_tokens,
                "total_tokens": 120 + completion_tokens,
            },
        }
    )
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def _serve_sse(monkeypatch, bodies: list[str]) -> list[dict]:
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        body = bodies[min(len(seen) - 1, len(bodies) - 1)]
        return httpx.Response(
            200,
            content=body.encode(),
            headers={"content-type": "text/event-stream"},
        )

    real = httpx.AsyncClient

    def client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return seen


# ── Output cap & #813 preservation ───────────────────────────────────────────


def test_thinking_local_cap_preserves_813_on_32k_and_scales_on_64k_and_128k():
    llama = SimpleNamespace(provider_name="llama_cpp", route_max_tokens=None)
    caps = OutputCaps()

    # Thinking OFF: always 4096 regardless of large window (#813).
    assert caps.resolve("local-27b", provider=llama, default=4096,
                        window=32768, window_measured=True, thinking=False) == (4096, "local")
    assert caps.resolve("local-27b", provider=llama, default=4096,
                        window=65536, window_measured=True, thinking=False) == (4096, "local")

    # Thinking ON on 32K: stays 4096 so 80% compaction line stays in charge (#813).
    cap_32k, src_32k = caps.resolve("local-27b", provider=llama, default=4096,
                                    window=32768, window_measured=True, thinking=True)
    assert (cap_32k, src_32k) == (LOCAL_OUTPUT_CAP, "local")
    assert 32768 - cap_32k - 2000 >= compaction_threshold(32768)

    # Thinking ON on 64K and 128K: scales safely while preserving the 80% line.
    cap_64k, src_64k = caps.resolve("local-27b", provider=llama, default=4096,
                                    window=65536, window_measured=True, thinking=True)
    assert (cap_64k, src_64k) == (8192, "local+thinking")
    assert 65536 - cap_64k - 2000 >= compaction_threshold(65536)

    cap_128k, src_128k = caps.resolve("local-27b", provider=llama, default=4096,
                                      window=131072, window_measured=True, thinking=True)
    assert (cap_128k, src_128k) == (16384, "local+thinking")
    assert 131072 - cap_128k - 2000 >= compaction_threshold(131072)


def test_llama_cpp_registry_wires_max_tokens_and_reasoning_budget():
    prov = ProviderRegistry.create({
        "provider": "llama_cpp",
        "base_url": "http://unit.test",
        "suppress_thinking": False,
        "max_tokens": 12288,
        "reasoning_budget": 6144,
    })
    assert isinstance(prov, LlamaCppProvider)
    assert prov.route_max_tokens == 12288
    assert prov._reasoning_budget == 6144

    # Default (0 / absent) stays None so OutputCaps falls through to local/auto.
    default_prov = ProviderRegistry.create({
        "provider": "llama_cpp",
        "base_url": "http://unit.test",
    })
    assert default_prov.route_max_tokens is None
    assert default_prov._reasoning_budget is None


# ── Bounded reasoning budget ─────────────────────────────────────────────────


def test_compute_reasoning_budget_always_reserves_answer_headroom():
    # Auto budgets leave half for reasoning and half (>= 2048) for answer/tool call.
    assert compute_reasoning_budget(4096) == 2048
    assert compute_reasoning_budget(8192) == 4096
    assert compute_reasoning_budget(16384) == 8192

    # Explicit budget is honored when within safe headroom.
    assert compute_reasoning_budget(8192, 3000) == 3000

    # Misconfigured explicit budget >= max_tokens is clamped so >= 2048 remains.
    assert compute_reasoning_budget(8192, 8192) == 6144
    assert compute_reasoning_budget(8192, 50000) == 6144
    assert compute_reasoning_budget(4096, 4096) == 2048


def test_llama_cpp_payload_forwards_thinking_budget_only_when_thinking_enabled():
    req = ApiMessageRequest(
        model="local-27b",
        messages=[ConversationMessage.from_user_text("solve")],
        max_tokens=8192,
        reasoning_budget=4096,
    )

    suppressed = LlamaCppProvider(base_url="http://unit.test", suppress_thinking=True)
    payload_off = suppressed._build_request_payload(req)
    assert "thinking_budget_tokens" not in payload_off
    assert payload_off["chat_template_kwargs"]["enable_thinking"] is False

    thinking = LlamaCppProvider(base_url="http://unit.test", suppress_thinking=False)
    payload_on = thinking._build_request_payload(req)
    assert payload_on["thinking_budget_tokens"] == 4096
    assert "chat_template_kwargs" not in payload_on


# ── Truncation recovery & exhaustion in run_loop ─────────────────────────────


def test_mid_reasoning_length_stop_discards_reasoning_and_retries_with_more_headroom(monkeypatch):
    """End-to-end with LlamaCppProvider: first reply hits finish_reason=length
    mid-reasoning (empty content, raw reasoning_content); loop discards it,
    retries with larger max_tokens + bounded thinking_budget_tokens, and succeeds."""
    seen = _serve_sse(
        monkeypatch,
        [
            _llama_sse(
                content="",
                reasoning="Let me think about every possibility forever...",
                finish="length",
                completion_tokens=8192,
            ),
            _llama_sse(
                content="Final verified answer.",
                reasoning="Checked quickly.",
                finish="stop",
                completion_tokens=120,
            ),
        ],
    )
    compactor = _MeasuredCompactor(65536, estimated=4000)
    provider = LlamaCppProvider(base_url="http://unit.test", suppress_thinking=False)
    ctx = LoopContext(
        provider=provider,
        model="local-27b",
        system_prompt="You are a test.",
        max_tokens=4096,
        tool_registry=ToolRegistry(),
        output_caps=OutputCaps(),
        compactor=compactor,
        max_truncation_retries=2,
    )
    messages = [ConversationMessage.from_user_text("Solve X")]

    async def _run():
        return [ev async for ev, _ in run_loop(ctx, messages)]

    events = asyncio.run(_run())

    # Two requests were made: 8192 (64K thinking cap) -> 12288 (increased headroom).
    assert len(seen) == 2
    assert seen[0]["max_tokens"] == 8192
    assert seen[0]["thinking_budget_tokens"] == 4096
    assert seen[1]["max_tokens"] == 12288
    assert seen[1]["thinking_budget_tokens"] == 6144
    # Compactor planned around the escalated cap on retry (counted against context).
    assert compactor.planned == [8192, 12288]

    # Truncated reasoning round was discarded, NEVER committed to messages.
    assert any(
        isinstance(e, RoundDiscarded) and e.reason == "output_truncated_mid_reasoning"
        for e in events
    )
    completes = [e for e in events if isinstance(e, AssistantTurnComplete)]
    assert len(completes) == 1
    assert completes[0].stop_reason is None
    assert completes[0].message.text == "Final verified answer."
    assert all("every possibility forever" not in (m.text or "") for m in messages)


def test_mid_reasoning_length_exhaustion_stops_with_output_truncated():
    provider = _ScriptedProvider(
        [
            ("raw thought 1", "length", True),
            ("raw thought 2", "length", True),
            ("raw thought 3", "length", True),
        ],
        suppress_thinking=False,
    )
    compactor = _MeasuredCompactor(65536, estimated=2000)
    ctx = LoopContext(
        provider=provider,
        model="local-27b",
        system_prompt="You are a test.",
        max_tokens=4096,
        tool_registry=ToolRegistry(),
        output_caps=OutputCaps(),
        compactor=compactor,
        max_truncation_retries=2,
    )
    messages = [ConversationMessage.from_user_text("Solve Y")]

    async def _run():
        return [ev async for ev, _ in run_loop(ctx, messages)]

    events = asyncio.run(_run())

    # 1 initial + 2 retries = 3 attempts, then terminal OUTPUT_TRUNCATED.
    assert len(provider.requests) == 3
    assert [r.max_tokens for r in provider.requests] == [8192, 12288, 18432]
    completes = [e for e in events if isinstance(e, AssistantTurnComplete)]
    assert len(completes) == 1
    assert completes[0].stop_reason == _StopReason.OUTPUT_TRUNCATED
    assert "truncated at the output token limit" in completes[0].message.text.lower()
    # Telemetry v2 classifies OUTPUT_TRUNCATED as error_terminal.
    assert _StopReason.OUTPUT_TRUNCATED in ERROR_TERMINAL_REASONS
    assert turn_end_outcome(_StopReason.OUTPUT_TRUNCATED, "prose") == "error_terminal"


def test_mid_answer_length_stop_continues_and_recovers():
    provider = _ScriptedProvider(
        [
            ("Part 1 of the answer ", "length", False),
            ("and Part 2 finished.", "stop", False),
        ],
        suppress_thinking=True,
    )
    ctx = LoopContext(
        provider=provider,
        model="local-27b",
        system_prompt="You are a test.",
        max_tokens=4096,
        tool_registry=ToolRegistry(),
        max_truncation_retries=2,
    )
    messages = [ConversationMessage.from_user_text("Write a long answer")]

    async def _run():
        return [ev async for ev, _ in run_loop(ctx, messages)]

    events = asyncio.run(_run())

    assert len(provider.requests) == 2
    # Continuation prompt is in messages so retries count against context.
    assert any("[CONTINUATION:" in (m.text or "") for m in messages)
    completes = [e for e in events if isinstance(e, AssistantTurnComplete)]
    assert len(completes) == 2
    assert completes[-1].stop_reason is None
    assert completes[-1].message.text == "and Part 2 finished."


def test_mid_answer_length_exhaustion_fails_loudly():
    provider = _ScriptedProvider(
        [
            ("Part 1...", "length", False),
            ("Part 2...", "length", False),
        ],
        suppress_thinking=True,
    )
    ctx = LoopContext(
        provider=provider,
        model="local-27b",
        system_prompt="You are a test.",
        max_tokens=4096,
        tool_registry=ToolRegistry(),
        max_truncation_retries=1,
    )
    messages = [ConversationMessage.from_user_text("Write forever")]

    async def _run():
        return [ev async for ev, _ in run_loop(ctx, messages)]

    events = asyncio.run(_run())

    assert len(provider.requests) == 2
    completes = [e for e in events if isinstance(e, AssistantTurnComplete)]
    assert completes[-1].stop_reason == _StopReason.OUTPUT_TRUNCATED
    assert "could not finish" in completes[-1].message.text.lower()


def test_mid_reasoning_retry_stops_immediately_when_context_window_has_no_headroom():
    provider = _ScriptedProvider(
        [("raw thought", "length", True)],
        suppress_thinking=False,
    )
    # Prompt already consumes 32,000 of a 32,768 measured window -> < 1024 remaining.
    compactor = _MeasuredCompactor(32768, estimated=32000)
    ctx = LoopContext(
        provider=provider,
        model="local-27b",
        system_prompt="You are a test.",
        max_tokens=4096,
        tool_registry=ToolRegistry(),
        output_caps=OutputCaps(),
        compactor=compactor,
        max_truncation_retries=2,
    )
    messages = [ConversationMessage.from_user_text("Huge context")]

    async def _run():
        return [ev async for ev, _ in run_loop(ctx, messages)]

    events = asyncio.run(_run())

    # Must NOT retry when measured context headroom cannot fit a retry.
    assert len(provider.requests) == 1
    completes = [e for e in events if isinstance(e, AssistantTurnComplete)]
    assert len(completes) == 1
    assert completes[0].stop_reason == _StopReason.OUTPUT_TRUNCATED
