"""What the Anthropic provider sends so the Claude 5.5 family can run at all.

Two request shapes the older models accept are 400s on the 5.5 line (Anthropic's API reference, verified
2026-11-30):

* A forced ``tool_choice`` (``{"type": "any"}`` or ``{"type": "tool"}``) on Opus 5.5 and Sonnet 5.5 (and the
  Fable/Mythos 5.x line). The provider sends ``auto`` for those models instead, and says so in the log.
* A thinking block replayed after the history before it changed (compaction, a rebuilt system prompt), on an
  account where the conversation check is enforced. The provider resends that one request once without thinking
  blocks, which is Anthropic's documented recovery.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from prometheus.engine.messages import ConversationMessage, TextBlock, ThinkingBlock, ToolUseBlock
from prometheus.providers.anthropic import AnthropicProvider, _build_anthropic_messages, _native_tool_choice
from prometheus.providers.anthropic_models import forced_tool_choice_supported
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest

# ── tool_choice ────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-sonnet-5-5", "anthropic/claude-opus-5-5",
                                   "us.anthropic.claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2",
                                   "claude-fable-5-3", "claude-mythos-5-2"])
def test_a_model_that_refuses_a_forced_choice_gets_auto(model, caplog):
    assert not forced_tool_choice_supported(model)
    with caplog.at_level("WARNING"):
        assert _native_tool_choice("required", model) == {"type": "auto"}
        assert _native_tool_choice({"tool": "web_search"}, model) == {"type": "auto"}
    assert "refuses a forced tool_choice" in caplog.text


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "claude-sonnet-5", "claude-opus-5", "claude-fable-5",
                                   "claude-fable-5-20260101", "claude-haiku-4-5-20251001", ""])
def test_other_models_keep_the_forced_shape(model):
    assert forced_tool_choice_supported(model)
    assert _native_tool_choice("required", model) == {"type": "any"}
    assert _native_tool_choice({"tool": "web_search"}, model) == {"type": "tool", "name": "web_search"}


def test_an_unmapped_choice_still_refuses_loudly():
    with pytest.raises(ValueError):
        _native_tool_choice("sometimes", "claude-opus-5-5")


# ── thinking blocks bound to an edited history ─────────────────────────────────────────────────────────────────

_BOUND = ("messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different "
          "conversation. Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\".")

_OK_STREAM = "\n".join([
    'data: {"type":"message_start","message":{"model":"claude-sonnet-5-5","usage":{"input_tokens":5}}}',
    'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
    'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}',
    'data: {"type":"content_block_stop","index":0}',
    'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}',
    'data: {"type":"message_stop"}',
]) + "\n"


def _history() -> list[ConversationMessage]:
    return [
        ConversationMessage(role="user", content=[TextBlock(text="look it up")]),
        ConversationMessage(role="assistant", content=[
            ThinkingBlock(thinking="I should search.", signature="sig-1"),
            ToolUseBlock(id="t1", name="web_search", input={"q": "x"}),
        ]),
        ConversationMessage(role="user", content=[TextBlock(text="and then?")]),
    ]


def _run(monkeypatch, responses: list[httpx.Response], sent: list[dict] | None = None, *,
         messages: list[ConversationMessage] | None = None, model: str = "claude-sonnet-5-5",
         **request_kw) -> tuple[list[dict], list]:
    sent = [] if sent is None else sent

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return responses[len(sent) - 1]

    real = httpx.AsyncClient

    def client(*a, **k):
        k["transport"] = httpx.MockTransport(handler)
        return real(*a, **k)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    provider = AnthropicProvider(api_key="sk-ant-FAKE-not-a-key", model=model)
    request = ApiMessageRequest(model=model, messages=_history() if messages is None else messages, max_tokens=64,
                                **request_kw)

    async def collect():
        return [e async for e in provider.stream_message(request)]

    return sent, asyncio.run(collect())


def _thinking_blocks(payload: dict) -> list[dict]:
    return [b for m in payload["messages"] for b in m["content"]
            if isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking")]


def test_a_bound_elsewhere_400_is_resent_once_without_thinking(monkeypatch):
    sent, events = _run(monkeypatch, [
        httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": _BOUND}}),
        httpx.Response(200, text=_OK_STREAM),
    ])
    assert len(sent) == 2
    assert _thinking_blocks(sent[0]) and not _thinking_blocks(sent[1])
    # Each turn's tool call survives the strip.
    assert any(b.get("type") == "tool_use" for m in sent[1]["messages"] for b in m["content"])
    assert any(isinstance(e, ApiMessageCompleteEvent) for e in events)


def test_a_second_refusal_is_not_retried_again(monkeypatch):
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": _BOUND}}
    sent: list[dict] = []
    with pytest.raises(httpx.HTTPStatusError):
        _run(monkeypatch, [httpx.Response(400, json=body), httpx.Response(400, json=body),
                           httpx.Response(200, text=_OK_STREAM)], sent)
    assert len(sent) == 2


def test_any_other_400_is_not_resent(monkeypatch):
    other = httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error",
                                                                  "message": "max_tokens: too large"}})
    sent: list[dict] = []
    with pytest.raises(httpx.HTTPStatusError):
        _run(monkeypatch, [other, httpx.Response(200, text=_OK_STREAM)], sent)
    assert len(sent) == 1


def test_an_ordinary_build_still_sends_signed_thinking():
    wire = _build_anthropic_messages(_history())
    assert wire[1]["content"][0] == {"type": "thinking", "thinking": "I should search.", "signature": "sig-1"}


def test_a_history_with_no_thinking_is_not_resent(monkeypatch):
    """Stripping would change nothing, so the same request is not sent twice."""
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": _BOUND}}
    sent: list[dict] = []
    plain = [ConversationMessage(role="user", content=[TextBlock(text="hi")])]
    with pytest.raises(httpx.HTTPStatusError):
        _run(monkeypatch, [httpx.Response(400, json=body), httpx.Response(200, text=_OK_STREAM)], sent,
             messages=plain)
    assert len(sent) == 1


# ── the wire, end to end ───────────────────────────────────────────────────────────────────────────────────────

_TOOLS = [{"name": "web_search", "description": "search", "input_schema": {"type": "object", "properties": {}}}]


@pytest.mark.parametrize("model,wire", [("claude-opus-5-5", {"type": "auto"}),
                                        ("claude-haiku-5-5", {"type": "any"})])
def test_the_request_on_the_wire_carries_the_choice_the_model_accepts(monkeypatch, model, wire):
    sent, _ = _run(monkeypatch, [httpx.Response(200, text=_OK_STREAM)], model=model, tools=_TOOLS,
                   tool_choice="required", messages=[ConversationMessage(role="user", content=[TextBlock(text="go")])])
    assert sent[0]["tool_choice"] == wire


# ── Haiku 5.5's long-prompt price ──────────────────────────────────────────────────────────────────────────────

def test_haiku_5_5_bills_its_upper_rate_past_a_100k_prompt():
    from prometheus.telemetry.cost import CostTracker, price_for

    assert price_for("claude-haiku-5-5") == (0.10, 0.50)
    assert price_for("claude-haiku-5-5", prompt_tokens=100_000) == (0.10, 0.50)
    assert price_for("claude-haiku-5-5", prompt_tokens=100_001) == (0.50, 2.50)
    assert price_for("claude-sonnet-5-5", prompt_tokens=900_000) == (2.00, 10.00)

    tracker = CostTracker()
    short = tracker.record("claude-haiku-5-5", 50_000, 1_000)
    long = tracker.record("claude-haiku-5-5", 300_000, 1_000)
    assert short == pytest.approx((50_000 * 0.10 + 1_000 * 0.50) / 1e6)
    assert long == pytest.approx((300_000 * 0.50 + 1_000 * 2.50) / 1e6)
