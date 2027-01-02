"""The cloud catalog refresh of 2027-01-01: each row is the vendor's own page, read that day.

Pages: Anthropic's models overview and model pages; Google AI Studio's models, model and deprecations pages; Alibaba
Model Studio's qwen4-max, pricing and Coding Plan pages; Z.ai's pricing, glm-5.4 and Coding Plan FAQ pages; Xiaomi
MiMo's pricing, model and deprecation pages; OpenAI's model, pricing and deprecations pages.

What a new model cannot take matters as much as its price. The Claude 5.6 models and Haiku 5.5 refuse temperature,
top_p and top_k; the 5.6 models refuse a forced tool_choice and an assistant prefill and cannot turn thinking off.
Gemini 3 and 4 cannot turn reasoning off, and ``reasoning_effort: "minimal"`` is a 400 on gemini-4-carbon, neon and
hydrogen. qwen4-max thinks by default, and glm-5.4 takes only ``thinking.type: enabled``. So the requests below are
held to carrying none of those fields, on ordinary turns and on the short side calls alike.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.providers.anthropic import AnthropicProvider, _native_tool_choice
from prometheus.providers.anthropic_models import forced_tool_choice_supported
from prometheus.providers.base import ApiMessageRequest

STANDIN_KEY = "sk-standin-not-a-real-key"

_ANTHROPIC_OK = "\n".join([
    'data: {"type":"message_start","message":{"model":"claude-sonnet-5-6","usage":{"input_tokens":5}}}',
    'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
    'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}',
    'data: {"type":"content_block_stop","index":0}',
    'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}',
    'data: {"type":"message_stop"}',
]) + "\n"

_OPENAI_OK = "\n".join([
    'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}',
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
    '"usage":{"prompt_tokens":5,"completion_tokens":1}}',
    "data: [DONE]",
]) + "\n"

#: Fields that set sampling, or ask a model to think or not to. None may reach the models below.
_SAMPLING = {"temperature", "top_p", "top_k"}
_THINKING = {"thinking", "reasoning_effort", "chat_template_kwargs", "enable_thinking", "reasoning"}


def _capture(monkeypatch, body: str) -> list[dict]:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, text=body)

    real = httpx.AsyncClient

    def client(*a, **k):
        k["transport"] = httpx.MockTransport(handler)
        return real(*a, **k)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return sent


def _ask(provider, model: str, **request_kw) -> None:
    request = ApiMessageRequest(
        model=model, messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])], max_tokens=64,
        tools=[{"name": "web_search", "description": "search", "input_schema": {"type": "object"}}],
        **request_kw)

    async def collect():
        return [e async for e in provider.stream_message(request)]

    asyncio.run(collect())


# The ordinary turn, a short side call, a run asked not to think, and the thinking check's own "off" question.
_REQUEST_KINDS = [{}, {"side_call": True}, {"suppress_thinking": True}, {"thinking": "off"}]


# ── Anthropic ──────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6", "anthropic/claude-opus-5-6",
                                   "us.anthropic.claude-sonnet-5-6"])
def test_claude_5_6_gets_auto_for_a_forced_tool_choice(model):
    assert not forced_tool_choice_supported(model)
    assert _native_tool_choice("required", model) == {"type": "auto"}
    assert _native_tool_choice({"tool": "web_search"}, model) == {"type": "auto"}


@pytest.mark.parametrize("kind", _REQUEST_KINDS)
@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"])
def test_claude_is_sent_no_sampling_no_thinking_field_and_no_prefill(monkeypatch, model, kind):
    sent = _capture(monkeypatch, _ANTHROPIC_OK)
    _ask(AnthropicProvider(api_key=STANDIN_KEY, model=model), model, **kind)
    [payload] = sent
    assert not (set(payload) & (_SAMPLING | _THINKING)), sorted(payload)
    # A prefill is a last message from the assistant; the request ends with the user's.
    assert payload["messages"][-1]["role"] == "user"
    assert payload["tool_choice"] == {"type": "auto"}


def test_an_anthropic_400_shows_anthropic_s_own_words():
    """Opus 5.6 answers 400 on an account without 30-day data retention. The chat shows what Anthropic said; the
    sentence below is a stand-in, not Anthropic's text."""
    from prometheus.api.turn_errors import KIND_BAD_REQUEST, classify_turn_error

    said = "stand-in: this model is not available to an organization without the required retention setting"
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error",
                                                                     "message": said}}, request=request)
    out = classify_turn_error(httpx.HTTPStatusError("400", request=request, response=response))
    assert (out["kind"], out["provider"], out["status"], out["message"]) == (KIND_BAD_REQUEST, "anthropic", 400, said)


# ── prices, caps and windows ───────────────────────────────────────────────────────────────────────────────────

#: model -> ((input, output) per Mtok, the documented output maximum or None, the window or None)
NEW_ROWS: dict[str, tuple[tuple[float, float], int | None, int | None]] = {
    "claude-opus-5-6": ((4.00, 20.00), 128000, 1_000_000),
    "claude-sonnet-5-6": ((2.00, 10.00), 128000, 1_000_000),
}


@pytest.mark.parametrize("model", sorted(NEW_ROWS))
def test_a_new_row_is_priced_capped_and_windowed_from_its_page(model):
    from prometheus.context.budget import KNOWN_CLOUD_WINDOWS
    from prometheus.providers.output_caps import MODEL_OUTPUT_LIMITS
    from prometheus.telemetry.cost import PRICING

    price, maximum, window = NEW_ROWS[model]
    assert PRICING[model] == price
    if maximum is not None:
        assert MODEL_OUTPUT_LIMITS[model].maximum == maximum
        assert MODEL_OUTPUT_LIMITS[model].cap <= maximum
    if window is not None:
        assert KNOWN_CLOUD_WINDOWS[model] == window


def test_haiku_4_5_is_budgeted_at_its_200k_window_by_its_dated_id():
    from prometheus.context.budget import KNOWN_CLOUD_WINDOWS, resolve_effective_limit

    assert KNOWN_CLOUD_WINDOWS["claude-haiku-4-5-20251001"] == 200_000
    assert resolve_effective_limit({}, model="claude-haiku-4-5-20251001", local_model="/m/x.gguf") == (
        200_000, "known")
    # The alias is left out while the hosted_route parity trace records it at the cloud default (budget.py).
    assert "claude-haiku-4-5" not in KNOWN_CLOUD_WINDOWS


def test_every_claude_5_6_model_is_offered():
    from prometheus.router.model_router import PRESET_MODEL_CHOICES

    assert {"claude-opus-5-6", "claude-sonnet-5-6"} <= set(PRESET_MODEL_CHOICES["claude"])
