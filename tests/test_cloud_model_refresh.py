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


# ── the OpenAI-compatible clouds ────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", _REQUEST_KINDS)
@pytest.mark.parametrize("provider,model", [
    ("gemini", "gemini-4-carbon"), ("gemini", "gemini-4-neon"), ("gemini", "gemini-4-hydrogen"),
    ("gemini", "gemini-helium"), ("gemini", "gemini-3.8-flash"),
    ("qwen", "qwen4-max"),
    ("glm", "glm-5.4"), ("glm", "glm-5.3"),
])
def test_a_cloud_model_that_always_reasons_is_sent_no_reasoning_or_thinking_field(monkeypatch, provider, model,
                                                                                  kind):
    """Side calls included, and whatever ``thinking:`` says: a cloud service is sent nothing about thinking, so no
    Gemini 4 model gets ``reasoning_effort`` (``minimal`` is a 400 on three of them) and glm-5.4 never gets
    ``thinking.type: disabled``."""
    from prometheus.providers.registry import ProviderRegistry

    sent = _capture(monkeypatch, _OPENAI_OK)
    _ask(ProviderRegistry.create({"provider": provider, "api_key": STANDIN_KEY, "model": model, "thinking": "off"}),
         model, **kind)
    [payload] = sent
    assert not (set(payload) & (_SAMPLING | _THINKING)), sorted(payload)


# ── prices, caps and windows ───────────────────────────────────────────────────────────────────────────────────

#: model -> ((input, output) per Mtok, the documented output maximum or None, the window or None)
NEW_ROWS: dict[str, tuple[tuple[float, float], int | None, int | None]] = {
    "claude-opus-5-6": ((4.00, 20.00), 128000, 1_000_000),
    "claude-sonnet-5-6": ((2.00, 10.00), 128000, 1_000_000),
    "gemini-3.8-flash": ((1.50, 7.50), 65536, None),
    "gemini-2.5-pro": ((1.50, 7.50), 65536, None),     # served as gemini-3.8-flash, at its rates
    "gemini-4-carbon": ((4.00, 20.00), 65536, 1_048_576),
    "gemini-4-neon": ((3.00, 15.00), 65536, 1_048_576),
    "gemini-4-hydrogen": ((1.50, 7.50), 65536, 1_048_576),
    "gemini-helium": ((1.50, 7.50), 65536, 1_048_576),
    "qwen4-max": ((1.50, 4.50), 131072, 1_000_000),
    "qwen3.8-flash": ((0.15, 0.47), 131072, None),
    "qwen3.7-plus": ((0.40, 1.60), None, None),        # up to a 256K prompt
    "glm-5.4": ((1.40, 4.40), 128000, 1_000_000),
    # Checked, unchanged. MiMo has no cap row: its API wants max_completion_tokens (output_caps.py).
    "mimo-v2.6-pro": ((0.435, 0.87), None, None),
    "mimo-v2.6-flash": ((0.14, 0.28), None, None),
    "gpt-6-luna": ((0.10, 0.50), 128000, 1_050_000),
    "gpt-6.1-terra": ((1.00, 5.00), 128000, 1_050_000),
    "gpt-6.2-sol": ((2.00, 10.00), 128000, 1_050_000),
    "gpt-6.3-astra": ((8.00, 40.00), 128000, 1_050_000),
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


def test_gemini_offers_gemini_4_and_keeps_its_default():
    from prometheus.router.model_router import OVERRIDE_PRESETS, PRESET_MODEL_CHOICES

    choices = PRESET_MODEL_CHOICES["gemini"]
    assert choices[0] == OVERRIDE_PRESETS["gemini"]["model"] == "gemini-3.5-flash-lite"
    assert {"gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen", "gemini-helium"} <= set(choices)


def test_gemini_4_gets_its_whole_window_when_the_cloud_default_is_raised():
    from prometheus.context.budget import resolve_effective_limit

    ctx = {"cloud_default_limit": 2_000_000}
    assert resolve_effective_limit(ctx, model="gemini-4-neon", local_model="/m/x.gguf") == (1_048_576, "known")


def test_setup_shows_gemini_3_8_flash_at_its_2027_price():
    from prometheus.setup_wizard import CLOUD_PROVIDER_MODELS

    [price] = [p for m, _d, p in CLOUD_PROVIDER_MODELS["gemini"] if m == "gemini-3.8-flash"]
    assert price == "$1.50/$7.50 per 1M tokens"


def test_glm_5_4_is_offered_second_and_on_the_coding_plan_and_the_default_stays():
    from prometheus.providers.plans import plans_for
    from prometheus.router.model_router import OVERRIDE_PRESETS, PRESET_MODEL_CHOICES
    from prometheus.setup_wizard import CLOUD_PROVIDER_MODELS

    assert PRESET_MODEL_CHOICES["glm"][:2] == ("glm-5.3", "glm-5.4")
    assert OVERRIDE_PRESETS["glm"]["model"] == "glm-5.3"
    [coding] = [p for p in plans_for("glm") if p.id == "coding-plan"]
    # "All plans support GLM-5.4, GLM-5.3 and GLM-5.3-Flash"; the first is the plan's default.
    assert coding.models == ("glm-5.3", "glm-5.4", "glm-5.3-flash")
    assert [m for m, _d, _p in CLOUD_PROVIDER_MODELS["glm"]][:2] == ["glm-5.3", "glm-5.4"]


GPT_6 = ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra")


@pytest.mark.parametrize("model", GPT_6)
def test_gpt_6_is_priced_but_never_offered_or_a_default(model):
    """None has had a real tool-call test over Chat Completions, which is the owner's condition for offering one."""
    from prometheus.cli.init import _CLOUD_FAST_PROVIDERS
    from prometheus.providers.registry import CLOUD_DEFAULTS
    from prometheus.router.model_router import OVERRIDE_PRESETS, PRESET_MODEL_CHOICES
    from prometheus.setup_wizard import CLOUD_PROVIDER_MODELS

    assert all(model not in choices for choices in PRESET_MODEL_CHOICES.values())
    assert model not in {p["model"] for p in OVERRIDE_PRESETS.values()}
    assert model not in {d.get("model") for d in CLOUD_DEFAULTS.values()}
    assert model not in {m for _e, m, _l in _CLOUD_FAST_PROVIDERS.values()}
    assert model not in {m for rows in CLOUD_PROVIDER_MODELS.values() for m, _d, _p in rows}


@pytest.mark.parametrize("model", GPT_6)
def test_gpt_6_costs_2x_input_and_1_5x_output_past_272k(model):
    from prometheus.telemetry.cost import price_for

    inp, out = price_for(model)
    assert price_for(model, prompt_tokens=272_000) == (inp, out)
    assert price_for(model, prompt_tokens=272_001) == pytest.approx((inp * 2, out * 1.5))


def test_gpt_5_nano_is_still_offered_after_its_shutdown():
    """Taking it off the list would delete every session's saved choice of it at the next restart."""
    from prometheus.router.model_router import PRESET_MODEL_CHOICES

    assert "gpt-5-nano" in PRESET_MODEL_CHOICES["gpt"]
