"""A reply on a vLLM, LM Studio or TensorFold server gets the room its window allows.

A model MODEL_OUTPUT_LIMITS does not list got max_tokens 4096 there whatever the
server's window: on a vLLM server with a 131072 window, a write_file call for a
whole HTML page was cut at 4096 and lost; allowed 16384, the same request
finished at 7129 tokens. Pinned here:

1. 16384 when the server REPORTED its window, never more than a quarter of it;
   4096 without a report; everything else (llama.cpp, Ollama, cloud, operator
   settings) as it was.
2. The compactor's projected-overflow rule (#773) plans with the same number as
   before, so nothing is summarised sooner.
3. A request asks for less when its prompt leaves less, and never for less than
   before: vLLM can refuse a request whose prompt and max_tokens pass its window.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from prometheus.context.budget import TokenBudget
from prometheus.context.compactor import ContextCompactor, compaction_threshold
from prometheus.engine import agent_loop
from prometheus.engine.agent_loop import LoopContext, _output_cap, run_loop
from prometheus.engine.messages import ConversationMessage
from prometheus.providers.openai_compat import OpenAICompatProvider
from prometheus.providers.output_caps import OutputCaps, reply_room
from prometheus.tools.base import ToolRegistry

SERVERS = ["vllm", "lm_studio", "tensorfold"]


def _at(name: str, route_max_tokens: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(provider_name=name, route_max_tokens=route_max_tokens)


def _resolve(name: str, window: int, *, reported: bool = True, config=None, model="local-27b", route=None):
    return OutputCaps.from_config(config or {}).resolve(
        model, provider=_at(name, route), default=4096,
        window=window, window_measured=True, window_reported=reported)


# ── which cap ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", SERVERS)
@pytest.mark.parametrize("window,cap", [
    (8192, 2048), (16384, 4096), (32768, 8192), (65536, 16384), (131072, 16384), (262144, 16384)])
def test_a_reported_window_allows_16384_up_to_a_quarter_of_it(name, window, cap):
    assert _resolve(name, window)[0] == cap


@pytest.mark.parametrize("name", SERVERS)
def test_without_a_reported_window_the_cap_stays_at_4096(name):
    """``window_measured`` alone is not a report: the loop sets it for any run with a local fallback."""
    assert _resolve(name, 131072, reported=False) == (4096, "default")
    assert _resolve(name, 0) == (4096, "default")


@pytest.mark.parametrize("name,expected", [
    ("llama_cpp", (4096, "local")), ("ollama", (4096, "default")), ("qwen", (4096, "default")),
    ("openai", (4096, "default")), ("anthropic", (4096, "default")), ("openai_compatible", (4096, "default"))])
def test_every_other_backend_keeps_its_cap(name, expected):
    assert _resolve(name, 131072) == expected


def test_what_an_operator_set_still_wins():
    config = {"context": {"model_overrides": {"local-27b": {"max_output_tokens": 6000}}}}
    assert _resolve("vllm", 131072, config=config) == (6000, "model_override")
    assert _resolve("vllm", 131072, route=5000) == (5000, "route")
    assert _resolve("vllm", 131072, model="deepseek-flash")[1].startswith("table")


# ── in the loop, with the real compactor ─────────────────────────────────────

class _Summarizer:
    async def stream_message(self, request):  # noqa: ANN001
        raise AssertionError("nothing here is long enough to summarise")
        yield


def _compactor(window: int | None, *, config_limit: int = 131072) -> ContextCompactor:
    return ContextCompactor.from_config(
        {"compaction": {"enabled": True}, "context": {"effective_limit": config_limit}},
        provider=_Summarizer(), model="local-27b", detected_limit=window)


def _context(window: int | None, *, name: str = "vllm", **kw) -> LoopContext:
    provider = OpenAICompatProvider(base_url="http://127.0.0.1:9/v1", api_key="x", model="local-27b",
                                    provider_name=name)
    return LoopContext(provider=provider, model="local-27b", system_prompt=kw.pop("system_prompt", "You are a test."),
                       max_tokens=4096, tool_registry=ToolRegistry(), output_caps=OutputCaps(),
                       compactor=_compactor(window), **kw)


def _sent(monkeypatch, context: LoopContext) -> int:
    seen: list[dict] = []
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in (
        {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    )) + "data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **k: real(*a, **{**k, "transport": httpx.MockTransport(handler)}))

    async def drain() -> None:
        async for _ in run_loop(context, [ConversationMessage.from_user_text("hi")]):
            pass

    asyncio.run(drain())
    assert len(seen) == 1
    return seen[0]["max_tokens"]


@pytest.mark.parametrize("name", SERVERS)
def test_a_real_turn_sends_16384_on_a_131k_window(monkeypatch, name):
    assert _sent(monkeypatch, _context(131072, name=name)) == 16384


def test_a_configured_window_is_not_a_report(monkeypatch):
    assert _sent(monkeypatch, _context(None)) == 4096


def test_a_local_fallback_does_not_turn_a_configured_window_into_a_report():
    ctx = _context(None, fallback=SimpleNamespace(is_local_backend=True, model="other", provider=None))
    assert _output_cap(ctx, "local-27b") == 4096


@pytest.mark.parametrize("window", [32768, 65536, 131072])
def test_the_compactor_plans_with_the_number_it_had(window):
    """The line (window - room - the largest recent result, at most 80%) does not move. Planned with the
    higher cap, a 32768 window would summarise at 22,576 tokens instead of 26,214: the 2026-10-16 fault."""
    ctx, result = _context(window), 2000
    planned, most = agent_loop._planned_output(ctx, "local-27b"), _output_cap(ctx, "local-27b")
    assert planned == 4096 < most
    line = compaction_threshold(window)
    assert window - planned - result >= line
    if window < 131072:
        assert window - most - result < line, "premise: planning with the higher cap would move the line"


def test_the_loop_hands_the_compactor_the_planned_room(monkeypatch):
    ctx, told = _context(131072), []
    apply = ctx.compactor.apply

    async def spy(messages, **kw):  # noqa: ANN001
        told.append(kw["max_tokens"])
        return await apply(messages, **kw)

    ctx.compactor.apply = spy
    assert _sent(monkeypatch, ctx) == 16384
    assert told == [4096]


@pytest.mark.parametrize("prompt_tokens,low,high", [
    (10_000, 16384, 16384),   # plenty left
    (92_000, 4097, 16383),    # some left: what is left, by the pessimistic count
    (103_000, 4096, 4096),    # next to nothing: never less than before
])
def test_a_long_prompt_lowers_what_the_request_asks_for(monkeypatch, prompt_tokens, low, high):
    sent = _sent(monkeypatch, _context(131072, system_prompt="x" * (prompt_tokens * 4)))
    assert low <= sent <= high
    if sent > 4096:
        assert sent + prompt_tokens * 1.3 <= 131072, "still fits when the estimate is 30% short"


@pytest.mark.parametrize("reported,sent", [(None, 16384), (1450, 13_000)])
def test_what_the_session_measured_counts_when_it_is_worse(monkeypatch, reported, sent):
    ctx = _context(65536, system_prompt="x" * (36_000 * 4))
    if reported:
        ctx.compactor.observe_prompt_tokens(session_id="", model="local-27b", estimated=1000, reported=reported)
    assert _sent(monkeypatch, ctx) == pytest.approx(sent, abs=400)


# ── a server that refuses prompt + max_tokens over its window ────────────────

def _serve(monkeypatch, window: int | None, prompt: int, *, status: int = 400) -> list[int]:
    """A server whose own count of the prompt is *prompt*; returns the max_tokens it was asked for."""
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked = json.loads(request.content)["max_tokens"]
        seen.append(asked)
        if window is None or prompt + asked > window:
            return httpx.Response(status, json={"error": {"message": "max_tokens is too large", "type": "x"}})
        body = ('data: {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}\n\n'
                "data: [DONE]\n\n")
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **k: real(*a, **{**k, "transport": httpx.MockTransport(handler)}))
    return seen


def _run(context: LoopContext) -> str:
    async def drain() -> str:
        text = ""
        async for event, _ in run_loop(context, [ConversationMessage.from_user_text("hi")]):
            text = getattr(getattr(event, "message", None), "text", "") or text
        return text

    return asyncio.run(drain())


@pytest.mark.parametrize("window,prompt,first", [(32768, 26_000, 8192), (65536, 52_000, 16384),
                                                 (131072, 118_000, 16384)])
def test_a_prompt_denser_than_the_estimate_is_still_served(monkeypatch, window, prompt, first):
    """2.4 characters a token: the estimate is far short, the higher cap does not fit, the old one does."""
    seen = _serve(monkeypatch, window, prompt)
    assert _run(_context(window, system_prompt="x" * int(prompt * 2.4))) == "ok"
    assert seen[0] > 4096 and seen[1:] == [4096], (first, seen)


def test_a_refusal_for_another_reason_is_asked_once_more_and_then_raised(monkeypatch):
    seen = _serve(monkeypatch, None, 0)
    with pytest.raises(httpx.HTTPStatusError):
        _run(_context(131072))
    assert seen == [16384, 4096]


def test_a_round_that_already_sent_text_is_not_asked_again():
    """A second request would answer over what the person has already read."""
    started, asked = [], []

    async def round_():
        started.append(1)
        yield "text"
        request = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
        raise httpx.HTTPStatusError("400", request=request, response=httpx.Response(400, request=request))

    async def drain() -> None:
        async for _ in agent_loop._smaller_reply_if_refused(round_, lambda: asked.append(1) or True):
            pass

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(drain())
    assert (started, asked) == ([1], [])


@pytest.mark.parametrize("window,status", [(None, 400), (131072, 401)])
def test_no_second_request_without_the_higher_cap_or_for_another_status(monkeypatch, window, status):
    seen = _serve(monkeypatch, None, 0, status=status)
    with pytest.raises(httpx.HTTPStatusError):
        _run(_context(window))
    assert len(seen) == 1


# ── what /context reports ────────────────────────────────────────────────────

@pytest.mark.parametrize("provider,room", [("vllm", 16384), ("lm_studio", 16384), ("llama_cpp", 4096),
                                           ("ollama", 4096), (None, 4096)])
def test_the_reported_reply_room_follows_the_primarys_provider(provider, room):
    config = {"model": {"provider": provider}} if provider else {}
    assert reply_room(config, "m", local=True, window=131072, window_measured=True)[0] == room
    budget = TokenBudget.from_loaded_config(config, model="m", local_model="m", detected_limit=131072)
    assert budget.reserved_output == room
    unreported = TokenBudget.from_loaded_config(
        {**config, "context": {"effective_limit": 131072}}, model="m", local_model="m")
    assert unreported.reserved_output == 4096
