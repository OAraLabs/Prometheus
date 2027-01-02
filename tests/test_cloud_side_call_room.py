"""A cloud model that thinks on every call gets room to think in its side calls: titles, summaries and memory.

A cloud service is sent no field to turn thinking off, so a model there that always thinks spends a side call's small
limit (a title asks for 24 tokens) before its first word, and the chat has no title. Those side calls get
``thinking.ROOM_TO_THINK`` more reply tokens, as #1151 gives a local model that thinks anyway. Nothing else in the
request changes, and nothing changes for a chat turn or for a model that does not think.
"""
from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from prometheus.context.compression import ContextCompressor
from prometheus.engine.messages import ConversationMessage
from prometheus.engine.session_titles import generate_title
from prometheus.memory.extractor import MemoryExtractor
from prometheus.memory.lcm_summarize import LCMSummarizer
from prometheus.providers import thinking as th
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest
from prometheus.providers.openai_compat import OpenAICompatProvider
from prometheus.providers.registry import _OPENAI_COMPAT_PROVIDERS

ROOM = th.ROOM_TO_THINK
#: What a thinking reply spends before its first word, in the stand-in's count.
THINKING_COSTS = 400
#: Fields that would ask a cloud model to think less, or change how it samples. None is ever sent.
NEVER_SENT = {"chat_template_kwargs", "reasoning_effort", "thinking", "enable_thinking", "temperature", "top_p"}


class Cloud:
    """A cloud service whose thinking models think before every answer, out of the same reply limit.

    *shows*: the thinking comes back as ``reasoning_content`` (Moonshot, Z.ai, Qwen); otherwise it is spent and not
    shown (Gemini's OpenAI layer, OpenAI).
    """

    def __init__(self, thinkers: set[str], *, shows: bool = True) -> None:
        self.thinkers, self.shows = thinkers, shows
        self.asked: list[dict[str, Any]] = []
        cloud = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                cloud.asked.append(body)
                delta: dict[str, Any] = {"content": "A short answer"}
                finish = "stop"
                if body["model"] in cloud.thinkers:
                    fits = body["max_tokens"] > THINKING_COSTS
                    delta = {"content": "A short answer" if fits else ""}
                    finish = "stop" if fits else "length"
                    if cloud.shows:
                        delta["reasoning_content"] = "Let me think about what to say."
                chunk = {"model": body["model"], "choices": [{"delta": delta, "finish_reason": finish}]}
                raw = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(autouse=True)
def _nothing_learned() -> Iterator[None]:
    th._cloud_thinks.clear()
    yield
    th._cloud_thinks.clear()


@pytest.fixture
def cloud() -> Iterator[Cloud]:
    c = Cloud({"kimi-k3.2-flash", "k3.1-pro", "gemini-3.8-flash", "glm-5.4", "qwen4-max", "gpt-6.2-sol",
               "deepseek-thinker", "other-thinker"})
    yield c
    c.close()


def provider(cloud: Cloud, name: str, model: str) -> OpenAICompatProvider:
    return OpenAICompatProvider(base_url=cloud.url, api_key="test", model=model, provider_name=name)


def side_call(model: str, max_tokens: int = 24, **kw: Any) -> ApiMessageRequest:
    return ApiMessageRequest(model=model, messages=[ConversationMessage.from_user_text("Name this chat.")],
                             max_tokens=max_tokens, suppress_tools=True, tool_choice="none", side_call=True, **kw)


async def reply(p: OpenAICompatProvider, request: ApiMessageRequest) -> ApiMessageCompleteEvent:
    return [e async for e in p.stream_message(request)][-1]


class _Store:
    """The memory store the extractor is built with; the call under test never touches it."""


async def title(p: OpenAICompatProvider, model: str) -> str | None:
    return await generate_title(p, model, "Help me plan a garden.", "Start with the sunniest corner.")


async def summary(p: OpenAICompatProvider, model: str) -> str | None:
    return await ContextCompressor._call_summarize(p, "user: hello\nassistant: hi there")


async def lcm_summary(p: OpenAICompatProvider, model: str) -> str | None:
    return await LCMSummarizer(p, model=model, max_retries=0)._call_model("Summarize: hello, hi there.")


async def memory(p: OpenAICompatProvider, model: str) -> str | None:
    return await MemoryExtractor(_Store(), p, model=model)._call_model("Which facts are in: I like tea.")  # type: ignore[arg-type]


SIDE_CALLS = {"title": (title, 24), "summary": (summary, 300), "memory summary": (lcm_summary, 1024),
              "memory": (memory, 2048)}


# ── titles, summaries and memory ─────────────────────────────────────────────


@pytest.mark.parametrize("kind", sorted(SIDE_CALLS))
async def test_a_side_call_to_a_model_that_always_thinks_gets_its_answer(cloud: Cloud, kind: str) -> None:
    call, asks = SIDE_CALLS[kind]
    # ``in``: the compressor's summary reads each streamed piece and then the whole message, on main too.
    assert "A short answer" in (await call(provider(cloud, "kimi", "kimi-k3.2-flash"), "kimi-k3.2-flash") or "")
    assert cloud.asked[-1]["max_tokens"] == asks + ROOM


async def test_without_the_room_the_title_is_lost(cloud: Cloud, monkeypatch: pytest.MonkeyPatch) -> None:
    """What the stand-in shows is what was wrong: 24 tokens are spent on thinking, and the chat has no title."""
    monkeypatch.setattr(th, "CLOUD_THINKERS", {})
    assert await title(provider(cloud, "kimi", "kimi-k3.2-flash"), "kimi-k3.2-flash") is None
    assert cloud.asked[-1]["max_tokens"] == 24


# ── which models ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("name", "model"), [
    ("kimi", "kimi-k3.2-flash"), ("kimi", "kimi-k3.1-pro"),                            # Moonshot
    ("kimi", "k3.2-flash"), ("kimi", "k3.1-pro"), ("kimi", "k3.1-pro-highspeed"),      # Kimi Code
    ("kimi", "k3"), ("kimi", "k3-256k"),
    ("gemini", "gemini-3.8-flash"), ("gemini", "gemini-3.5-flash-lite"), ("gemini", "gemini-4-carbon"),
    ("gemini", "gemini-4-hydrogen"), ("gemini", "gemini-helium"), ("gemini", "gemini-2.5-pro"),
    ("glm", "glm-5.4"), ("qwen", "qwen4-max"), ("openai", "gpt-6.2-sol"),
])
async def test_each_model_its_maker_says_always_thinks_gets_room(cloud: Cloud, name: str, model: str) -> None:
    await reply(provider(cloud, name, model), side_call(model))
    assert cloud.asked[-1]["max_tokens"] == 24 + ROOM


@pytest.mark.parametrize(("name", "model"), [
    ("kimi", "kimi-k2.6"), ("kimi", "kimi-for-coding"), ("gemini", "gemini-2.5-flash"), ("glm", "glm-5.3"),
    ("qwen", "qwen3.8-max"), ("openai", "gpt-5.6-luna"), ("openai", "gpt-6-luna"), ("xai", "grok-4.7"),
    ("deepseek", "deepseek-flash"), ("mimo", "mimo-v2.6-pro"), ("openrouter", "anthropic/claude-sonnet-5"),
    ("glm", "k3.2-flash"),  # a Kimi name on another service
])
async def test_a_model_not_known_to_think_is_sent_what_it_always_was(cloud: Cloud, name: str, model: str) -> None:
    await reply(provider(cloud, name, model), side_call(model))
    assert cloud.asked[-1]["max_tokens"] == 24


# ── what is sent ─────────────────────────────────────────────────────────────


async def test_only_the_reply_limit_changes(cloud: Cloud) -> None:
    await reply(provider(cloud, "kimi", "kimi-k2.6"), side_call("kimi-k2.6"))
    await reply(provider(cloud, "kimi", "kimi-k3.2-flash"), side_call("kimi-k3.2-flash"))
    plain, thinker = cloud.asked
    assert plain.keys() == thinker.keys()
    assert {k: v for k, v in thinker.items() if k not in ("model", "max_tokens")} == \
           {k: v for k, v in plain.items() if k not in ("model", "max_tokens")}
    assert not NEVER_SENT & thinker.keys()


async def test_a_chat_turn_is_unchanged(cloud: Cloud) -> None:
    p = provider(cloud, "kimi", "kimi-k3.2-flash")
    await reply(p, ApiMessageRequest(model="kimi-k3.2-flash", max_tokens=24,
                                     messages=[ConversationMessage.from_user_text("hello")]))
    assert cloud.asked[-1]["max_tokens"] == 24


@pytest.mark.parametrize("name", sorted(_OPENAI_COMPAT_PROVIDERS))
async def test_the_route_limit_is_where_the_room_is_added_when_a_side_call_sets_none(cloud: Cloud, name: str,
                                                                                      monkeypatch: pytest.MonkeyPatch,
                                                                                      ) -> None:
    monkeypatch.setitem(th.CLOUD_THINKERS, name, re.compile("m"))
    p = OpenAICompatProvider(base_url=cloud.url, api_key="test", model="m", provider_name=name, route_max_tokens=900)
    await reply(p, side_call("m", max_tokens=0))
    assert cloud.asked[-1]["max_tokens"] == 900 + ROOM


# ── learned from a reply ─────────────────────────────────────────────────────


async def test_a_model_whose_reply_thinks_gets_room_from_then_on(cloud: Cloud, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger="prometheus.providers.thinking")
    p = provider(cloud, "deepseek", "deepseek-thinker")
    assert not (await reply(p, side_call("deepseek-thinker"))).message.text
    assert (await reply(p, side_call("deepseek-thinker"))).message.text == "A short answer"
    assert [b["max_tokens"] for b in cloud.asked] == [24, 24 + ROOM]
    assert "deepseek-thinker thinks before it answers" in caplog.text


async def test_a_chat_turn_that_thinks_gives_the_next_title_room(cloud: Cloud) -> None:
    p = provider(cloud, "deepseek", "deepseek-thinker")
    await reply(p, ApiMessageRequest(model="deepseek-thinker", max_tokens=4096,
                                     messages=[ConversationMessage.from_user_text("hello")]))
    assert await title(p, "deepseek-thinker") == "A short answer"
    assert [b["max_tokens"] for b in cloud.asked] == [4096, 24 + ROOM]


async def test_what_is_learned_is_kept_to_that_model_on_that_service(cloud: Cloud) -> None:
    other = Cloud({"deepseek-thinker"})
    try:
        await reply(provider(cloud, "deepseek", "deepseek-thinker"), side_call("deepseek-thinker"))
        await reply(provider(cloud, "deepseek", "deepseek-flash"), side_call("deepseek-flash"))
        await reply(provider(other, "deepseek", "deepseek-thinker"), side_call("deepseek-thinker"))
        assert [b["max_tokens"] for b in cloud.asked + other.asked] == [24, 24, 24]
    finally:
        other.close()


async def test_a_reply_that_does_not_show_its_thinking_teaches_nothing() -> None:
    """Gemini's and OpenAI's thinking is spent and not shown, which is why they are named from their makers' pages."""
    hidden = Cloud({"other-thinker"}, shows=False)
    try:
        p = provider(hidden, "openrouter", "other-thinker")
        await reply(p, side_call("other-thinker"))
        await reply(p, side_call("other-thinker"))
        assert [b["max_tokens"] for b in hidden.asked] == [24, 24]
    finally:
        hidden.close()


async def test_a_local_server_learns_nothing_here(cloud: Cloud) -> None:
    """A local engine keeps #1151's own check; nothing it answers is kept as a cloud model's."""
    p = OpenAICompatProvider(base_url=cloud.url, api_key="test", model="other-thinker", provider_name="vllm")
    await reply(p, ApiMessageRequest(model="other-thinker", max_tokens=4096,
                                     messages=[ConversationMessage.from_user_text("hello")]))
    assert not th._cloud_thinks
