"""Four ways one server error used to spoil a chat, or a memory, for good (2026-12-31 engine audit, 3, 4, 13 and 14).

* an error inside a reply that had begun was skipped, so the reply just stopped, or looked empty;
* vLLM's "too long" was not recognised, so the chat was never shortened;
* an empty memory reply counted as "nothing to remember", and its messages were never read again;
* a small window learned from one refusal was kept until Prometheus was restarted.

The server messages are copied from recordings of the real servers.
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from prometheus.api.turn_errors import classify_turn_error
from prometheus.context.compactor import ContextCompactor
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.learning.llm_envelope import LLMCallEnvelope
from prometheus.memory.extractor import MemoryExtractor
from prometheus.memory.lcm_conversation_store import LCMConversationStore
from prometheus.memory.lcm_types import MessagePart
from prometheus.memory.store import MemoryStore
from prometheus.providers import retry
from prometheus.providers.backends import PRIMARY_NAME
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest, ApiTextDeltaEvent
from prometheus.providers.llama_cpp import LlamaCppProvider
from prometheus.providers.openai_compat import OpenAICompatProvider

# ── an error inside the reply ────────────────────────────────────────────────

SHUTTING_DOWN = {"error": {"code": 503, "message": "server is shutting down", "type": "unavailable_error"}}  # llama.cpp
UNLOADED = {"error": {"message": "Model is unloaded."}, "message": "Model is unloaded."}  # LM Studio
RESTARTING = {"error": {"message": "server restarting: retry shortly", "type": "server_error"}}  # TensorFold
TOO_LONG = {"error": {  # TensorFold, under status 200
    "message": "This server's maximum context length is 32768 tokens, but the rendered prompt has 31246 tokens and requests 4096 reply tokens, "
               "which exceeds the context window. Reduce the prompt to at most 28672 prompt tokens or request at most 1522 reply tokens",
    "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}

Wire = Callable[..., Any]


@pytest.fixture(params=["llama_cpp", "openai_compat"])
def wire(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Wire:
    """A client whose server answers 200 and sends *events*, one list per request."""
    real = httpx.AsyncClient

    def build(*replies: list[dict[str, Any]]) -> Any:
        left = list(replies)

        def answer(req: httpx.Request) -> httpx.Response:
            events = left.pop(0)
            text = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
            return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"}, request=req)

        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(answer)))
        provider = (LlamaCppProvider(base_url="http://127.0.0.1:1") if request.param == "llama_cpp" else
                    OpenAICompatProvider(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", provider_name="vllm"))
        provider.left = left
        return provider

    async def at_once(_: float) -> None:
        pass

    monkeypatch.setattr(retry.stream_with_retry, "__kwdefaults__", {**retry.stream_with_retry.__kwdefaults__, "sleep": at_once})
    return build


def words(text: str, **more: Any) -> dict[str, Any]:
    return {"model": "m", "choices": [{"delta": {"content": text}, "finish_reason": None}], **more}


REQUEST = ApiMessageRequest(model="m", messages=[ConversationMessage.from_user_text("hi")])


@pytest.mark.parametrize(("event", "status", "says"), [
    (SHUTTING_DOWN, 503, "server is shutting down"),
    (UNLOADED, 500, "Model is unloaded."),
    (RESTARTING, 500, "server restarting"),
    ({"error": "CUDA out of memory"}, 500, "CUDA out of memory"),
    ({"error": {"message": "Rate limit reached", "type": "rate_limit_exceeded", "code": None}}, 429, "Rate limit reached"),
    (TOO_LONG, 400, "maximum context length"),
])
async def test_an_error_after_the_first_words_ends_the_reply_and_is_told(wire: Wire, event: dict[str, Any], status: int, says: str) -> None:
    provider, seen = wire([words("The answer is"), event], [words("never asked for")]), []
    with pytest.raises(httpx.HTTPStatusError) as exc:
        async for e in provider.stream_message(REQUEST):
            seen.append(e)
    assert [e.text for e in seen] == ["The answer is"]  # what was said stays, and is not said twice
    assert len(provider.left) == 1
    told = classify_turn_error(exc.value)
    assert told["status"] == status and says in told["message"]


async def test_an_error_before_the_first_word_is_tried_again(wire: Wire) -> None:
    provider = wire([UNLOADED], [words("Hello.")])
    events = [e async for e in provider.stream_message(REQUEST)]
    assert events[-1].message.text == "Hello."


async def test_too_long_inside_a_stream_is_too_long_and_is_not_tried_again(wire: Wire) -> None:
    provider = wire([TOO_LONG], [words("never asked for")])
    with pytest.raises(httpx.HTTPStatusError) as exc:
        [e async for e in provider.stream_message(REQUEST)]
    told = classify_turn_error(exc.value)
    assert (told["kind"], told["window"], told["tokens_needed"]) == ("context_overflow", 32768, 31246)
    assert len(provider.left) == 1


async def test_an_empty_error_field_is_not_an_error(wire: Wire) -> None:
    events = [e async for e in wire([words("Hello.", error=None)]).stream_message(REQUEST)]
    assert events[-1].message.text == "Hello."


# ── vLLM's "too long" ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("message", "window", "needed"), [
    ("This model's maximum context length is 32768 tokens. However, your prompt contains at least 32769 input tokens, which exceeds this limit even "
     "without any output tokens. Please reduce the length of the input prompt. (parameter=input_tokens, value=32769)", 32768, 32769),
    ("This model's maximum context length is 6000 tokens. However, you requested 0 output tokens and your prompt contains at least 7633 input tokens, "
     "for a total of at least 7633 tokens.", 6000, 7633),
])
def test_vllm_says_too_long_in_words_only(message: str, window: int, needed: int) -> None:
    request = httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
    body = {"error": {"message": message, "type": "BadRequestError", "param": "input_tokens", "code": 400}}
    told = classify_turn_error(httpx.HTTPStatusError("400", request=request, response=httpx.Response(400, json=body, request=request)))
    assert (told["kind"], told["window"], told["tokens_needed"]) == ("context_overflow", window, needed)


# ── an empty memory reply ────────────────────────────────────────────────────


class Model:
    """Answers with what it is told to."""

    def __init__(self) -> None:
        self.says, self.stop, self.tokens, self.asked = "", "stop", 1, 0

    async def stream_message(self, request: ApiMessageRequest) -> AsyncIterator[Any]:
        self.asked += 1
        if self.says:
            yield ApiTextDeltaEvent(text=self.says)
        yield ApiMessageCompleteEvent(message=ConversationMessage(role="assistant", content=[TextBlock(text=self.says)]),
                                      usage=UsageSnapshot(input_tokens=1, output_tokens=self.tokens), stop_reason=self.stop)


FACT = '[{"entity_type": "person", "entity_name": "Ada", "fact": "Ada plays the cello on Fridays", "confidence": 0.9}]'


@pytest.mark.parametrize(("stop", "tokens", "kept"), [("length", 2048, True), ("stop", 2048, True), ("stop", 3, False)])
async def test_messages_are_read_again_when_the_reply_ran_out_before_its_first_word(tmp_path: Any, stop: str, tokens: int, kept: bool) -> None:
    chat, model = LCMConversationStore(tmp_path / "lcm.db"), Model()
    memories = MemoryStore(db_path=tmp_path / "memory.db")
    extractor = MemoryExtractor(memories, model, model="m", lcm_conversation_store=chat)
    chat.insert_message(MessagePart(role="user", content="My friend Ada plays the cello on Fridays.", session_id="chat"))
    model.stop, model.tokens = stop, tokens
    await extractor.run_once()
    model.says, model.stop, model.tokens = FACT, "stop", 40
    saved, _ = await extractor.run_once()
    assert (saved, model.asked) == ((1, 2) if kept else (0, 1))


async def test_other_side_calls_still_get_their_empty_reply() -> None:
    model = Model()
    model.stop = "length"
    assert await LLMCallEnvelope("titles", telemetry=None).call(provider=model, model="m", prompt="p") == ""


# ── the learned window ───────────────────────────────────────────────────────

BIG, SMALL = 131_072, 6_144


class Server:
    """One of the owner's servers: what it publishes, and how often it was asked."""

    def __init__(self, publishes: int | None) -> None:
        self.publishes, self.up, self.asked = publishes, True, 0

    def status(self, name: str) -> Any:
        """What the last answer said; None for a server this is not."""
        return SimpleNamespace(provider="vllm", ok=self.up, model="m", n_ctx=self.publishes) if name == PRIMARY_NAME else None

    async def probe(self, name: str, *, force: bool) -> Any:
        assert (name, force) == (PRIMARY_NAME, True)
        self.asked += 1
        return self.status(name)


def compactor(server: Server) -> ContextCompactor:
    return ContextCompactor(provider=Model(), model="m", effective_limit=BIG, detected_limit=BIG, servers=server)


def chat(tokens: int) -> list[ConversationMessage]:
    return [ConversationMessage.from_user_text("word " * (tokens * 4 // 5))]


async def test_a_window_that_grew_back_is_believed() -> None:
    server = Server(SMALL)
    c = compactor(server)
    c.learn_window("m", SMALL)
    await c.apply(chat(7_000), model="m")
    assert c.limit_for("m") == SMALL
    server.publishes = BIG
    assert await c.apply(messages := chat(7_000), model="m") is messages  # not shortened any more
    assert c.limit_for("m") == BIG


async def test_it_is_believed_no_further_than_it_says() -> None:
    server = Server(SMALL)
    c = compactor(server)
    c.learn_window("m", SMALL)
    await c.apply(chat(7_000), model="m")
    server.publishes = 32_768
    await c.apply(chat(7_000), model="m")
    assert c.limit_for("m") == 32_768


async def test_a_server_that_publishes_more_than_it_serves_is_not_believed() -> None:
    server = Server(BIG)
    c = compactor(server)
    c.learn_window("m", SMALL)
    for _ in range(3):
        await c.apply(chat(7_000), model="m")
    assert (c.limit_for("m"), server.asked) == (SMALL, 1)


@pytest.mark.parametrize("publishes", [None, SMALL])
async def test_a_server_that_says_nothing_new_changes_nothing(publishes: int | None) -> None:
    server = Server(publishes)
    c = compactor(server)
    c.learn_window("m", SMALL)
    for _ in range(3):
        await c.apply(chat(7_000), model="m")
    assert c.limit_for("m") == SMALL


async def test_a_server_that_is_away_is_asked_again_later() -> None:
    server = Server(SMALL)
    c = compactor(server)
    c.learn_window("m", SMALL)
    await c.apply(chat(7_000), model="m")
    server.up, server.publishes = False, BIG
    await c.apply(chat(7_000), model="m")
    assert c.limit_for("m") == SMALL
    server.up = True
    await c.apply(chat(7_000), model="m")
    assert c.limit_for("m") == BIG


async def test_nobody_is_asked_without_a_reason() -> None:
    server = Server(BIG)
    c = compactor(server)
    await c.apply(chat(200_000), model="m")  # too big, but no window was learned
    c.learn_window("a-cloud-model", 20_000)
    await c.apply(chat(30_000), model="a-cloud-model")
    c.learn_window("m", SMALL)
    await c.apply(chat(100), model="m", max_tokens=100)  # fits the small window
    assert server.asked == 0
