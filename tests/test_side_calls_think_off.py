"""Titles, summaries, memory and other side calls ask the model not to think first, on every local server kind.

A thinking model spends a side call's small answer limit before its first word, so chats had no titles and memories
were lost. Nobody else's request may change: not a chat's, not llama.cpp's or Ollama's, not a cloud's. (A cloud model
that thinks on every call gets a bigger reply limit in its side calls and nothing else: test_cloud_side_call_room.py.)
"""
from __future__ import annotations

import ast
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from prometheus.engine.messages import ConversationMessage
from prometheus.evals.judge import PrometheusJudge
from prometheus.learning.llm_envelope import LLMCallEnvelope
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest
from prometheus.providers.llama_cpp import LlamaCppProvider
from prometheus.providers.openai_compat import OpenAICompatProvider
from prometheus.providers.registry import _LOCAL_OPENAI_COMPAT_PROVIDERS, _OPENAI_COMPAT_PROVIDERS, ProviderRegistry

SRC = Path(__file__).resolve().parents[1] / "src" / "prometheus"
OFF = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
TEMPLATE, EFFORT = "chat_template_kwargs", "reasoning_effort"


class Box:
    """A server that keeps every request, and refuses what it is told to."""

    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []
        self.refuses: set[str] = set()
        self.obeys = {TEMPLATE, EFFORT}
        self.owner = "vllm"
        self.says = lambda field: f"Unrecognized request argument supplied: {field}"
        self.status = 400
        self.always: tuple[int, str] | None = None
        box = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def send(self, status: int, body: bytes, kind: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self.send(200, json.dumps({"data": [{"id": "m", "owned_by": box.owner}]}).encode())

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                box.asked.append(body)
                if box.always:
                    return self.send(box.always[0], json.dumps({"error": {"message": box.always[1]}}).encode())
                if bad := [f for f in (TEMPLATE, EFFORT) if f in body and f in box.refuses]:
                    return self.send(box.status, json.dumps({"error": {"message": box.says(bad[0])}}).encode())
                off = (TEMPLATE in body and TEMPLATE in box.obeys) or (EFFORT in body and EFFORT in box.obeys)
                message = {"content": '{"score": 1.0, "reasoning": "fine"}'} if off else {"content": "", "reasoning": "Let me think"}
                if not body.get("stream"):
                    return self.send(200, json.dumps({"choices": [{"message": message}]}).encode())
                chunk = {"model": "m", "choices": [{"delta": message, "finish_reason": "stop"}]}
                self.send(200, f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(), "text/event-stream")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def fields(self) -> list[tuple[str, ...]]:
        """Which of the two fields each request carried, in order."""
        return [tuple(f for f in (TEMPLATE, EFFORT) if f in body) for body in self.asked]


@pytest.fixture
def box() -> Iterator[Box]:
    b = Box()
    yield b
    b.server.shutdown()
    b.server.server_close()


def request(**kw: Any) -> ApiMessageRequest:
    return ApiMessageRequest(model="m", messages=[ConversationMessage.from_user_text("Name this chat.")], max_tokens=24,
                             suppress_tools=True, tool_choice="none", **kw)


def client(box: Box, name: str = "vllm") -> OpenAICompatProvider:
    return OpenAICompatProvider(base_url=f"{box.url}/v1", api_key="test", model="m", provider_name=name)


async def ask(provider: Any, **kw: Any) -> ApiMessageCompleteEvent:
    return [e async for e in provider.stream_message(request(**kw))][-1]


# ── what is sent ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", sorted(_LOCAL_OPENAI_COMPAT_PROVIDERS))
async def test_a_side_call_asks_in_both_ways_and_a_chat_is_unchanged(
    box: Box, name: str, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="prometheus.providers.thinking")
    provider = ProviderRegistry.create({"provider": name, "base_url": f"{box.url}/v1", "model": "m"})
    side = await ask(provider, side_call=True)
    chat = await ask(provider)
    assert side.message.text and not chat.message.text
    assert (side.thinking_asked, chat.thinking_asked) == (False, None)
    assert box.asked[0] == box.asked[1] | OFF
    assert not OFF.keys() & box.asked[1].keys()
    assert not caplog.records, "nothing was refused"


@pytest.mark.parametrize("name", sorted(_OPENAI_COMPAT_PROVIDERS))
async def test_a_cloud_request_does_not_change(box: Box, name: str) -> None:
    provider = client(box, name)
    await ask(provider, side_call=True)
    await ask(provider)
    assert box.asked[0] == box.asked[1]
    assert not OFF.keys() & box.asked[0].keys()


@pytest.mark.parametrize("config", [{}, {"suppress_thinking": True}, {"suppress_thinking": False}])
@pytest.mark.parametrize("call", [{}, {"suppress_thinking": True}, {"suppress_thinking": False}])
async def test_a_llama_cpp_request_does_not_change(box: Box, config: dict[str, bool], call: dict[str, bool]) -> None:
    provider = LlamaCppProvider(base_url=box.url, **config)
    await ask(provider, **call)
    await ask(provider, side_call=True, **call)
    assert box.asked[0] == box.asked[1]
    assert EFFORT not in box.asked[0]


# ── a server that refuses a field ────────────────────────────────────────────


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize(("refuses", "tries"), [
    ({EFFORT}, [(TEMPLATE, EFFORT), (TEMPLATE,)]),
    ({TEMPLATE}, [(TEMPLATE, EFFORT), (TEMPLATE,), (EFFORT,)]),
    ({TEMPLATE, EFFORT}, [(TEMPLATE, EFFORT), (TEMPLATE,), (EFFORT,), ()]),
])
async def test_only_the_refused_field_is_dropped(box: Box, refuses: set[str], tries: list[tuple[str, ...]], status: int) -> None:
    box.refuses, box.status = refuses, status
    provider = client(box)
    first = await ask(provider, side_call=True)
    assert box.fields() == tries
    assert bool(first.message.text) == (len(refuses) == 1)  # thinking stays off while one field is left
    assert first.thinking_asked is (False if len(refuses) == 1 else None)

    await ask(provider, side_call=True)
    assert box.fields() == [*tries, tries[-1]]  # right the first time from now on


async def test_it_is_said_when_nothing_can_turn_thinking_off(box: Box, caplog: pytest.LogCaptureFixture) -> None:
    box.refuses = {TEMPLATE, EFFORT}
    provider = client(box)
    for _ in range(3):
        await ask(provider, side_call=True)
    assert len([r for r in caplog.records if "refuses every field" in r.getMessage()]) == 1


async def test_what_one_model_refuses_is_not_held_against_another(box: Box) -> None:
    box.refuses = {EFFORT}
    provider = client(box)
    await ask(provider, side_call=True)
    box.refuses, box.asked = set(), []
    await anext(aiter(provider.stream_message(ApiMessageRequest(model="other", messages=request().messages, side_call=True))))
    assert box.fields() == [(TEMPLATE, EFFORT)]


async def test_a_refusal_that_says_nothing_is_worked_around_but_not_kept(box: Box) -> None:
    """It may have been about something else. Keeping it would leave thinking on for good, with nobody told."""
    box.refuses, box.says = {EFFORT}, lambda field: "Bad Request"
    provider = client(box)
    assert (await ask(provider, side_call=True)).message.text
    box.refuses, box.asked = set(), []
    await ask(provider, side_call=True)
    assert box.fields() == [(TEMPLATE, EFFORT)]


@pytest.mark.parametrize(("status", "message"), [
    (400, "This model's maximum context length is 8192 tokens. However, your prompt contains at least 9000 input tokens"),
    (400, "Failed to load model \"m\". Error: insufficient system resources"),
    (400, "m is not a multimodal model"),
    (404, "The model `m` does not exist."),
    (401, "Unrecognized request argument supplied: reasoning_effort"),
])
async def test_another_error_is_passed_on_at_once(box: Box, status: int, message: str) -> None:
    box.always = (status, message)
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await ask(client(box), side_call=True)
    assert exc.value.response.status_code == status
    assert len(box.asked) == 1


async def test_the_last_refusal_is_the_one_reported(box: Box) -> None:
    box.always = (400, "Unknown field: messages")
    with pytest.raises(httpx.HTTPStatusError):
        await ask(client(box), side_call=True)
    assert box.fields()[-1] == ()  # the same request as before this existed


# ── who asks ─────────────────────────────────────────────────────────────────

#: Requests that are not side calls: a turn somebody waits on, and three that are long and there to think.
THINKS_AS_SET = {"engine/agent_loop.py", "symbiote/scout.py", "symbiote/harvest.py"}


def test_every_request_says_what_it_is() -> None:
    """A new caller has to choose: mark the call, or add the file above with the reason."""
    unmarked = set()
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        if rel.startswith("providers/") or "ApiMessageRequest(" not in (text := path.read_text(encoding="utf-8")):
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ApiMessageRequest":
                if "side_call" not in {k.arg for k in node.keywords}:
                    unmarked.add(rel)
    assert unmarked == THINKS_AS_SET


class Rows:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record_run(self, **kw: Any) -> str:
        self.rows.append(kw)
        return "row"

    def record_silent_failure(self, **kw: Any) -> None:
        raise AssertionError(kw)


async def test_the_shared_helper_marks_its_calls_unless_told_otherwise(box: Box) -> None:
    envelope = LLMCallEnvelope("memory", telemetry=None)
    await envelope.call(provider=client(box), model="m", prompt="p")
    await envelope.call(provider=client(box), model="m", prompt="p", side_call=False)  # the escalation teacher
    assert box.fields() == [(TEMPLATE, EFFORT), ()]


@pytest.mark.parametrize(("refuses", "recorded"), [(set(), False), ({TEMPLATE, EFFORT}, None)])
async def test_the_usage_row_holds_what_was_sent(box: Box, refuses: set[str], recorded: bool | None) -> None:
    box.refuses = refuses
    envelope, seen = LLMCallEnvelope("titles", telemetry=None), []
    envelope._record_usage_row = lambda **kw: seen.append(kw)  # type: ignore[method-assign, assignment, return-value]
    async for _ in envelope.stream(provider=client(box), request=request(side_call=True), operation="title"):
        pass
    assert [row["thinking"] for row in seen] == [recorded]


# ── GEPA's judge, which has its own client ───────────────────────────────────


async def grade(judge: PrometheusJudge) -> float | None:
    return (await judge.evaluate("task", "output", "expected")).score


async def test_the_judge_asks_in_the_other_way_when_the_first_is_ignored(box: Box) -> None:
    box.obeys, box.owner = {EFFORT}, "organization_owner"  # LM Studio
    judge = PrometheusJudge(base_url=box.url, model="m")
    assert await grade(judge) == await grade(judge) == 1.0
    assert box.fields() == [(TEMPLATE,), (TEMPLATE, EFFORT), (TEMPLATE, EFFORT)]


@pytest.mark.parametrize("obeys", [{TEMPLATE}, set()])
async def test_the_judge_sends_llama_cpp_what_it_always_did(box: Box, obeys: set[str]) -> None:
    box.obeys, box.owner = obeys, "llamacpp"
    await grade(PrometheusJudge(base_url=box.url, model="m"))
    assert set(box.fields()) == {(TEMPLATE,)}


async def test_the_judge_sends_a_public_address_what_it_always_did(box: Box, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("prometheus.providers.locality.is_home_address", lambda _url: False)
    box.obeys = {EFFORT}
    await grade(PrometheusJudge(base_url=box.url, model="m"))
    assert box.asked and not any(EFFORT in body for body in box.asked)


async def test_the_judge_works_on_a_server_that_refuses_its_field(box: Box) -> None:
    box.refuses = {TEMPLATE}
    judge = PrometheusJudge(base_url=box.url, model="m")
    assert await grade(judge) == await grade(judge) == 1.0
    assert box.fields() == [(TEMPLATE,), (EFFORT,), (EFFORT,)]
