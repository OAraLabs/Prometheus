"""A tool call the output limit cut never passes for a finished turn.

A call can be cut in several shapes, and at tiers ``light`` and ``full`` alike
most of them ended the turn normally. Worse, two of them ran: a call in Qwen's
XML whose closing tags were missing, and a call whose JSON the server had closed
itself (vLLM completes it in the stream's last chunk), each wrote half a file.
Now a cut call is not run, the model is told, and when nothing makes it good the
turn's last message says so and carries ``stop_reason="output_limit"``.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel

from prometheus.adapter import ModelAdapter, enforcer
from prometheus.engine.agent_loop import LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage, ToolResultBlock
from prometheus.engine.stream_events import AssistantTextDelta, AssistantTurnComplete
from prometheus.providers.openai_compat import OpenAICompatProvider
from prometheus.providers.output_caps import OutputCaps
from prometheus.tools.base import BaseTool, ToolRegistry, ToolResult

LIMIT = 4096


class _Page(BaseModel):
    path: str = ""
    content: str = ""


class _Tool(BaseTool):
    description = "a tool"
    input_model = _Page

    def __init__(self, name: str, read_only: bool) -> None:
        self.name, self._read_only, self.ran = name, read_only, []

    async def execute(self, arguments, context):  # noqa: ANN001
        self.ran.append(arguments.content)
        return ToolResult(output="ok")

    def is_read_only(self, arguments):  # noqa: ANN001
        return self._read_only


def _reply(*deltas: dict, finish: str = "stop", tokens: int = 9, last: dict | None = None) -> str:
    chunks = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    chunks.append({"choices": [{"index": 0, "delta": last or {}, "finish_reason": finish}]})
    chunks.append({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": tokens}})
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def _text(text: str) -> dict:
    return {"content": text}


def _call(arguments: str, name: str = "write_file", index: int = 0) -> dict:
    return {"tool_calls": [{"index": index, "id": f"call_{name}_{index}", "type": "function",
                            "function": {"name": name, "arguments": arguments}}]}


def _more(arguments: str) -> dict:
    return {"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]}


HALF = '{"path": "a.html", "content": "<html>\\n<body>{half'
WHOLE = '{"path": "a.html", "content": "<html></html>"}'
JSON_CUT = '{"name": "write_file", "arguments": ' + HALF
XML_CUT = ("<function=write_file>\n<parameter=path>\na.html\n</parameter>\n"
           "<parameter=content>\n<html>\n<body>half")
DONE = _reply(_text("All done, the page is written."))

CUT = {
    "partial JSON": _reply(_call(HALF), finish="length", tokens=LIMIT),
    "partial JSON, reported as tool_calls": _reply(_call(HALF), finish="tool_calls", tokens=LIMIT),
    "JSON the server closed": _reply(_call(HALF), finish="length", tokens=LIMIT, last=_more('"}')),
    "JSON the server closed, reported as tool_calls":
        _reply(_call(HALF), finish="tool_calls", tokens=LIMIT, last=_more('"}')),
    "JSON in the text": _reply(_text(JSON_CUT), finish="length", tokens=LIMIT),
    "prose, then JSON": _reply(_text("Writing it.\n" + JSON_CUT), finish="length", tokens=LIMIT),
    "fenced JSON": _reply(_text("```json\n" + JSON_CUT), finish="length", tokens=LIMIT),
    "enveloped JSON": _reply(_text("<tool_call>\n" + JSON_CUT), finish="length", tokens=LIMIT),
    "prose, then enveloped JSON": _reply(_text("Writing it.\n<tool_call>" + JSON_CUT), finish="length", tokens=LIMIT),
    "Qwen XML": _reply(_text("<tool_call>\n" + XML_CUT), finish="length", tokens=LIMIT),
    "bare Qwen XML after prose": _reply(_text("Writing it.\n" + XML_CUT), finish="length", tokens=LIMIT),
    "Qwen XML, limit seen only in the count": _reply(_text(XML_CUT), finish="stop", tokens=LIMIT),
}


class _Turn:
    def __init__(self, monkeypatch, bodies: list[str], *, tier: str = "light", provider_name: str = "vllm",
                 tools: bool = True) -> None:
        self.requests: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(json.loads(request.content))
            body = bodies[min(len(self.requests), len(bodies)) - 1]
            return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

        real = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient",
                            lambda *a, **k: real(*a, **{**k, "transport": httpx.MockTransport(handler)}))
        self.write, self.read, self.bash = _Tool("write_file", False), _Tool("read_file", True), _Tool("bash", False)
        registry = ToolRegistry()
        for tool in (self.write, self.read, self.bash) if tools else ():
            registry.register(tool)
        context = LoopContext(
            provider=OpenAICompatProvider(base_url="http://127.0.0.1:9/v1", api_key="x", model="m",
                                          provider_name=provider_name),
            model="m", system_prompt="You are a test.", max_tokens=LIMIT, tool_registry=registry,
            output_caps=OutputCaps(), adapter=ModelAdapter(tier=tier))
        self.messages = [ConversationMessage.from_user_text("write a page")]
        self.ends: list[AssistantTurnComplete] = []
        self.streamed = ""

        async def drain() -> None:
            async for event, _usage in run_loop(context, self.messages):
                if isinstance(event, AssistantTextDelta):
                    self.streamed += event.text
                elif isinstance(event, AssistantTurnComplete):
                    self.ends.append(event)

        asyncio.run(drain())

    @property
    def last(self) -> AssistantTurnComplete:
        return self.ends[-1]

    def results(self) -> list[str]:
        return [b.content for m in self.messages for b in m.content if isinstance(b, ToolResultBlock)]


# ── every shape, both tiers ──────────────────────────────────────────────────

@pytest.mark.parametrize("tier", ["light", "full"])
@pytest.mark.parametrize("shape", list(CUT))
def test_a_cut_call_does_not_run_and_the_person_is_told(monkeypatch, shape, tier):
    turn = _Turn(monkeypatch, [CUT[shape], DONE], tier=tier)
    assert turn.write.ran == [], "half a file must not be written"
    assert "cut off" in turn.results()[0] and "smaller" in turn.results()[0], "the model is told"
    notice = f"A write_file call was cut off at the output limit ({LIMIT} tokens) and was not run."
    assert turn.last.stop_reason == "output_limit"
    assert notice in turn.last.message.text, "Telegram, Slack and history show the final message"
    assert notice in turn.streamed, "Beacon and the terminal show what was streamed"
    assert turn.streamed.count("⚠") == turn.last.message.text.count("⚠") == 1


@pytest.mark.parametrize("tier", ["light", "full"])
@pytest.mark.parametrize("shape", list(CUT))
def test_a_cut_call_made_good_leaves_no_notice(monkeypatch, shape, tier):
    turn = _Turn(monkeypatch, [CUT[shape], _reply(_call(WHOLE), finish="tool_calls"), DONE], tier=tier)
    assert turn.write.ran == ["<html></html>"]
    assert (turn.last.stop_reason, turn.last.message.text) == (None, "All done, the page is written.")


@pytest.mark.parametrize("tier", ["light", "full"])
@pytest.mark.parametrize("shape", list(CUT))
def test_a_call_cut_every_time_ends_the_turn_saying_so(monkeypatch, shape, tier):
    turn = _Turn(monkeypatch, [CUT[shape]], tier=tier)
    assert turn.write.ran == []
    assert len(turn.requests) == 3
    assert turn.last.stop_reason == "circuit_breaker_trip"
    assert "write_file call was cut off at the output limit" in turn.last.message.text


# ── a call the server kept back ──────────────────────────────────────────────

@pytest.mark.parametrize("tier", ["off", "light", "full"])
def test_a_cut_reply_with_no_call_in_it_says_it_was_cut(monkeypatch, tier):
    turn = _Turn(monkeypatch, [_reply(_text("I'll write the page now."), finish="length", tokens=LIMIT)], tier=tier)
    assert turn.last.stop_reason == "output_limit"
    assert turn.last.message.text.startswith("I'll write the page now.\n\n⚠ This reply was cut off")
    assert "write a file or use a tool, that did not happen" in turn.last.message.text
    assert turn.streamed == turn.last.message.text


def test_without_tools_the_notice_does_not_mention_them(monkeypatch):
    turn = _Turn(monkeypatch, [_reply(_text("Once upon"), finish="length", tokens=LIMIT)], tools=False)
    assert "This reply was cut off" in turn.last.message.text and "tool" not in turn.last.message.text


def test_a_reply_kept_back_whole_is_a_cut_call(monkeypatch):
    turn = _Turn(monkeypatch, [_reply(finish="length", tokens=LIMIT), DONE])
    assert "reached the output limit" in turn.requests[1]["messages"][0]["content"]
    assert turn.last.stop_reason == "output_limit"
    assert "A tool call was cut off" in turn.last.message.text


def test_thinking_that_used_the_whole_reply_is_not_a_cut_call(monkeypatch):
    turn = _Turn(monkeypatch, [_reply({"reasoning_content": "hmm " * 50}, finish="length", tokens=LIMIT),
                               _reply(_text("Four."))])
    assert (turn.last.stop_reason, turn.last.message.text) == (None, "Four.")


def test_two_empty_cut_replies_name_the_limit(monkeypatch):
    turn = _Turn(monkeypatch, [_reply(finish="length", tokens=LIMIT)])
    assert turn.last.stop_reason == "empty_response"
    assert f"cut off at the output limit ({LIMIT} tokens)" in turn.last.message.text
    assert "rephrase" not in turn.last.message.text


# ── what counts as made good ─────────────────────────────────────────────────

def test_reading_afterwards_makes_nothing_good(monkeypatch):
    turn = _Turn(monkeypatch, [CUT["partial JSON"], _reply(_call("{}", "read_file"), finish="tool_calls"), DONE])
    assert turn.last.stop_reason == "output_limit"


def test_another_tool_may_have_done_it_so_the_turn_is_not_marked_but_the_person_is_told(monkeypatch):
    turn = _Turn(monkeypatch, [CUT["partial JSON"], _reply(_call("{}", "bash"), finish="tool_calls"), DONE])
    assert turn.last.stop_reason is None
    assert "A write_file call was cut off" in turn.last.message.text


@pytest.mark.parametrize("bodies", [
    _reply(_call(WHOLE), _call(HALF, index=1), finish="length", tokens=LIMIT),
    _reply(_text("<tool_call><function=write_file><parameter=path>b</parameter><parameter=content>"
                 "<html></html></parameter></function></tool_call>\n<tool_call>" + XML_CUT),
           finish="length", tokens=LIMIT),
], ids=["structured", "text"])
def test_a_whole_call_beside_a_cut_one_runs_and_the_cut_one_is_still_told(monkeypatch, bodies):
    turn = _Turn(monkeypatch, [bodies, DONE])
    assert turn.write.ran == ["<html></html>"]
    assert turn.last.stop_reason == "output_limit"


# ── replies the limit did not cut are as they were ───────────────────────────

@pytest.mark.parametrize("tier", ["light", "full"])
def test_a_normal_turn_has_no_notice(monkeypatch, tier):
    turn = _Turn(monkeypatch, [_reply(_call(WHOLE), finish="tool_calls"), DONE], tier=tier)
    assert turn.write.ran == ["<html></html>"]
    assert (turn.last.stop_reason, turn.streamed) == (None, "All done, the page is written.")


def test_a_missing_closing_tag_is_still_forgiven_when_nothing_was_cut(monkeypatch):
    turn = _Turn(monkeypatch, [_reply(_text(XML_CUT)), DONE])
    assert turn.write.ran == ["<html>\n<body>half"]


def test_a_call_that_was_whole_before_the_limit_runs(monkeypatch):
    """The limit fell after the call: its arguments read before the stream's last chunk."""
    turn = _Turn(monkeypatch, [_reply(_call(WHOLE), finish="length", tokens=LIMIT), DONE])
    assert turn.write.ran == ["<html></html>"]


def test_a_cloud_count_over_the_limit_is_not_a_cut(monkeypatch):
    """Some clouds count thinking the cap leaves out, so there the count alone proves nothing."""
    whole_at_the_end = _reply(_call(WHOLE[:-2]), finish="tool_calls", tokens=LIMIT + 900, last=_more(WHOLE[-2:]))
    turn = _Turn(monkeypatch, [whole_at_the_end, _reply(_text("Done."), tokens=LIMIT + 900)],
                 tier="off", provider_name="qwen")
    assert turn.write.ran == ["<html></html>"]
    assert (turn.last.stop_reason, turn.last.message.text) == (None, "Done.")


# ── finding the open call ────────────────────────────────────────────────────

_TOOLS = ToolRegistry()
_TOOLS.register(_Tool("write_file", False))


@pytest.mark.parametrize("text,expected", [
    ("", None),
    ("plain prose { with a brace", None),
    (JSON_CUT, (0, "write_file")),
    ("ok ```json\n" + JSON_CUT, (3, "write_file")),
    ("a <tool_call>" + JSON_CUT, (2, "write_file")),
    ('{"name": "write_file", "arguments": ' + WHOLE + "}", None),
    ('<tool_call>{"name": "write_file", "arguments": ' + WHOLE + "}", None),       # only the envelope is open
    ("<function=write_file><parameter=path>a</parameter></function>", None),
    ('{"name": "write_file", "arguments": {"content": "a } \\" } b', (0, "write_file")),  # braces in a string
    ('{"name": "write_', None),                                                     # the tool is not known yet
    ('{"name": "someone", "age": ', None),                                          # not a tool
    ('{"name": "write_file", "arguments": {}} then ' + JSON_CUT, (45, "write_file")),
])
def test_find_unfinished_call(text, expected):
    assert enforcer.find_unfinished_call(text, _TOOLS) == expected


def test_tier_off_reads_no_calls_from_text():
    assert ModelAdapter(tier="off").find_unfinished_call(JSON_CUT, _TOOLS) is None


def test_acp_and_workers_know_the_reason():
    from prometheus.acp.gateway import _map_stop_reason
    from prometheus.tasks.completion_handler import _REASON_WORDS
    from prometheus.telemetry.outcomes import turn_end_outcome

    assert _map_stop_reason("output_limit") == "max_tokens"
    assert "output limit" in _REASON_WORDS["output_limit"]
    assert turn_end_outcome("output_limit", None) == "forced_stop"
