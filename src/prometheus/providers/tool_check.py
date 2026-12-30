"""Do tool calls work on this OpenAI-compatible server? Found out by trying one.

llama.cpp and Ollama publish the served chat template, so their providers read it (``detect_tool_template``). vLLM,
LM Studio, TensorFold and an ``openai_compatible`` server publish nothing of the kind. What decides there is whether
the server turns the model's own way of writing a call into ``tool_calls`` (vLLM: ``--enable-auto-tool-choice`` and
``--tool-call-parser``), and no name list can say that about a fine-tune. So one made-up tool is offered with one
question that needs it, once plain and once streamed (as every chat is), and the answer is read:

* both come back as a proper call: ``native=True``;
* the server refuses a request that offers a tool, leaves the raw call in the answer or the thinking, or damages the
  arguments: ``native=False``, and the evidence says which;
* no answer, a timeout, or a model that just talked: ``native=None``, which proves nothing.

The tool does not exist and is never run. The text is fixed: nothing of the owner's is in it. One try, no retries.
Whether a server may be asked at all is the caller's to decide (``OpenAICompatProvider.detect_tool_template`` asks
the owner's own servers only).

Source: novel code for Prometheus, 2026-12-30.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from prometheus.adapter.tier import ToolTemplate

log = logging.getLogger(__name__)

#: How long one request may take, start to end. A server that is slower than this has not answered.
TIMEOUT_S = 60.0
#: Room for a thinking model to think before it calls. An answer cut off here proves nothing.
MAX_TOKENS = 1024
#: The most of one answer that is read.
MAX_ANSWER_BYTES = 256 * 1024

TOOL_NAME = "get_city_weather"
QUESTION = "What is the weather in Paris right now? Use the get_city_weather tool."
TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}

EVIDENCE_WORKS = "a test tool call worked"
#: For a boot that did not wait for the answer.
NOT_ASKED_YET = ToolTemplate(
    native=None, call_format=None, evidence="the server has not answered a test tool call yet (asked in the background)",
)

#: What a person reads when the answer is no. No address: it can carry credentials.
FAILS_MESSAGE = "tool calls don't work on this server"
FAILS_FIX = (
    "On vLLM, check that --enable-auto-tool-choice is set and that --tool-call-parser matches the model "
    "(a fine-tune uses its parent's)."
)

#: Markup models write calls in. With the tool's name beside it, it is a call the server did not read.
_MARKUP = (
    "<tool_call>", "</tool_call>", "<function=", "<parameter=", "<function_call", "<atem:", "<|tool", "<|python_tag|>",
    "[TOOL_CALLS]", "[ARGS]", "<invoke",
)
#: The same call written with no markup: JSON, or ``name(...)`` / ``name{...}``. Looked for in the answer only: a model
#: may well plan in such words while it thinks.
_BARE_JSON = re.compile(r'"name"\s*:\s*"' + TOOL_NAME + r'".*"(?:arguments|parameters)"\s*:', re.S)
_BARE_CALL = re.compile(TOOL_NAME + r"\s*(?:\(\s*(?:city\s*=|[\"'{])|\{\s*[\"'])")

#: Statuses that say nothing about tools: a key, an unknown address or model, a busy or still-loading server.
_NOT_ABOUT_TOOLS = frozenset({401, 403, 404, 408, 425, 429, 502, 503, 504})


def warn_tool_calls_fail(answer: ToolTemplate, model: str) -> None:
    """The one line that says so in the log. Never an address: it can carry credentials."""
    log.warning("%s (%s): %s. %s", FAILS_MESSAGE.capitalize(), model or "no model name", answer.evidence, FAILS_FIX)


@dataclass
class _Reply:
    status: int = 200
    text: str = ""
    thinking: str = ""
    calls: list[tuple[str, Any]] = field(default_factory=list)   # (name, arguments as sent)
    finish: str | None = None
    readable: bool = True


async def check_tool_calls(
    url: str, headers: dict[str, str], model: str, *, timeout_s: float = TIMEOUT_S,
) -> ToolTemplate:
    """Ask the server at *url* (its chat-completions address) to call the made-up tool, plain and then streamed."""
    for stream in (False, True):
        how = "streamed" if stream else "plain"
        try:
            async with asyncio.timeout(timeout_s):
                reply = await _ask(url, headers, _body(model, stream=stream), timeout_s)
                refused = (
                    reply.status >= 400 and reply.status not in _NOT_ABOUT_TOOLS
                    # The same question without the tool: only a server that answers it was refusing the tool.
                    and (await _ask(url, headers, _body(model, tools=False), timeout_s)).status == 200
                )
        except (TimeoutError, httpx.TimeoutException):
            return _verdict(None, "the test tool call got no answer in time")
        except (httpx.HTTPError, OSError) as exc:
            return _verdict(None, f"the test tool call got no answer ({type(exc).__name__})")
        if refused:
            return _verdict(False, f"the server refuses a request that offers a tool (HTTP {reply.status})")
        if reply.status != 200:
            return _verdict(None, f"the test tool call was not answered (HTTP {reply.status})")
        native, evidence = _read(reply)
        if native is not True:
            return _verdict(native, f"{evidence} ({how} test call)")
    return _verdict(True, EVIDENCE_WORKS)


def _verdict(native: bool | None, evidence: str) -> ToolTemplate:
    return ToolTemplate(native=native, call_format=None, evidence=evidence)


def _body(model: str, *, stream: bool = False, tools: bool = True) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model, "messages": [{"role": "user", "content": QUESTION}],
        "temperature": 0, "max_tokens": MAX_TOKENS if tools else 1, "stream": stream,
    }
    if tools:
        body |= {"tools": [TOOL], "tool_choice": "auto"}
    return body


async def _ask(url: str, headers: dict[str, str], body: dict[str, Any], timeout_s: float) -> _Reply:
    from prometheus.providers.backend_settings import maybe_pin_async_client

    async with httpx.AsyncClient(timeout=timeout_s, headers=headers, follow_redirects=False) as client:
        maybe_pin_async_client(client)
        async with client.stream("POST", url, json=body) as resp:
            if resp.status_code != 200:
                return _Reply(status=resp.status_code)
            raw = bytearray()
            async for chunk in resp.aiter_bytes():
                raw += chunk
                if len(raw) > MAX_ANSWER_BYTES:
                    return _Reply(readable=False)
    text = raw.decode("utf-8", "replace")
    try:
        return _read_stream(text) if body["stream"] else _read_plain(json.loads(text))
    except (ValueError, TypeError, AttributeError, LookupError):
        return _Reply(readable=False)


def _thinking(part: dict[str, Any]) -> str:
    """Older vLLM and LM Studio say ``reasoning_content``, newer vLLM ``reasoning``."""
    return str(part.get("reasoning_content") or part.get("reasoning") or "")


def _read_plain(data: Any) -> _Reply:
    choice = data["choices"][0]
    message = choice["message"]
    calls = [((c.get("function") or {}).get("name") or "", (c.get("function") or {}).get("arguments"))
             for c in message.get("tool_calls") or []]
    return _Reply(text=str(message.get("content") or ""), thinking=_thinking(message), calls=calls,
                  finish=choice.get("finish_reason"))


def _read_stream(text: str) -> _Reply:
    """Put the pieces together the way ``OpenAICompatProvider`` does for a chat."""
    reply = _Reply()
    slots: dict[int, list[str]] = {}
    for line in text.split("\n"):
        if not line.startswith("data: "):
            continue
        if line[6:].strip() == "[DONE]":
            break
        chunk = json.loads(line[6:])
        if chunk.get("error"):
            return _Reply(readable=False)
        for choice in chunk.get("choices") or []:
            reply.finish = choice.get("finish_reason") or reply.finish
            delta = choice.get("delta") or {}
            reply.text += delta.get("content") or ""
            reply.thinking += _thinking(delta)
            for call in delta.get("tool_calls") or []:
                slot = slots.setdefault(call.get("index", 0), ["", ""])
                function = call.get("function") or {}
                slot[0] += function.get("name") or ""
                slot[1] += function.get("arguments") or ""
    reply.calls = [(name, arguments) for name, arguments in slots.values()]
    return reply


def _raw_call(text: str, *, answer: bool) -> bool:
    if TOOL_NAME not in text:
        return False
    if any(mark in text for mark in _MARKUP):
        return True
    return answer and bool(_BARE_JSON.search(text) or _BARE_CALL.search(text))


def _read(reply: _Reply) -> tuple[bool | None, str]:
    """(native, why) for one reply."""
    if not reply.readable:
        return None, "the server's answer could not be read"
    if _raw_call(reply.text, answer=True):
        return False, "the raw tool call was left in the answer"
    if not reply.calls:
        if _raw_call(reply.thinking, answer=False):
            return False, "the raw tool call was left in the thinking"
        if reply.finish == "length":
            return None, "the answer was cut off before a tool call"
        return None, "the model answered without calling the tool" if reply.text.strip() else "the answer was empty"
    name, raw = reply.calls[0]
    try:
        arguments = raw if isinstance(raw, dict) else json.loads(raw or "")
    except (ValueError, TypeError):
        arguments = None
    if name == TOOL_NAME and isinstance(arguments, dict) and arguments:
        if isinstance(arguments.get("city"), str) and arguments["city"].strip():
            return True, EVIDENCE_WORKS
        return None, "the model called the tool with arguments of its own"
    if reply.finish == "length":
        return None, "the tool call was cut off"
    if name and TOOL_NAME not in name:
        return None, "the model called a tool that was not offered"
    if name != TOOL_NAME:
        return False, "the tool call's name came back damaged"
    return False, "the tool call's arguments came back damaged"
