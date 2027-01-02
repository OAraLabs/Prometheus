"""AnthropicProvider — Anthropic Messages API fallback.

Uses httpx directly to avoid a hard dependency on the anthropic SDK.
Set ANTHROPIC_API_KEY in your environment or pass api_key= explicitly.

Supports:
  - Streaming responses
  - Tool use (native Anthropic format)
  - Prompt caching (cache_control headers on long system prompts)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, AsyncIterator
from uuid import uuid4

import httpx

from prometheus.user_agent import with_user_agent
from prometheus.engine.cut_calls import call_target
from prometheus.engine.messages import (
    ConversationMessage,
    ImageBlock,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.anthropic_models import CLAUDE_RUNTIME_DEFAULT, forced_tool_choice_supported
from prometheus.providers.retry import stream_with_retry
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiStreamEvent,
    ApiTextDeltaEvent,
    ModelProvider,
    OUTPUT_LIMIT_STOPS,
    reads_as_object,
)

log = logging.getLogger(__name__)

_ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
_DEFAULT_MODEL = CLAUDE_RUNTIME_DEFAULT
_ANTHROPIC_VERSION = "2023-06-01"
_MAX_RETRIES = 3
_BASE_DELAY = 1.0
_MAX_DELAY = 30.0
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 529}


# Anthropic's documented mid-stream error types, mapped to the HTTP status the
# same condition carries when it arrives as a response code instead.
#
# The mapping exists so ONE policy governs both shapes. `_RETRYABLE_STATUS_CODES`
# above already says which conditions are worth another attempt; without a
# status an `overloaded_error` delivered mid-stream would be classified
# differently from the identical overload delivered as a 529, purely because of
# where in the response it appeared.
#
# An UNRECOGNISED error type maps to None, which `retry._status_of` reports as
# "no status" and no retry set contains — so a new error type surfaces and is
# NOT retried. That is the safe direction: retrying something nobody has
# classified is how a hard failure becomes four hard failures.
_STREAM_ERROR_STATUS: dict[str, int] = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}


class AnthropicStreamError(RuntimeError):
    """An `error` event on a stream whose response already returned 200.

    WHY THIS EXISTS. The Messages API can report a failure PART-WAY THROUGH a
    successful response: the HTTP status is 200, headers are sent, some deltas
    arrive, and then `{"type": "error", ...}` ends the stream.

    The parser's event chain had no branch for it, so the event fell through
    and the loop simply ended. Execution continued to the bottom of the method,
    which unconditionally yields `ApiMessageCompleteEvent` — reporting a
    COMPLETE message built from whatever partial content had arrived. Measured
    on an `overloaded_error` after one text delta: no exception, and a
    complete-message event whose text was EMPTY, because the content block had
    never been closed. A caller could not tell that from a model that chose to
    say nothing.

    `status_code` is read by `retry._status_of`, so the shared retry loop
    classifies this exactly as it classifies the same condition arriving as an
    HTTP status. Note that `stream_with_retry` never retries once output has
    been yielded (#293), so a mid-stream error after visible text propagates
    rather than replaying a contradictory second answer over the first.
    """

    def __init__(self, error_type: str, message: str) -> None:
        self.error_type = error_type
        self.status_code = _STREAM_ERROR_STATUS.get(error_type)
        super().__init__(
            f"Anthropic stream error after HTTP 200: {error_type}: {message}"
        )


def _native_tool_choice(tool_choice: object, model: str = "") -> dict:
    """Map the engine's per-call tool_choice to Anthropic's native param.

    force-search (IGNITION): this replaces the historical hardcode — for
    "auto" it returns the exact same ``{"type": "auto"}`` dict, so the default
    path serializes byte-identically to before. ``required`` -> ``{"type":
    "any"}`` (Anthropic's force-SOME-tool); ``{"tool": X}`` -> ``{"type":
    "tool", "name": X}`` (force THAT tool).

    Fail-loud guard: any other value raises. "none" never reaches here on the
    engine path (run_loop sends no tools, so the tools/tool_choice block is
    skipped entirely — that IS Anthropic-native "no tools"). A silent
    degrade-to-auto or dropped key would defeat a forced turn invisibly.

    Models that refuse a forced choice (Opus 5.5, Sonnet 5.5, the Fable and
    Mythos 5.x line: a 400 on every such request) get ``{"type": "auto"}``
    instead, with a warning naming the turn: the turn still runs and the tool
    stays offered, where sending the forced shape would fail the turn outright.
    """
    if tool_choice == "auto" or tool_choice is None:
        return {"type": "auto"}
    forced: dict | None = None
    if tool_choice == "required":
        forced = {"type": "any"}
    elif isinstance(tool_choice, dict) and isinstance(tool_choice.get("tool"), str) and tool_choice["tool"]:
        forced = {"type": "tool", "name": tool_choice["tool"]}
    if forced is not None:
        if forced_tool_choice_supported(model):
            return forced
        log.warning(
            "%s refuses a forced tool_choice (%r); sending auto, so the model may answer without the tool",
            model, tool_choice,
        )
        return {"type": "auto"}
    raise ValueError(
        f"unmapped tool_choice {tool_choice!r} for the Anthropic provider — "
        "expected 'auto' | 'required' | {'tool': <name>} (with tools present; "
        "'none' is expressed by sending no tools). Refusing to degrade silently."
    )

# Enable prompt caching when system prompt exceeds this many chars
_CACHE_THRESHOLD_CHARS = 1024

# Anthropic model aliases.
#
# Per https://docs.anthropic.com/en/docs/about-claude/models/overview, aliases
# below the 4.6 generation are convenience pointers that resolve server-side to
# a dated snapshot. Models from 4.6 onward use a "dateless" ID that is itself
# a pinned snapshot. The Anthropic API accepts both forms, so client-side
# resolution is informational only — used for logs and tests that want the
# fully-pinned ID. ``resolve_model_alias`` returns the input unchanged when
# the alias is not in this map.
#
# Retired and retiring entries stay (labelled) so an old config still resolves to
# a name the logs can show; nothing offers them (anthropic_models.py).
_MODEL_ALIASES: dict[str, str] = {
    "claude-haiku-4-5": "claude-haiku-4-5-20251001",
    "claude-opus-4-5": "claude-opus-4-5-20251101",      # deprecated; retires 2027-01-22
    "claude-sonnet-4-5": "claude-sonnet-4-5-20250929",  # retired
    "claude-opus-4-1": "claude-opus-4-1-20250805",      # retired
    "claude-sonnet-4-0": "claude-sonnet-4-20250514",    # retired
    "claude-opus-4-0": "claude-opus-4-20250514",        # retired
    # 4.6+ IDs (claude-sonnet-4-6, claude-opus-4-6, claude-opus-4-7, etc.)
    # are dateless pinned snapshots; no entry needed.
}


def resolve_model_alias(model: str) -> str:
    """Return the dated snapshot ID for a known alias, else return input.

    The Anthropic API accepts both alias and dated forms; this helper is
    informational — for telemetry, log lines, and tests that want to verify
    a user's config string resolves to a known snapshot.
    """
    return _MODEL_ALIASES.get(model, model)


class AnthropicProvider(ModelProvider):
    """Anthropic Messages API provider.

    Usage:
        provider = AnthropicProvider()                         # reads ANTHROPIC_API_KEY
        provider = AnthropicProvider(api_key="sk-ant-...")
        provider = AnthropicProvider(prompt_caching=True)      # cache long system prompts
    """

    # Every Claude model in the catalog accepts images as native content blocks, so
    # this is a constant rather than a probe — unlike llama.cpp, where vision depends
    # on whether an mmproj was loaded and is read from /props.modalities.
    supports_vision: bool = True
    can_see: bool | None = True
    takes_openai_messages: bool = False

    api_enforced_structure: bool = True

    provider_name = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = _DEFAULT_MODEL,
        timeout: float = 120.0,
        prompt_caching: bool = False,
        base_url: str = _ANTHROPIC_API_URL,
    ) -> None:
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self._api_key:
            raise ValueError(
                "Anthropic API key not provided. "
                "Set ANTHROPIC_API_KEY or pass api_key= to AnthropicProvider."
            )
        self._model = model
        self._timeout = timeout
        self._prompt_caching = prompt_caching
        self._base_url = base_url.rstrip("/")

    async def stream_message(
        self, request: ApiMessageRequest
    ) -> AsyncIterator[ApiStreamEvent]:
        """Stream a response from the Anthropic API.

        On models that bind a thinking block to the conversation that produced
        it (the 5.x line), an edited history (compaction, a rebuilt system
        prompt) makes the later blocks invalid, and an account the check is
        enforced on answers 400 before any output. Anthropic's documented
        recovery is to send the same request once more with every thinking
        block removed; the model answers that turn without the earlier
        reasoning. That happens at most once per call, and only for that 400.
        """
        try:
            async for event in self._stream(request, strip_thinking=False):
                yield event
        except httpx.HTTPStatusError as exc:
            if not _thinking_bound_elsewhere(exc) or not _has_thinking(request.messages):
                raise
            log.warning(
                "Anthropic refused this history's thinking blocks (edited since they were made); "
                "resending once without them"
            )
            async for event in self._stream(request, strip_thinking=True):
                yield event

    def _stream(self, request: ApiMessageRequest, *, strip_thinking: bool) -> AsyncIterator[ApiStreamEvent]:
        # The ordinary call keeps the one-argument ``_call_once(request)`` shape every provider shares (tests
        # substitute it); only the one-time recovery passes the keyword.
        return stream_with_retry(
            (lambda: self._call_once(request, strip_thinking=True)) if strip_thinking
            else (lambda: self._call_once(request)),
            retryable_status=_RETRYABLE_STATUS_CODES,
            label="Anthropic",
            max_retries=_MAX_RETRIES,
        )

    async def _call_once(
        self, request: ApiMessageRequest, *, strip_thinking: bool = False
    ) -> AsyncIterator[ApiStreamEvent]:
        """Single streaming call to the Anthropic Messages API."""
        messages = _build_anthropic_messages(request.messages, strip_thinking=strip_thinking)

        payload: dict[str, Any] = {
            "model": request.model or self._model,
            "max_tokens": request.max_tokens,
            "messages": messages,
            "stream": True,
        }

        # System prompt with optional prompt caching
        if request.system_prompt:
            if (
                self._prompt_caching
                and len(request.system_prompt) >= _CACHE_THRESHOLD_CHARS
            ):
                payload["system"] = [
                    {
                        "type": "text",
                        "text": request.system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                payload["system"] = request.system_prompt

        # Tools in Anthropic native format
        if request.tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "input_schema": t.get("input_schema", t.get("parameters", {})),
                }
                for t in request.tools
                if t.get("name")
            ]
            payload["tool_choice"] = _native_tool_choice(getattr(request, "tool_choice", "auto"), payload["model"])

        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        if self._prompt_caching:
            headers["anthropic-beta"] = "prompt-caching-2024-07-31"

        url = f"{self._base_url}/messages" if not self._base_url.endswith("/messages") else self._base_url
        from prometheus.providers.openrouter_attribution import with_openrouter_attribution

        headers = with_openrouter_attribution(url, headers)

        log.debug("POST %s model=%s messages=%d", url, payload["model"], len(messages))

        # Streaming state
        content_blocks: list[Any] = []
        current_block: dict[str, Any] | None = None
        cached_input: int | None = None
        cache_write: int | None = None
        input_tokens = 0
        output_tokens = 0
        stop_reason: str | None = None
        served_model: str | None = None

        async with httpx.AsyncClient(timeout=self._timeout, headers=with_user_agent()) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as response:
                if response.status_code >= 400:
                    await response.aread()
                    log.error("HTTP %d from %s: %s",
                              response.status_code, url, response.text[:500])
                    response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if not data:
                        continue

                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    etype = event.get("type", "")

                    if etype == "message_start":
                        # What served this call (WP-X.21 T12a): an alias such as
                        # claude-haiku-4-5 is answered by a dated model id. The
                        # requested name stays in `model`.
                        served_model = event.get("message", {}).get("model") or served_model
                        usage = event.get("message", {}).get("usage", {})
                        input_tokens = usage.get("input_tokens", 0)
                        # Anthropic reports prompt caching as separate counters
                        # (they are NOT included in input_tokens): reads are the
                        # cache hit, creations are the one-off write cost.
                        from prometheus.providers.openai_compat import _parse_cache_usage

                        cached_input, cache_write = _parse_cache_usage(usage)
                        # The usage contract: input_tokens is the WHOLE prompt,
                        # cached part included (ToolCallTelemetry.last_request_tokens).
                        # Anthropic's excludes both counters, so add them back
                        # (WP-X.21 T8): 348 of a 15,083-token prompt, as recorded.
                        input_tokens += (cached_input or 0) + (cache_write or 0)

                    elif etype == "content_block_start":
                        current_block = event.get("content_block", {})

                    elif etype == "content_block_delta":
                        delta = event.get("delta", {})
                        dtype = delta.get("type", "")
                        if dtype == "text_delta":
                            text = delta.get("text", "")
                            if text:
                                if current_block is not None:
                                    current_block.setdefault("text", "")
                                    current_block["text"] += text
                                yield ApiTextDeltaEvent(text=text)
                        elif dtype == "input_json_delta":
                            partial = delta.get("partial_json", "")
                            if current_block is not None:
                                current_block.setdefault("partial_json", "")
                                current_block["partial_json"] += partial
                        # #333: extended-thinking deltas. Accumulated into
                        # the block, deliberately NOT yielded as text deltas
                        # — thinking is not the reply, and live streaming of
                        # thinking is a separate frame kind if ever wanted.
                        elif dtype == "thinking_delta":
                            if current_block is not None:
                                current_block.setdefault("thinking", "")
                                current_block["thinking"] += delta.get("thinking", "")
                        elif dtype == "signature_delta":
                            if current_block is not None:
                                current_block.setdefault("signature", "")
                                current_block["signature"] += delta.get("signature", "")

                    elif etype == "content_block_stop":
                        if current_block:
                            content_blocks.append(current_block)
                        current_block = None

                    elif etype == "message_delta":
                        delta = event.get("delta", {})
                        stop_reason = delta.get("stop_reason") or stop_reason
                        usage = event.get("usage", {})
                        output_tokens = usage.get("output_tokens", output_tokens)

                    elif etype == "error":
                        # A FAILURE ON AN ALREADY-200 RESPONSE. This had no
                        # branch, so it fell through the chain, the loop ended,
                        # and the code below yielded ApiMessageCompleteEvent —
                        # announcing a complete message built from whatever
                        # partial content had arrived. An overload became a
                        # short answer, or an empty one.
                        err = event.get("error") or {}
                        err_type = str(err.get("type") or "unknown_error")
                        err_msg = str(err.get("message") or "")
                        log.error(
                            "Anthropic stream error after HTTP 200: %s: %s "
                            "(%d content block(s) received before the failure)",
                            err_type, err_msg, len(content_blocks),
                        )
                        raise AnthropicStreamError(err_type, err_msg)

        # Build final ConversationMessage from collected blocks
        msg_content: list[Any] = []
        unreadable: list[str] = []
        unreadable_targets: dict[str, str] = {}
        last_tool_use = max(
            (i for i, b in enumerate(content_blocks) if b.get("type") == "tool_use"), default=-1)
        for position, block in enumerate(content_blocks):
            btype = block.get("type", "")
            if btype == "thinking":
                # #333: persist the span (content_json carries it to every
                # client). Empty bodies are omitted per the issue — absent
                # and empty must be indistinguishable.
                if (block.get("thinking") or "").strip():
                    msg_content.append(ThinkingBlock(
                        thinking=block["thinking"],
                        signature=block.get("signature") or None,
                    ))
            elif btype == "redacted_thinking":
                msg_content.append(RedactedThinkingBlock(
                    data=block.get("data", ""),
                ))
            elif btype == "text":
                text = block.get("text", "")
                if text:
                    msg_content.append(TextBlock(text=text))
            elif btype == "tool_use":
                # Anthropic's streaming protocol sends an empty `input: {}` on
                # `content_block_start` as a placeholder; the real arguments
                # arrive as `input_json_delta` events whose `partial_json`
                # fragments we've accumulated in `block["partial_json"]`.
                #
                # The pre-fix code read `block.get("input") or {}` first and
                # only fell back to `partial_json` when `input` was NOT a dict
                # — but `{}` IS a dict, so the fallback never fired and every
                # streamed tool_use ended up with empty input. That's what
                # produced the Phase 4 /claude "malformed_json / Intended
                # action: {}" symptom.
                #
                # Prefer `partial_json` when present (streamed case), fall
                # back to `block["input"]` only when it isn't (non-streaming /
                # already-populated block).
                partial = block.get("partial_json", "")
                if partial:
                    try:
                        raw_input = json.loads(partial)
                    except json.JSONDecodeError:
                        raw_input = {}
                    if not isinstance(raw_input, dict):
                        raw_input = {}
                else:
                    raw_input = block.get("input") or {}
                    if not isinstance(raw_input, dict):
                        raw_input = {}
                tool_use_id = block.get("id", f"toolu_{uuid4().hex}")
                # The {} above stands in for arguments that could not be read:
                # named so the loop answers the call instead of running it. So
                # is the last call when max_tokens stopped the reply before any
                # of its arguments arrived (ApiMessageCompleteEvent.unreadable_tool_calls).
                if (partial and not reads_as_object(partial)) or (
                    not partial and position == last_tool_use
                    and stop_reason in OUTPUT_LIMIT_STOPS and not block.get("input")
                ):
                    unreadable.append(tool_use_id)
                    target = call_target(partial)
                    if target:
                        unreadable_targets[tool_use_id] = target
                msg_content.append(
                    ToolUseBlock(
                        id=tool_use_id,
                        name=block.get("name", ""),
                        input=raw_input,
                    )
                )

        final_message = ConversationMessage(role="assistant", content=msg_content)
        yield ApiMessageCompleteEvent(
            message=final_message,
            usage=UsageSnapshot(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input,
                cache_write_tokens=cache_write,
            ),
            stop_reason=stop_reason,
            served_model=served_model,
            unreadable_tool_calls=tuple(unreadable),
            unreadable_targets=unreadable_targets,
        )


def _has_thinking(messages: list[ConversationMessage]) -> bool:
    """Whether stripping thinking would change the request at all (a resend without any is the same request)."""
    return any(isinstance(block, (ThinkingBlock, RedactedThinkingBlock))
               for msg in messages if msg.role == "assistant" for block in msg.content)


def _thinking_bound_elsewhere(exc: httpx.HTTPStatusError) -> bool:
    """The 400 Anthropic sends when a replayed thinking block no longer matches the history before it."""
    if exc.response is None or exc.response.status_code != 400:
        return False
    try:
        text = exc.response.text
    except httpx.ResponseNotRead:
        return False
    return "bound to a different conversation" in text


def _build_anthropic_messages(
    messages: list[ConversationMessage],
    *,
    strip_thinking: bool = False,
) -> list[dict[str, Any]]:
    """Convert ConversationMessages to Anthropic API message format.

    ``strip_thinking`` leaves out every thinking and redacted-thinking block
    (each turn's text and tool calls stay): the one-time recovery for a history
    whose blocks Anthropic no longer accepts (``stream_message``).
    """
    from prometheus.engine.messages import ToolResultBlock

    result: list[dict[str, Any]] = []

    for msg in messages:
        if msg.role == "assistant":
            content_list: list[dict[str, Any]] = []
            for block in msg.content:
                if isinstance(block, TextBlock):
                    content_list.append({"type": "text", "text": block.text})
                elif isinstance(block, ToolUseBlock):
                    content_list.append({
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    })
                elif strip_thinking and isinstance(block, (ThinkingBlock, RedactedThinkingBlock)):
                    continue
                elif isinstance(block, ThinkingBlock):
                    # #333: Anthropic REQUIRES prior thinking blocks back in
                    # a multi-turn tool-use exchange, signature intact. A
                    # block without a signature (a normalized non-Anthropic
                    # span, or a legacy row) is NOT sent — the API rejects
                    # unsigned thinking, and dropping it from the request
                    # loses nothing the model needs.
                    if block.signature:
                        content_list.append({
                            "type": "thinking",
                            "thinking": block.thinking,
                            "signature": block.signature,
                        })
                elif isinstance(block, RedactedThinkingBlock):
                    content_list.append({
                        "type": "redacted_thinking",
                        "data": block.data,
                    })
            result.append({"role": "assistant", "content": content_list})

        elif msg.role == "user":
            content_list = []
            for block in msg.content:
                if isinstance(block, TextBlock):
                    content_list.append({"type": "text", "text": block.text})
                elif isinstance(block, ToolResultBlock):
                    content_list.append({
                        "type": "tool_result",
                        "tool_use_id": block.tool_use_id,
                        "content": block.content,
                        "is_error": block.is_error,
                    })
                elif isinstance(block, ImageBlock):
                    # Anthropic's shape. NOT interchangeable with the OpenAI
                    # `image_url` data-URL form — that difference is exactly what
                    # makes VisionTool's hand-built dict wrong on this provider.
                    content_list.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": block.media_type,
                            "data": block.data,
                        },
                    })
            result.append({"role": "user", "content": content_list})

    return result
