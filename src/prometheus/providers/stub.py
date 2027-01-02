"""StubProvider — OpenAI-compatible HTTP provider for llama.cpp and Ollama.

Connects to any server that speaks the OpenAI /v1/chat/completions API.
Default target: llama.cpp at http://localhost:8080.
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator
from uuid import uuid4

import httpx

from prometheus.engine.messages import (
    ConversationMessage,
    ImageBlock,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from prometheus.engine.usage import UsageSnapshot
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

# Retry config
MAX_RETRIES = 3
BASE_DELAY = 1.0
MAX_DELAY = 30.0
RETRYABLE_STATUS_CODES = {429, 500, 502, 503}


class UnsupportedContentBlock(TypeError):
    """A content block reached a provider that cannot express it.

    Loud on purpose. The bare ``else`` this replaces treated every non-text,
    non-tool_use block as a ToolResultBlock, so an ImageBlock would have been sent
    as a tool result with garbage fields — a corrupted message, not an error.
    """


def _build_openai_messages(
    request: ApiMessageRequest, *, allow_images: bool = False, reasoning_back: bool = False
) -> list[dict[str, Any]]:
    """Convert ConversationMessages to OpenAI wire format, handling tool results.

    ``allow_images`` is the provider's DECLARED vision capability, threaded in rather
    than guessed here: this builder is shared by every OpenAI-compatible provider, and
    whether a given configured MODEL takes pictures is a fact about the catalog, not
    about the wire format. Default False, so a caller that forgets to pass it gets the
    refusal rather than a silent send — absence is not permission.

    ``reasoning_back`` sends an assistant message's thinking as ``reasoning_content``, for the servers that ask for
    it back (Moonshot's and Kimi Code's K3 models: providers/kimi_models.wants_reasoning_back). A tool-call message
    with none kept is sent an empty one, so the field is never missing. Off, thinking never rides this wire (#333).
    """
    result: list[dict[str, Any]] = []

    if request.system_prompt:
        result.append({"role": "system", "content": request.system_prompt})

    for msg in request.messages:
        # Pass through pre-formatted dicts (e.g. multimodal vision requests)
        if isinstance(msg, dict):
            result.append(msg)
            continue

        text_parts: list[str] = []
        image_parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        thoughts: list[str] = []

        for block in msg.content:
            if isinstance(block, TextBlock):
                text_parts.append(block.text)
            elif isinstance(block, ToolUseBlock):
                tool_calls.append({
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": json.dumps(block.input),
                    },
                })
            elif isinstance(block, ImageBlock):
                if not allow_images:
                    # An ImageBlock reaching a provider that did not declare vision
                    # means the capability gate let one through. RAISE — never skip the
                    # block, never fall through to text. A picture silently dropped on
                    # the way to the model is the failure shape this sprint exists to
                    # remove (docs/sprints/SPRINT-image-blocks.md § the gate fails loud).
                    raise UnsupportedContentBlock(
                        "this provider does not accept images "
                        f"(media_type={block.media_type!r}, "
                        f"source_path={block.source_path!r}); the capability gate should "
                        "have taken the description path instead"
                    )
                # The OpenAI-compatible shape: a data: URL, NOT Anthropic's
                # source/base64 object. The two are not interchangeable — sending
                # either one to the other's endpoint is a 400 that reads like an outage.
                image_parts.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{block.media_type};base64,{block.data}"
                    },
                })
            elif isinstance(block, ToolResultBlock):
                # → separate tool message in OpenAI format
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": block.tool_use_id,
                    "content": block.content,
                })
            elif isinstance(block, (ThinkingBlock, RedactedThinkingBlock)):
                # #333: thinking never rides the OpenAI wire — this path has
                # no request shape for it, and resending reasoning would just
                # burn the window. A DELIBERATE skip, listed explicitly so
                # the loud else below keeps meaning "unknown block", not
                # "block someone forgot". The one exception is a server that
                # asks for it back (``reasoning_back``), as reasoning_content.
                if reasoning_back and isinstance(block, ThinkingBlock) and block.thinking:
                    thoughts.append(block.thinking)
                continue
            else:
                raise UnsupportedContentBlock(
                    f"unhandled content block {type(block).__name__} — add a branch "
                    "rather than letting it be silently mislabelled"
                )

        if msg.role == "assistant":
            if image_parts:
                # This branch reads text_parts and tool_calls and NOTHING ELSE, so
                # an ImageBlock on an assistant turn was collected above and then
                # dropped on the floor — silently, and only on the assistant path:
                # both other branches hand image_parts to _user_content.
                #
                # Latent today (uploads attach to a USER turn — ws_server.py), which
                # is why nothing caught it. It is still the exact shape this module
                # raises for everywhere else, and the reason given there applies
                # unchanged: "A picture silently dropped on the way to the model is
                # the failure shape this sprint exists to remove."
                #
                # Raising rather than dropping is also the honest answer to the wire
                # format: the OpenAI shape accepts image parts on user messages only,
                # so there is no assistant entry that could carry this. A caller that
                # means to send it must move it to a user turn.
                raise UnsupportedContentBlock(
                    f"{len(image_parts)} image block(s) on an ASSISTANT message have "
                    "no OpenAI-compatible wire shape (image parts ride user messages "
                    "only). Carry the picture on a user turn rather than letting it "
                    "be dropped here."
                )
            entry: dict[str, Any] = {"role": "assistant"}
            if text_parts:
                entry["content"] = " ".join(text_parts)
            if tool_calls:
                entry["tool_calls"] = tool_calls
            if reasoning_back and (thoughts or tool_calls):
                entry["reasoning_content"] = "\n\n".join(thoughts)
            result.append(entry)
        elif tool_results:
            # user turn that contains tool results → emit as tool messages
            result.extend(tool_results)
            if text_parts or image_parts:
                result.append({"role": "user", "content": _user_content(text_parts, image_parts)})
        else:
            result.append({"role": "user", "content": _user_content(text_parts, image_parts)})

    return result


def _user_content(
    text_parts: list[str], image_parts: list[dict[str, Any]]
) -> str | list[dict[str, Any]]:
    """A plain string when there is no picture, the array form when there is.

    Kept as the STRING for text-only turns on purpose: that is what every existing
    request looks like on the wire, and switching every message to the array form to
    accommodate the rare one with an image would change every byte this daemon has
    ever sent to an OpenAI-compatible endpoint.
    """
    if not image_parts:
        return " ".join(text_parts)
    parts: list[dict[str, Any]] = []
    if text_parts:
        parts.append({"type": "text", "text": " ".join(text_parts)})
    # Image after text: the same order the Anthropic path emits, and the order the
    # vision docs recommend when a question accompanies a picture.
    parts.extend(image_parts)
    return parts


def _record_malformed_entry(model: str, entry: dict[str, Any]) -> None:
    """Loud, non-blocking telemetry for a dropped malformed tool-call entry.

    Records under the sentinel tool name ``_malformed`` (visible in per-tool
    breakdowns, unlike the historical empty-string rows) with the raw entry
    preserved so the failure shape is diagnosable from telemetry alone —
    the D1 investigation had to dig it out of the LCM.
    """
    try:
        raw = json.dumps(entry, default=str)[:500]
    except Exception:
        raw = repr(entry)[:500]
    log.error(
        "Dropped malformed tool-call entry from %s (empty function name): %s",
        model or "unknown-model", raw,
    )
    try:
        from prometheus.telemetry.tracker import get_telemetry_handle

        tel = get_telemetry_handle()
        if tel is not None:
            tel.record(
                model=model or "unknown",
                tool_name="_malformed",
                success=False,
                error_type="malformed_empty",
                error_detail=raw,
                raw_model_output=raw,
            )
    except Exception:
        log.exception("telemetry record for malformed tool call failed")


def _parse_assistant_message(
    choice: dict[str, Any], *, model: str = ""
) -> tuple[ConversationMessage, int]:
    """Parse an OpenAI choice dict into a ConversationMessage.

    Returns ``(message, dropped_malformed)``. Tool-call entries with an
    empty/whitespace function name never become ToolUseBlocks — the agent
    loop must not see unexecutable garbage (D1: 232 empty-envelope calls
    flowed through as ``ToolUseBlock(name="")``). Each drop is recorded
    loudly via :func:`_record_malformed_entry`; the count is surfaced on
    ``ApiMessageCompleteEvent.dropped_malformed`` so the loop can give the
    model structured feedback. A valid name with empty arguments is NOT
    dropped — no-arg tools legitimately stream empty arguments. Unparseable
    arguments are not dropped either: the block keeps ``{}`` and
    :func:`_unreadable_call_ids` names it, so the loop answers it instead of
    running the tool on arguments the model never sent.
    """
    content_blocks: list[Any] = []
    dropped = 0
    message = choice.get("message", {})

    # #333: OpenAI-style reasoning normalized into the ONE wire vocabulary
    # (the Anthropic thinking-block shape) so every client parses one
    # thing. No signature — that is an Anthropic integrity concept, and
    # the anthropic request builder skips unsigned blocks on the way back.
    # Empty/whitespace bodies are omitted per #333: absent and empty must
    # be indistinguishable.
    raw_reasoning = message.get("reasoning_content")
    if not isinstance(raw_reasoning, str) or not raw_reasoning.strip():
        raw_reasoning = message.get("reasoning")
    reasoning = raw_reasoning if isinstance(raw_reasoning, str) else ""
    if reasoning.strip():
        from prometheus.engine.messages import ThinkingBlock
        content_blocks.append(ThinkingBlock(thinking=reasoning))

    raw_content = message.get("content") or ""
    if raw_content:
        content_blocks.append(TextBlock(text=raw_content))

    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        name = fn.get("name", "")
        if not isinstance(name, str) or not name.strip():
            dropped += 1
            _record_malformed_entry(model, tc)
            continue
        raw_args = fn.get("arguments", "{}")
        args: Any = {}
        if isinstance(raw_args, dict):
            args = raw_args
        elif reads_as_object(raw_args) and isinstance(raw_args, str) and raw_args.strip():
            args = json.loads(raw_args)
        # Unreadable arguments still become ``{}`` on the block, which is what
        # history keeps, but the call is named on
        # ``ApiMessageCompleteEvent.unreadable_tool_calls`` (see
        # :func:`_unreadable_call_ids`) and the loop never runs it. The id is
        # written back onto the entry so that helper names this block's id.
        content_blocks.append(
            ToolUseBlock(
                id=tc.setdefault("id", f"toolu_{uuid4().hex}"),
                name=name,
                input=args,
            )
        )

    return ConversationMessage(role="assistant", content=content_blocks), dropped


def _unreadable_call_ids(choice: dict[str, Any], finish_reason: str | None) -> tuple[str, ...]:
    """``ApiMessageCompleteEvent.unreadable_tool_calls`` for an OpenAI-shape reply.

    Run it on the same ``choice`` after :func:`_parse_assistant_message`, which
    gives every entry the id its block carries. An entry is named when its
    arguments do not read as a JSON object, and the reply's LAST entry also when
    the output limit stopped the reply before any of its arguments arrived (a
    finished call with no arguments streams nothing too, so empty alone is not
    enough). An entry with no name names nothing: the parser dropped it as
    malformed, so there is no block to answer.
    """
    entries = (choice.get("message") or {}).get("tool_calls") or []
    named = [tc for tc in entries if isinstance((tc.get("function") or {}).get("name"), str)
             and (tc.get("function") or {}).get("name", "").strip()]
    out: list[str] = []
    for position, tc in enumerate(named):
        raw = (tc.get("function") or {}).get("arguments")
        if not reads_as_object(raw):
            out.append(str(tc.get("id", "")))
        elif (
            position == len(named) - 1
            and finish_reason in OUTPUT_LIMIT_STOPS
            and isinstance(raw, str) and not raw.strip()
        ):
            out.append(str(tc.get("id", "")))
    return tuple(out)


def _unreadable_targets(choice: dict[str, Any], unreadable: tuple[str, ...]) -> dict[str, str]:
    """``ApiMessageCompleteEvent.unreadable_targets``: the file each *unreadable* call names."""
    from prometheus.engine.cut_calls import call_target

    found = {
        str(tc.get("id", "")): call_target((tc.get("function") or {}).get("arguments"))
        for tc in (choice.get("message") or {}).get("tool_calls") or []
        if str(tc.get("id", "")) in unreadable
    }
    return {call_id: target for call_id, target in found.items() if target}


class StubProvider(ModelProvider):
    """OpenAI-compatible provider for llama.cpp / Ollama.

    Usage:
        provider = StubProvider(base_url="http://localhost:8080")
        async for event in provider.stream_message(request):
            ...
    """

    provider_name = "stub"

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    async def stream_message(
        self, request: ApiMessageRequest
    ) -> AsyncIterator[ApiStreamEvent]:
        """Send request to llama.cpp, yield text deltas then complete event."""

        async for event in stream_with_retry(
            lambda: self._call_once(request),
            retryable_status=RETRYABLE_STATUS_CODES,
            label="Provider",
            max_retries=MAX_RETRIES,
        ):
            yield event

    async def _call_once(
        self, request: ApiMessageRequest
    ) -> AsyncIterator[ApiStreamEvent]:
        """Single non-retried call to the completions endpoint."""
        messages = _build_openai_messages(request)

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "stream": True,
            # SPRINT-loop-envelope (F1): OpenAI-compat servers only emit the
            # usage chunk when asked — without this the stream parser's
            # ``"usage" in chunk`` branch never fires and every UsageSnapshot
            # is structurally 0/0. Accounting-only: generation is unaffected,
            # and servers that predate stream_options ignore unknown fields.
            "stream_options": {"include_usage": True},
        }

        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema", t.get("parameters", {})),
                    },
                }
                for t in request.tools
            ]
            payload["tool_choice"] = "auto"

        url = f"{self._base_url}/v1/chat/completions"
        log.debug("POST %s model=%s messages=%d", url, request.model, len(messages))

        accumulated_text = ""
        accumulated_tool_calls: dict[int, dict[str, Any]] = {}
        accumulated_reasoning = ""  # #333: the reasoning channel, kept apart
        finish_reason: str | None = None
        input_tokens = 0
        output_tokens = 0

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream("POST", url, json=payload) as response:
                if response.status_code >= 400:
                    await response.aread()
                    log.error("HTTP %d from %s: %s",
                              response.status_code, url, response.text[:500])
                    response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    # Usage may appear in the final chunk
                    if "usage" in chunk:
                        u = chunk["usage"] or {}
                        input_tokens = u.get("prompt_tokens", 0)
                        output_tokens = u.get("completion_tokens", 0)

                    for choice in chunk.get("choices", []):
                        finish_reason = choice.get("finish_reason") or finish_reason
                        delta = choice.get("delta", {})

                        text = delta.get("content") or ""
                        if text:
                            accumulated_text += text
                            yield ApiTextDeltaEvent(text=text)

                        # #333: llama.cpp/DeepSeek-style reasoning channel.
                        # Accumulated, never yielded as a text delta —
                        # thinking is not the reply.
                        raw_reasoning = delta.get("reasoning_content")
                        if not isinstance(raw_reasoning, str) or not raw_reasoning:
                            raw_reasoning = delta.get("reasoning")
                        reasoning_delta = raw_reasoning if isinstance(raw_reasoning, str) else ""
                        if reasoning_delta:
                            accumulated_reasoning += reasoning_delta

                        for tc in delta.get("tool_calls") or []:
                            idx = tc.get("index", 0)
                            if idx not in accumulated_tool_calls:
                                accumulated_tool_calls[idx] = {
                                    "id": tc.get("id", f"toolu_{uuid4().hex}"),
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                }
                            fn = tc.get("function", {})
                            if fn.get("name"):
                                accumulated_tool_calls[idx]["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                accumulated_tool_calls[idx]["function"]["arguments"] += fn["arguments"]

        # Build final message from accumulated state
        final_choice: dict[str, Any] = {
            "message": {
                "content": accumulated_text or None,
                "reasoning_content": accumulated_reasoning or None,
                "tool_calls": list(accumulated_tool_calls.values()) if accumulated_tool_calls else None,
            }
        }
        final_message, dropped_malformed = _parse_assistant_message(
            final_choice, model=request.model
        )

        unreadable = _unreadable_call_ids(final_choice, finish_reason)
        yield ApiMessageCompleteEvent(
            message=final_message,
            usage=UsageSnapshot(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ),
            stop_reason=finish_reason,
            dropped_malformed=dropped_malformed,
            unreadable_tool_calls=unreadable,
            unreadable_targets=_unreadable_targets(final_choice, unreadable),
        )
