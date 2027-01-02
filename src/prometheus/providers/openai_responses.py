"""OpenAI Responses API provider for Sign in with ChatGPT plan usage.

Calls POST https://api.openai.com/v1/responses with an OAuth Bearer token
issued by Sign in with ChatGPT (providers/chatgpt_oauth.py).

Enforces every OpenAI SIWC open-source preview constraint at the request
boundary (https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations):
  - store is ALWAYS false and stream is ALWAYS true.
  - input is always an array of Responses input items; system prompts go in
    top-level instructions (or developer messages), NEVER as
    {"type": "message", "role": "system"}.
  - Disallowed top-level fields (background, conversation, max_output_tokens,
    max_tool_calls, metadata, moderation, multi_agent, previous_response_id,
    prompt, prompt_cache_retention, safety_identifier, temperature,
    top_logprobs, top_p, truncation, user) are NEVER sent.
  - Disallowed hosted tools (image_generation, file_search, code_interpreter,
    computer_use, computer_use_preview, mcp, tool_search,
    programmatic_tool_calling) are rejected loudly before any HTTP call.
  - Inference succeeds ONLY when response.completed is received;
    response.failed, response.incomplete, explicit error events, and
    truncated streams raise ChatGPTSiwcError with exact error code, param,
    HTTP status, and request ID preserved.
  - Bounded retry applies ONLY to transient 503 availability failures; plan
    errors never silently switch billing paths.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, AsyncIterator, Callable
from urllib.parse import urlsplit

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
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiStreamEvent,
    ApiTextDeltaEvent,
    ModelProvider,
    reads_as_object,
)
from prometheus.providers.chatgpt_oauth import CHATGPT_USAGE_SETTINGS_URL
from prometheus.providers.openai_compat import _coerce_int, _has_versioned_path
from prometheus.providers.stub import UnsupportedContentBlock, _record_malformed_entry

log = logging.getLogger(__name__)

# Fields explicitly disallowed on the SIWC Responses route.
DISALLOWED_REQUEST_FIELDS: frozenset[str] = frozenset({
    "background",
    "conversation",
    "max_output_tokens",
    "max_tool_calls",
    "metadata",
    "moderation",
    "multi_agent",
    "previous_response_id",
    "prompt",
    "prompt_cache_retention",
    "safety_identifier",
    "temperature",
    "top_logprobs",
    "top_p",
    "truncation",
    "user",
})

# Hosted / unsupported tool types explicitly disallowed on the SIWC route.
DISALLOWED_TOOL_TYPES: frozenset[str] = frozenset({
    "image_generation",
    "file_search",
    "code_interpreter",
    "computer_use",
    "computer_use_preview",
    "mcp",
    "tool_search",
    "programmatic_tool_calling",
})

# Transient 503 codes safe to retry with bounded backoff.
_RETRYABLE_ERROR_CODES: frozenset[str] = frozenset({
    "subscription_sharing_usage_unavailable",
    "subscription_sharing_user_unavailable",
})

_RECOVERY_HINTS: dict[str, str] = {
    "subscription_sharing_user_not_eligible": (
        "ChatGPT plan usage is not available for this account, workspace, or policy."
    ),
    "subscription_sharing_usage_limit_exceeded": (
        f"ChatGPT plan usage limit reached. Review app limits at {CHATGPT_USAGE_SETTINGS_URL}."
    ),
    "subscription_sharing_usage_unavailable": (
        "ChatGPT plan usage availability could not be checked; try again shortly."
    ),
    "subscription_sharing_unsupported_capability": (
        "Request included an unsupported input, tool, model, or parameter for ChatGPT plan usage."
    ),
    "subscription_sharing_route_not_supported": (
        "Endpoint not permitted for ChatGPT plan usage (must be POST /v1/responses)."
    ),
    "subscription_sharing_invalid_user": (
        "Subscriber credentials could not be validated. Run oara chatgpt-login to sign in again."
    ),
    "chatpass_v2_scope_not_authorized": (
        "Granted scopes do not authorize this operation. Check your ChatGPT sign-in."
    ),
    "chatpass_v2_invalid_authorization_context": (
        "Authorization context rejected. Check your ChatGPT sign-in."
    ),
    "subscription_sharing_user_unavailable": (
        "User/workspace info is temporarily unavailable; try again shortly."
    ),
}


class ChatGPTSiwcError(RuntimeError):
    """Structured error from the OpenAI SIWC Responses endpoint."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        param: str | None = None,
        request_id: str | None = None,
        body: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.param = param
        self.request_id = request_id
        self.body = body


def _responses_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    parsed = urlsplit(base)
    if "/backend-api" in parsed.path:
        raise ValueError(
            "Refusing ChatGPT backend-api endpoint for SIWC; use https://api.openai.com/v1"
        )
    if _has_versioned_path(base):
        return f"{base}/responses"
    return f"{base}/v1/responses"


def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Prometheus tool definitions to Responses API function tools.

    Rejects any hosted/unsupported tool type loudly.
    """
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError(f"Tool definition must be a dict, got {type(tool).__name__}")
        ttype = str(tool.get("type", "")).strip()
        if ttype in DISALLOWED_TOOL_TYPES:
            raise ValueError(
                f"Tool type {ttype!r} is not supported by Sign in with ChatGPT plan usage."
            )
        if ttype == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            converted.append({
                "type": "function",
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        elif ttype == "function" and tool.get("name"):
            converted.append({
                "type": "function",
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
            })
        elif not ttype and tool.get("name"):
            converted.append({
                "type": "function",
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
            })
        elif ttype in ("custom", "web_search", "web_search_preview"):
            converted.append(dict(tool))
        else:
            raise ValueError(
                f"Unsupported tool definition for Sign in with ChatGPT Responses API: {tool!r}"
            )
    return converted


def _convert_tool_choice(tool_choice: object) -> object:
    if tool_choice is None or tool_choice == "auto":
        return "auto"
    if tool_choice == "required":
        return "required"
    if isinstance(tool_choice, dict) and isinstance(tool_choice.get("tool"), str) and tool_choice["tool"]:
        return {"type": "function", "name": tool_choice["tool"]}
    raise ValueError(
        f"Unmapped tool_choice {tool_choice!r} for OpenAI Responses API "
        "(expected 'auto' | 'required' | {'tool': <name>})."
    )


def _build_responses_input(
    request: ApiMessageRequest, *, allow_images: bool = False
) -> list[dict[str, Any]]:
    """Convert Prometheus ConversationMessages into Responses API input items.

    Never emits {"type": "message", "role": "system"} (rejected by SIWC).
    """
    items: list[dict[str, Any]] = []

    for msg in request.messages:
        if isinstance(msg, dict):
            item = dict(msg)
            if item.get("role") == "system":
                item["role"] = "developer"
                item.setdefault("type", "message")
            items.append(item)
            continue

        text_parts: list[str] = []
        image_parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []

        for block in msg.content:
            if isinstance(block, TextBlock):
                text_parts.append(block.text)
            elif isinstance(block, ToolUseBlock):
                tool_calls.append({
                    "type": "function_call",
                    "call_id": block.id,
                    "name": block.name,
                    "arguments": json.dumps(block.input),
                })
            elif isinstance(block, ImageBlock):
                if not allow_images:
                    raise UnsupportedContentBlock(
                        "this provider does not accept images "
                        f"(media_type={block.media_type!r}, source_path={block.source_path!r})"
                    )
                image_parts.append({
                    "type": "input_image",
                    "image_url": f"data:{block.media_type};base64,{block.data}",
                })
            elif isinstance(block, ToolResultBlock):
                tool_results.append({
                    "type": "function_call_output",
                    "call_id": block.tool_use_id,
                    "output": block.content,
                })
            elif isinstance(block, (ThinkingBlock, RedactedThinkingBlock)):
                continue
            else:
                raise UnsupportedContentBlock(
                    f"unhandled content block {type(block).__name__}"
                )

        if msg.role == "assistant":
            if image_parts:
                raise UnsupportedContentBlock(
                    f"{len(image_parts)} image block(s) on an ASSISTANT message are not supported"
                )
            if text_parts:
                items.append({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": " ".join(text_parts)}],
                })
            items.extend(tool_calls)
        elif tool_results:
            items.extend(tool_results)
            if text_parts or image_parts:
                content: list[dict[str, Any]] = []
                if text_parts:
                    content.append({"type": "input_text", "text": " ".join(text_parts)})
                content.extend(image_parts)
                items.append({"type": "message", "role": "user", "content": content})
        else:
            content = []
            if text_parts:
                content.append({"type": "input_text", "text": " ".join(text_parts)})
            content.extend(image_parts)
            if not content:
                content.append({"type": "input_text", "text": ""})
            items.append({"type": "message", "role": "user", "content": content})

    return items


def build_responses_payload(
    request: ApiMessageRequest,
    *,
    default_model: str = "",
    allow_images: bool = False,
) -> dict[str, Any]:
    """Build and validate a SIWC-compliant POST /v1/responses payload."""
    model = request.model or default_model
    payload: dict[str, Any] = {
        "model": model,
        "input": _build_responses_input(request, allow_images=allow_images),
        "store": False,
        "stream": True,
    }
    if request.system_prompt:
        payload["instructions"] = request.system_prompt

    if request.tools and not request.suppress_tools and request.tool_choice != "none":
        payload["tools"] = _convert_tools(request.tools)
        payload["tool_choice"] = _convert_tool_choice(request.tool_choice)

    forbidden = DISALLOWED_REQUEST_FIELDS.intersection(payload.keys())
    if forbidden:
        raise ValueError(f"Disallowed SIWC Responses fields present: {sorted(forbidden)}")
    assert payload["store"] is False
    assert payload["stream"] is True
    return payload


def _parse_http_error(resp: httpx.Response, raw_body: bytes) -> ChatGPTSiwcError:
    request_id = resp.headers.get("x-request-id") or resp.headers.get("openai-request-id")
    text = raw_body.decode("utf-8", errors="replace")
    parsed: Any = None
    code: str | None = None
    param: str | None = None
    msg = f"OpenAI Responses API error (HTTP {resp.status_code})"

    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = text

    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or "") or None
            param = str(err.get("param") or "") or None
            if err.get("message"):
                msg = f"{msg}: {err['message']}"
        elif isinstance(parsed.get("detail"), str):
            msg = f"{msg}: {parsed['detail']}"
    elif text.strip():
        msg = f"{msg}: {text.strip()[:300]}"

    if code and code in _RECOVERY_HINTS:
        msg = f"{msg} — {_RECOVERY_HINTS[code]}"
    if request_id:
        msg = f"{msg} [request_id={request_id}]"

    return ChatGPTSiwcError(
        msg,
        status_code=resp.status_code,
        code=code,
        param=param,
        request_id=request_id,
        body=parsed,
    )


def _extract_usage(resp_obj: dict[str, Any]) -> UsageSnapshot:
    usage = resp_obj.get("usage")
    if not isinstance(usage, dict):
        return UsageSnapshot()
    inp = _coerce_int(usage.get("input_tokens")) or 0
    out = _coerce_int(usage.get("output_tokens")) or 0
    cached: int | None = None
    details = usage.get("input_tokens_details")
    if isinstance(details, dict):
        cached = _coerce_int(details.get("cached_tokens"))
    return UsageSnapshot(
        input_tokens=inp,
        output_tokens=out,
        cached_input_tokens=cached,
    )


class OpenAIResponsesProvider(ModelProvider):
    """ModelProvider speaking POST /v1/responses for Sign in with ChatGPT."""

    api_enforced_structure: bool = True

    def __init__(
        self,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | Callable[[], str | None],
        model: str = "",
        timeout: float = 120.0,
        vision: bool = False,
        route_max_tokens: int | None = None,
        provider_name: str = "openai",
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._url = _responses_url(self.base_url)
        self._api_key = api_key
        self.model = model
        self.timeout = timeout
        self.supports_vision = vision
        self.route_max_tokens = route_max_tokens
        self.provider_name = provider_name
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds

    def _resolve_bearer(self) -> str:
        token = self._api_key() if callable(self._api_key) else self._api_key
        if not token:
            raise ChatGPTSiwcError(
                "ChatGPT OAuth access token unavailable. Run oara chatgpt-login to sign in.",
                code="subscription_sharing_invalid_user",
                status_code=401,
            )
        return str(token)

    # The abstract base declares a coroutine that returns the iterator; this, like every provider's, is an async
    # generator, which mypy calls a different signature.
    async def stream_message(  # type: ignore[override]
        self, request: ApiMessageRequest
    ) -> AsyncIterator[ApiStreamEvent]:
        payload = build_responses_payload(
            request,
            default_model=self.model,
            allow_images=self.supports_vision,
        )

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                async for event in self._stream_once(payload):
                    yield event
                return
            except ChatGPTSiwcError as exc:
                last_exc = exc
                should_retry = (
                    attempt < self._max_retries
                    and (
                        exc.status_code == 503
                        or (exc.code in _RETRYABLE_ERROR_CODES)
                    )
                )
                if not should_retry:
                    raise
                delay = self._backoff_seconds * (2 ** attempt)
                log.warning(
                    "OpenAIResponsesProvider: transient %s (attempt %d/%d); retrying in %.1fs",
                    exc.code or exc.status_code,
                    attempt + 1,
                    self._max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc

    async def _stream_once(
        self, payload: dict[str, Any]
    ) -> AsyncIterator[ApiStreamEvent]:
        bearer = self._resolve_bearer()
        headers = {
            "Authorization": f"Bearer {bearer}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST", self._url, headers=headers, json=payload
            ) as resp:
                if resp.status_code >= 400:
                    raw = await resp.aread()
                    raise _parse_http_error(resp, raw)

                request_id = (
                    resp.headers.get("x-request-id")
                    or resp.headers.get("openai-request-id")
                )

                text_chunks: list[str] = []
                fn_calls: dict[str, dict[str, Any]] = {}
                fn_order: list[str] = []
                completed = False
                completed_response: dict[str, Any] = {}

                async for line in resp.aiter_lines():
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue

                    etype = str(event.get("type", ""))
                    if etype == "response.output_text.delta":
                        delta = event.get("delta")
                        if isinstance(delta, str) and delta:
                            text_chunks.append(delta)
                            yield ApiTextDeltaEvent(text=delta)

                    elif etype == "response.output_item.added":
                        item = event.get("item")
                        if isinstance(item, dict) and item.get("type") == "function_call":
                            item_id = str(item.get("id") or item.get("call_id") or len(fn_order))
                            if item_id not in fn_calls:
                                fn_order.append(item_id)
                            fn_calls[item_id] = {
                                "call_id": str(item.get("call_id") or item_id),
                                "name": str(item.get("name") or ""),
                                "arguments": str(item.get("arguments") or ""),
                            }

                    elif etype == "response.function_call_arguments.delta":
                        item_id = str(event.get("item_id") or "")
                        delta = event.get("delta")
                        if item_id in fn_calls and isinstance(delta, str):
                            fn_calls[item_id]["arguments"] += delta

                    elif etype == "response.function_call_arguments.done":
                        item_id = str(event.get("item_id") or "")
                        args = event.get("arguments")
                        if item_id in fn_calls and isinstance(args, str):
                            fn_calls[item_id]["arguments"] = args

                    elif etype == "response.output_item.done":
                        item = event.get("item")
                        if isinstance(item, dict) and item.get("type") == "function_call":
                            item_id = str(item.get("id") or item.get("call_id") or "")
                            if item_id not in fn_calls:
                                fn_order.append(item_id)
                            fn_calls[item_id] = {
                                "call_id": str(item.get("call_id") or item_id),
                                "name": str(item.get("name") or ""),
                                "arguments": str(item.get("arguments") or ""),
                            }

                    elif etype == "response.failed":
                        r_obj = event.get("response") or {}
                        err = r_obj.get("error") if isinstance(r_obj, dict) else {}
                        code = str((err or {}).get("code") or "unknown_error")
                        param = (err or {}).get("param")
                        emsg = str((err or {}).get("message") or code)
                        hint = _RECOVERY_HINTS.get(code, "")
                        full_msg = f"Response failed ({code}): {emsg}"
                        if hint:
                            full_msg = f"{full_msg} — {hint}"
                        if request_id:
                            full_msg = f"{full_msg} [request_id={request_id}]"
                        raise ChatGPTSiwcError(
                            full_msg,
                            code=code,
                            param=param,
                            request_id=request_id,
                            body=event,
                        )

                    elif etype == "response.incomplete":
                        r_obj = event.get("response") or {}
                        details = r_obj.get("incomplete_details") if isinstance(r_obj, dict) else {}
                        reason = (details or {}).get("reason") or "incomplete"
                        raise ChatGPTSiwcError(
                            f"Response ended incomplete ({reason}).",
                            code="response_incomplete",
                            request_id=request_id,
                            body=event,
                        )

                    elif etype == "error":
                        raw_err = event.get("error")
                        stream_err: dict[str, Any] = raw_err if isinstance(raw_err, dict) else event
                        code = str(stream_err.get("code") or "stream_error")
                        emsg = str(stream_err.get("message") or code)
                        raise ChatGPTSiwcError(
                            f"Response stream error ({code}): {emsg}",
                            code=code,
                            param=stream_err.get("param"),
                            request_id=request_id,
                            body=event,
                        )

                    elif etype == "response.completed":
                        completed = True
                        r_obj = event.get("response")
                        if isinstance(r_obj, dict):
                            completed_response = r_obj

                if not completed:
                    raise ChatGPTSiwcError(
                        "Response stream ended without response.completed.",
                        code="stream_interrupted",
                        request_id=request_id,
                    )

        blocks: list[Any] = []
        full_text = "".join(text_chunks)
        if not full_text and isinstance(completed_response.get("output"), list):
            parts: list[str] = []
            for out_item in completed_response["output"]:
                if isinstance(out_item, dict) and out_item.get("type") == "message":
                    for c in out_item.get("content") or []:
                        if isinstance(c, dict) and c.get("type") == "output_text" and c.get("text"):
                            parts.append(str(c["text"]))
            full_text = "".join(parts)

        if full_text:
            blocks.append(TextBlock(text=full_text))

        if not fn_order and isinstance(completed_response.get("output"), list):
            for idx, out_item in enumerate(completed_response["output"]):
                if isinstance(out_item, dict) and out_item.get("type") == "function_call":
                    item_id = str(out_item.get("id") or out_item.get("call_id") or idx)
                    fn_order.append(item_id)
                    fn_calls[item_id] = {
                        "call_id": str(out_item.get("call_id") or item_id),
                        "name": str(out_item.get("name") or ""),
                        "arguments": str(out_item.get("arguments") or ""),
                    }

        dropped_malformed = 0
        unreadable: list[str] = []
        served_model = (
            str(completed_response.get("model")).strip()
            if completed_response.get("model")
            else None
        )

        for item_id in fn_order:
            fc = fn_calls[item_id]
            name = fc["name"].strip()
            if not name:
                dropped_malformed += 1
                _record_malformed_entry(served_model or payload["model"], fc)
                continue
            call_id = fc["call_id"] or item_id
            raw_args = fc["arguments"]
            if reads_as_object(raw_args):
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (
                    raw_args if isinstance(raw_args, dict) else {}
                )
            else:
                parsed_args = {}
                unreadable.append(call_id)
            blocks.append(ToolUseBlock(id=call_id, name=name, input=parsed_args))

        stop_reason = "tool_use" if any(isinstance(b, ToolUseBlock) for b in blocks) else "end_turn"
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=blocks),
            usage=_extract_usage(completed_response),
            stop_reason=stop_reason,
            dropped_malformed=dropped_malformed,
            served_model=served_model,
            unreadable_tool_calls=tuple(unreadable),
        )
