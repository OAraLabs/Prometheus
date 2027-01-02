"""OpenAICompatProvider — works with any OpenAI-compatible API.

Covers: OpenAI, Google Gemini, xAI Grok, DeepSeek, Kimi (Moonshot),
GLM (Z.ai), MiMo (Xiaomi), and any server exposing /v1/chat/completions
(or a version-suffixed equivalent) with Bearer token auth.

For local servers without auth (llama.cpp, Ollama), use the existing
LlamaCppProvider or OllamaProvider instead.
"""

from __future__ import annotations

import json
import logging
import re
from contextlib import aclosing
from dataclasses import replace
from typing import Any, AsyncIterator, Callable
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx

from prometheus.engine.usage import UsageSnapshot
from prometheus.providers import kimi_models
from prometheus.providers.retry import stream_with_retry
from prometheus.providers.thinking import (
    ASK_OFF,
    ASK_ON,
    NEVER,
    ON,
    note_use,
    refusal_kind,
    room_for,
    saw_thinking,
    server_key,
    wanted,
)
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiStreamEvent,
    ApiTextDeltaEvent,
    ModelProvider,
    OUTPUT_LIMIT_STOPS,
    reads_as_object,
)
from prometheus.providers.stub import (
    MAX_RETRIES,
    RETRYABLE_STATUS_CODES,
    _build_openai_messages,
    _parse_assistant_message,
    _unreadable_call_ids,
    _unreadable_targets,
)
from prometheus.providers.stream_errors import raise_stream_error

log = logging.getLogger(__name__)


class GoneModelError(httpx.HTTPStatusError):
    """The service refused the model because it retired it, or closed it to this account.

    Still an ``HTTPStatusError`` with the real request and response, so the status, the body and every classifier keep
    working; only the sentence changes, from the bare "Client error '404 Not Found' for url ..." to what to do, and
    that sentence is what a chat shows (the gateways print ``str(exc)``). ``replacement_hint`` is the same advice for
    ``api.turn_errors``.
    """

    def __init__(self, message: str, *, request: httpx.Request, response: httpx.Response) -> None:
        super().__init__(message, request=request, response=response)
        self.replacement_hint = message


# A base URL whose final path segment is a version tag (/v1, /v4, /v1beta …)
# already names the API root — appending another /v1 would 404. Matches the
# trailing segment only, so Gemini's /v1beta/openai base (final segment
# "openai") keeps the historical behavior.
_VERSIONED_BASE_RE = re.compile(r"/v\d+[a-z0-9]*$")


def _has_versioned_path(base_url: str) -> bool:
    """True when *base_url*'s URL path ends in a version segment (``/v1``, ``/v4``, ``/v1beta``).

    Parsed via :func:`urlsplit` so a bare hostname starting with ``v<digits>``
    (e.g. ``https://v100``) is never mistaken for a version path segment.
    """
    path = urlsplit(base_url).path.rstrip("/")
    return bool(path and _VERSIONED_BASE_RE.search(path))


def server_root_url(base_url: str) -> str:
    """Strip a trailing API version path segment (``/v1``, ``/v4``) without touching scheme or host."""
    parts = urlsplit(base_url.rstrip("/"))
    path = _VERSIONED_BASE_RE.sub("", parts.path.rstrip("/"))
    return urlunsplit((parts.scheme, parts.netloc, path, "", "")).rstrip("/")


def models_url(base_url: str) -> str:
    """``/models`` under a base by the same rule as :func:`_chat_completions_url`: a base ending in a version segment
    is the API root (``…/v1`` → ``…/v1/models``), anything else gets ``/v1/models``."""
    base = base_url.rstrip("/")
    if _has_versioned_path(base):
        return f"{base}/models"
    return f"{base}/v1/models"


def _chat_completions_url(base_url: str) -> str:
    """Join a provider base URL with the chat-completions path.

    Rules (CLOUD EXPANSION — GLM's ``https://api.z.ai/api/paas/v4`` base):

    * base path ends with a version segment (``/v1``, ``/v4``, ``/v1beta``) →
      append ``/chat/completions`` — the base already IS the API root.
    * anything else → append ``/v1/chat/completions`` (historical behavior,
      unchanged for bare hosts like ``https://api.deepseek.com``, ``https://v100``,
      and for Gemini's ``/v1beta/openai`` base).
    """
    base = base_url.rstrip("/")
    if _has_versioned_path(base):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _native_tool_choice(tool_choice: object, *, provider_name: str = "") -> object:
    """Map the engine's per-call tool_choice to the OpenAI-compatible native param.

    MiMo only supports ``tool_choice="auto"`` and silently removes other
    values. Refuse forced choices for MiMo instead of pretending the directive
    was enforced when the server may choose not to call a tool.
    """
    if tool_choice == "auto" or tool_choice is None:
        return "auto"
    if provider_name.casefold() == "mimo":
        raise ValueError(
            "MiMo only supports tool_choice='auto'; forced tool calls are not "
            "supported by this provider. Use a provider that supports forced "
            "tool choice, or allow automatic tool selection."
        )
    if tool_choice == "required":
        return "required"
    if isinstance(tool_choice, dict) and isinstance(tool_choice.get("tool"), str) and tool_choice["tool"]:
        return {"type": "function", "function": {"name": tool_choice["tool"]}}
    raise ValueError(
        f"unmapped tool_choice {tool_choice!r} for the OpenAI-compatible provider — "
        "expected 'auto' | 'required' | {'tool': <name>} (with tools present; "
        "'none' is expressed by sending no tools). Refusing to degrade silently."
    )


def _coerce_int(value: object) -> int | None:
    """Non-negative int, or None. Providers occasionally send null/strings."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value >= 0 else None
    if isinstance(value, str):
        try:
            n = int(value.strip())
        except ValueError:
            return None
        return n if n >= 0 else None
    return None


def _parse_cache_usage(usage: dict[str, Any]) -> tuple[int | None, int | None]:
    """Extract (cached_input_tokens, cache_write_tokens) from a usage object.

    Providers disagree on where prompt-cache accounting lives, and an
    OpenAI-*compatible* endpoint is not obliged to match OpenAI exactly — xAI,
    DeepSeek and friends each picked their own spelling. Rather than pin one
    shape, probe the known ones in order of specificity and return None when a
    provider says nothing at all.

    None is deliberately NOT folded into 0: "this provider reports no cache
    information" and "the cache was cold this round" are different findings,
    and conflating them would make an unsupported provider look like a 0%
    hit rate forever.
    """
    if not isinstance(usage, dict):
        return None, None

    cached: int | None = None
    write: int | None = None

    # OpenAI / xAI / most compat servers: nested details object.
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached = _coerce_int(details.get("cached_tokens"))
    write_details = usage.get("completion_tokens_details")
    if isinstance(write_details, dict) and write is None:
        # Some servers report cache writes here; harmless when absent.
        write = _coerce_int(write_details.get("cache_write_tokens"))

    # DeepSeek-style flat keys (prompt_cache_hit_tokens / _miss_tokens).
    if cached is None:
        cached = _coerce_int(usage.get("prompt_cache_hit_tokens"))
    # Anthropic-style, in case a compat shim passes them straight through.
    if cached is None:
        cached = _coerce_int(usage.get("cache_read_input_tokens"))
    if write is None:
        write = _coerce_int(usage.get("cache_creation_input_tokens"))
    # Last resort: a flat cached_tokens on the usage object itself.
    if cached is None:
        cached = _coerce_int(usage.get("cached_tokens"))

    return cached, write


class OpenAICompatProvider(ModelProvider):
    """Provider for any OpenAI-compatible chat completions API.

    Works with: OpenAI, Google Gemini (OpenAI compat layer), xAI Grok,
    vLLM, LiteLLM, or any server exposing /v1/chat/completions.

    Usage:
        provider = OpenAICompatProvider(
            base_url="https://api.openai.com/v1",
            api_key="sk-...",
            model="gpt-4o",
        )
        async for event in provider.stream_message(request):
            ...
    """

    api_enforced_structure: bool = True

    def __init__(
        self,
        base_url: str,
        api_key: "str | Callable[[], str | None]",
        model: str = "",
        route_max_tokens: int | None = None,
        timeout: float = 120.0,
        provider_name: str = "",
        vision: bool | None = None,
    ) -> None:
        # DECLARED by the catalog for the configured MODEL, never inferred here. One
        # class serves openai, gemini, xai, deepseek, kimi, glm, mimo and qwen, and
        # whether a given model takes pictures is a fact about that model, not about
        # the wire format they share. Absence is not permission, and it is not a no either:
        # an undeclared model gets no image block, and is still asked to describe a picture.
        self.supports_vision = bool(vision)
        self.can_see = None if vision is None else bool(vision)
        # WHICH OpenAI-compatible service this instance talks to — openai,
        # gemini, xai, deepseek, kimi, glm, mimo, qwen. One class serves all
        # of them, so without this the only signal left is the class name,
        # and `_provider_name_for_telemetry`'s fallback maps every one of
        # them to "openai". That mislabelled every qwen call (the busiest
        # model on this box) as openai in telemetry, and made golden-trace
        # flagging depend on "openai" happening to be in _CLOUD_PROVIDERS
        # rather than on the real provider being classified at all.
        #
        # Anything that consumes this MUST classify every name the registry
        # can produce — see the drift guard in tests/test_wiring.py.
        self.provider_name = provider_name
        self._base_url = base_url.rstrip("/")
        # api_key may be a static string OR a zero-arg callable resolved per
        # request. The callable form powers rotating credentials (xAI SuperGrok
        # OAuth) where the bearer refreshes mid-session and must not be frozen
        # at construction — providers here are long-lived and cached.
        self._api_key = api_key
        self._model = model
        # The route's max_tokens (see ModelProvider.route_max_tokens). It used
        # to be a fallback for a request that named no limit, and the loop's
        # request always named 4096, so a configured value never reached the
        # wire. The output-cap resolver reads it now.
        self.route_max_tokens = route_max_tokens
        self._timeout = timeout

    def _resolve_bearer(self) -> str:
        """Return the current bearer, resolving a callable credential if given."""
        key = self._api_key() if callable(self._api_key) else self._api_key
        if not key:
            raise ValueError(
                "no bearer available for this request — the credential source "
                "returned empty (expired OAuth token with no fallback key?)"
            )
        return key

    def is_own_server(self) -> bool:
        """Is this one of the owner's own servers (``providers.locality``)? Only those are ever sent a test."""
        from prometheus.providers.locality import is_local_provider

        return is_local_provider(self.provider_name, self._base_url)

    async def detect_tool_template(self, model_name: str | None = None, *, timeout_s: float | None = None) -> Any:
        """Do tool calls work on this server? Found out by trying one (``providers.tool_check``).

        These servers do not publish their chat template, so the question llama.cpp and Ollama answer by showing it is
        answered here by one test call with a made-up tool. The verdict, an ``adapter.tier.ToolTemplate``, decides the
        adapter tier for a model ``config/model_registry.yaml`` does not list, and is kept as ``tool_template``.

        A cloud service, or an ``openai_compatible`` address that is not at home, is sent nothing. The test takes as
        long as two short answers, so nothing that somebody waits for may await it (``providers.tool_watch``).
        """
        from prometheus.adapter.tier import ToolTemplate
        from prometheus.providers.tool_check import TIMEOUT_S, check_tool_calls

        if not self.is_own_server():
            return ToolTemplate(native=None, call_format=None, evidence="not asked: not one of your own servers")
        try:
            headers = {"Authorization": f"Bearer {self._resolve_bearer()}"}
            self.tool_template = await check_tool_calls(
                _chat_completions_url(self._base_url), headers, model_name or self._model,
                timeout_s=timeout_s or TIMEOUT_S,
            )
        except Exception as exc:  # noqa: BLE001 - a question that could not be asked is recorded, never fatal
            self.tool_template = ToolTemplate(
                native=None, call_format=None, evidence=f"the server could not be asked ({type(exc).__name__})",
            )
        return self.tool_template

    async def served_models(self) -> list[tuple[str, str]] | None:
        """``(id, root)`` of every model this server lists, or None when it does not answer (or is not the owner's).

        ``root`` is the folder vLLM loaded: it changes when another model is served under the same name.
        """
        if not self.is_own_server():
            return None
        try:
            headers = {"Authorization": f"Bearer {self._resolve_bearer()}"}
            async with httpx.AsyncClient(timeout=10.0, headers=headers, follow_redirects=False) as client:
                from prometheus.providers.backend_settings import maybe_pin_async_client

                maybe_pin_async_client(client)
                resp = await client.get(models_url(self._base_url))
                resp.raise_for_status()
                data = resp.json().get("data") or []
                return [(str(m.get("id") or ""), str(m.get("root") or "")) for m in data if isinstance(m, dict)]
        except Exception as exc:  # noqa: BLE001 - down, still loading, or not an answer: all "not now"
            log.debug("the model list could not be read (%s)", type(exc).__name__)
            return None

    async def model_in_use(self) -> str:
        """The model a chat with no model name reaches: the only one listed, else the loaded one, as at boot. "" when
        there is none, or when an LM Studio or Ollama lists several and has none loaded. Where a server doesn't say
        what is loaded, it is the first one listed."""
        served = await self.served_models()
        if not served or len(served) == 1:
            return served[0][0] if served else ""
        from prometheus.providers.backend_settings import maybe_pin_async_client
        from prometheus.providers.backends import BackendSpec, BackendStatus, _probe_local_identified

        spec = BackendSpec(name="main", provider=self.provider_name, base_url=self._base_url)
        found = BackendStatus(name=spec.name, provider=spec.provider, base_url=spec.base_url)
        try:
            headers = {"Authorization": f"Bearer {self._resolve_bearer()}"}
            async with httpx.AsyncClient(timeout=10.0, headers=headers, follow_redirects=False) as client:
                maybe_pin_async_client(client)
                await _probe_local_identified(client, spec, found)
        except Exception as exc:  # noqa: BLE001 - not known now; asked again at the next look
            log.debug("the loaded model could not be read (%s)", type(exc).__name__)
            return ""
        app = found.extra.get("detected_app")
        if app in ("lm_studio", "ollama") and not found.loaded_models:
            return ""
        if self.provider_name == "lm_studio" and app != "lm_studio":
            return ""   # its list of loaded models failed this once
        return found.model or ""

    async def stream_message(
        self, request: ApiMessageRequest
    ) -> AsyncIterator[ApiStreamEvent]:
        """Stream a response with exponential-backoff retry."""
        server = self.thinking_server
        think = wanted(self.configured_thinking, request) if server and self._may_be_asked() else None
        if server:
            note_use(server, request.model or self._model)

        async for event in stream_with_retry(
            (lambda: self._call_once(request)) if think is None else (lambda: self._call_asking(request, think)),
            retryable_status=RETRYABLE_STATUS_CODES,
            label="OpenAI-compat",
            max_retries=MAX_RETRIES,
        ):
            yield event

    @property
    def thinking_server(self) -> str:
        """Only for the local server kinds: a cloud service is sent nothing it was not sent before."""
        from prometheus.providers.registry import _LOCAL_OPENAI_COMPAT_PROVIDERS

        local = self.provider_name in _LOCAL_OPENAI_COMPAT_PROVIDERS
        return server_key(self.provider_name, self._base_url) if local else ""

    def _may_be_asked(self) -> bool:
        """An ``openai_compatible`` server at a public address is a cloud service: it is sent nothing it was not sent
        before, side calls included, until the owner chooses on or off for it."""
        return self.configured_thinking in (ON, NEVER) or self.is_own_server()

    async def _call_asking(self, request: ApiMessageRequest, think: bool) -> AsyncIterator[ApiStreamEvent]:
        """One attempt that asks the model to think, or not to, sent again without a field the server refuses.

        A refusal is a status, read before anything is yielded, so sending again replays nothing. What worked is kept
        only when the server named a field: a refusal that does not say why may have been about something else, and
        keeping it would leave thinking on for good.
        """
        model, server = request.model or self._model, self.thinking_server
        taken = ASK_ON if think else ASK_OFF
        step = taken.step(server, model)
        named = True
        if more := room_for(server, model, request):
            request = replace(request, max_tokens=(request.max_tokens or self.route_max_tokens or 4096) + more)
        while True:
            fields = taken.fields(step)
            try:
                async with aclosing(self._call_once(request, fields)) as events:
                    async for event in events:
                        if isinstance(event, ApiMessageCompleteEvent) and fields:
                            event = replace(event, thinking_asked=think)
                            if not think and request.thinking is None:
                                saw_thinking(server, model, event.message)
                        yield event
            except httpx.HTTPStatusError as exc:
                kind = refusal_kind(exc)
                if not kind or step + 1 == len(taken.steps):
                    raise
                named = named and kind == "field"
                step += 1
                continue
            if named:
                taken.learn(server, model, step)
            return

    async def _call_once(  # noqa: C901 - stream parsing is inherently branchy
        self, request: ApiMessageRequest, extra: dict[str, Any] | None = None
    ) -> AsyncIterator[ApiStreamEvent]:
        """Single attempt to /v1/chat/completions (or /chat/completions). *extra* fields are added to the request."""
        # Moonshot's and Kimi Code's K3 models want each assistant message back with its reasoning (Kimi Code refuses
        # a tool-call message without it); every other server is sent what it was sent before.
        reasoning_back = kimi_models.wants_reasoning_back(self.provider_name, self._base_url,
                                                          request.model or self._model)
        messages = _build_openai_messages(request, allow_images=self.supports_vision, reasoning_back=reasoning_back)

        payload: dict[str, Any] = {
            "model": request.model or self._model,
            "messages": messages,
            "max_tokens": request.max_tokens or self.route_max_tokens or 4096,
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
                        "name": t.get("function", {}).get("name", t.get("name", "")),
                        "description": t.get("function", {}).get(
                            "description", t.get("description", "")
                        ),
                        "parameters": t.get("function", {}).get(
                            "parameters", t.get("input_schema", t.get("parameters", {}))
                        ),
                    },
                }
                for t in request.tools
            ]
            payload["tool_choice"] = _native_tool_choice(
                getattr(request, "tool_choice", "auto"), provider_name=self.provider_name
            )

        payload.update(extra or {})
        # Moonshot's K3 models refuse a temperature, the other fixed sampling fields and any way of turning thinking
        # off (providers/kimi_models.py). Nothing sends them one today; this keeps it so, whatever asks.
        if refused := kimi_models.drop_refused_fields(payload):
            log.debug("left out of a request to %s, which refuses them: %s", payload["model"], ", ".join(refused))

        # Build URL — version-suffixed bases (/v1, /v4, /v1beta) already name
        # the API root; everything else gets the /v1 prefix.
        url = _chat_completions_url(self._base_url)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._resolve_bearer()}",
        }

        log.debug(
            "POST %s model=%s messages=%d",
            url, payload["model"], len(messages),
        )

        accumulated_text = ""
        accumulated_tool_calls: dict[int, dict[str, Any]] = {}
        accumulated_reasoning = ""  # #333: the reasoning channel, kept apart
        finish_reason: str | None = None
        # The last call as it stood before the chunk that ended the reply.
        call_before_finish: tuple[str, str] | None = None  # (id, arguments)
        cached_input: int | None = None
        cache_write: int | None = None
        input_tokens = 0
        output_tokens = 0
        served_model: str | None = None

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            from prometheus.providers.backend_settings import maybe_pin_async_client, redact_bearer_preview

            maybe_pin_async_client(client)
            async with client.stream(
                "POST", url, json=payload, headers=headers
            ) as response:
                if response.status_code >= 400:
                    # READ THE BODY BEFORE RAISING. On a streamed response the
                    # content has not been fetched, so `response.text` raises
                    # httpx.ResponseNotRead — and `classify_turn_error` catches
                    # that and degrades to an empty body, by design.
                    #
                    # The body is the only reliable billing signal. Providers
                    # disagree on the status (Anthropic 400, others 402/429),
                    # so `_BILLING_MARKERS` looks for "insufficient_quota" and
                    # friends in the TEXT. Without it a 429 can only be read as
                    # a rate limit:
                    #
                    #   exhausted quota, body unread -> kind=rate_limit
                    #                                   is_terminal=False
                    #                                -> retried with backoff,
                    #                                   fallback NEVER fires
                    #
                    # Same call with the body read -> kind=billing, terminal,
                    # and the turn degrades to the fallback model as intended.
                    #
                    # `anthropic.py` already does exactly this (`await
                    # response.aread()` before raise_for_status); this path was
                    # the one that did not.
                    await response.aread()
                    # #321 CAPTURE. The status and body alone cannot separate
                    # "retry in twenty seconds" from "retry in three days" —
                    # only the rate/quota headers can, and the three real
                    # exhaustion events on this box logged neither. Allowlisted
                    # (a raw header dump leaks credentials) and the URL's query
                    # is stripped, because Gemini's key rides in `?key=`.
                    from prometheus.api.turn_errors import (
                        quota_headers as _quota_headers,
                        redact_url as _redact_url,
                    )

                    _sent_bearer = headers.get("Authorization", "").removeprefix("Bearer ").strip()
                    _body_preview = redact_bearer_preview(response.text, _sent_bearer, limit=500)
                    log.error(
                        "HTTP %d from %s: %s | quota-headers: %s",
                        response.status_code,
                        _redact_url(url),
                        _body_preview,
                        _quota_headers(response) or "(none present)",
                    )
                    if kimi_models.is_moonshot(self.provider_name, self._base_url) and \
                            kimi_models.refuses_a_gone_model(payload["model"], response.status_code, response.text):
                        raise GoneModelError(kimi_models.replacement_text(payload["model"]),
                                             request=response.request, response=response)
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
                    raise_stream_error(chunk, response)

                    # What served this call, as the service names it on every
                    # chunk (WP-X.21 T12a). A cloud alias can resolve to a
                    # dated snapshot; the requested name stays in `model`.
                    served_model = chunk.get("model") or served_model

                    if "usage" in chunk:
                        u = chunk["usage"] or {}
                        input_tokens = u.get("prompt_tokens", 0)
                        output_tokens = u.get("completion_tokens", 0)
                        cached_input, cache_write = _parse_cache_usage(u)

                    for choice in chunk.get("choices", []):
                        if choice.get("finish_reason") and finish_reason is None and accumulated_tool_calls:
                            _last = accumulated_tool_calls[max(accumulated_tool_calls)]
                            call_before_finish = (str(_last["id"]), _last["function"]["arguments"])
                        finish_reason = choice.get("finish_reason") or finish_reason
                        delta = choice.get("delta", {})

                        text = delta.get("content") or ""
                        if text:
                            accumulated_text += text
                            yield ApiTextDeltaEvent(text=text)

                        # #333: reasoning channel — accumulated, never a
                        # text delta; thinking is not the reply. Newer vLLM
                        # streams thinking in "reasoning" rather than "reasoning_content".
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
        # A cut call whose JSON the SERVER closed. vLLM ends a stream by adding
        # what its partial-JSON parser is missing, so a write_file call cut in
        # the middle of a file arrives as valid JSON holding half of it, and
        # 0.11 reports it as "tool_calls". It is one when the reply hit the
        # limit and the arguments only became readable in the chunk that ended
        # it. A cloud's token count can include thinking its cap leaves out, so
        # the count is believed on the owner's own servers only.
        at_limit = finish_reason in OUTPUT_LIMIT_STOPS or (
            output_tokens >= payload["max_tokens"] and self.is_own_server())
        if at_limit and call_before_finish is not None:
            cut_id, cut_arguments = call_before_finish
            if not reads_as_object(cut_arguments) and cut_id not in unreadable:
                unreadable = (*unreadable, cut_id)

        yield ApiMessageCompleteEvent(
            message=final_message,
            usage=UsageSnapshot(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input,
                cache_write_tokens=cache_write,
            ),
            stop_reason=finish_reason,
            dropped_malformed=dropped_malformed,
            unreadable_tool_calls=unreadable,
            unreadable_targets=_unreadable_targets(final_choice, unreadable),
            served_model=served_model,
        )
