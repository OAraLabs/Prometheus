"""LLMCallEnvelope — shared invocation envelope for autonomous subsystems.

Replaces the per-subsystem ``_call_model`` pattern that silently swallowed
a ``ValidationError`` for an unknown duration before it was surfaced by
PR #1 / ``ed8f1a6``. See ``docs/audits/SILENT-FAILURE-AUDIT.md`` (PR #2).

The envelope owns three responsibilities that every autonomous LLM caller
needs:

1. **Correct message-shape construction.** Callers pass a raw ``prompt:
   str``; the envelope wraps it in
   ``ConversationMessage(role="user", content=[TextBlock(text=prompt)])``.
   The bug shape from ``ed8f1a6`` — passing ``content=prompt`` (a string)
   to a field that wants ``list[ContentBlock]`` — becomes structurally
   impossible at the call site.

2. **Failure surfacing.** Every exception is written to
   ``telemetry.silent_failures`` before the configured ``on_failure``
   policy decides whether to re-raise (default), log-only, or
   return-none. The original log message is preserved.

3. **Liveness telemetry.** Every successful call writes a
   ``subsystem_runs`` row with duration, output size, and a summary so
   ``/health`` can answer "is this subsystem actually running?"

4. **Prompt redaction (X.37).** ``call()`` redacts token shapes in the prompt
   before it leaves the process. Its callers are the learning loop and other
   background subsystems, which build prompts from conversation text and
   tool traces and never need a credential to do their job. A caller that
   summarises the LIVE conversation — the context compactor, whose summary
   replaces turns the model is still working from — passes
   ``redact_prompts=False``. ``stream()`` is the agent's own turn and is never
   redacted: a token the user pasted for the agent to use must reach it.

Usage::

    envelope = LLMCallEnvelope(
        subsystem="skill_creator",
        telemetry=telemetry_store,        # ToolCallTelemetry | None
        on_failure="raise",               # "raise" | "log_only" | "return_none"
    )
    text = await envelope.call(
        provider=self._provider,
        model=self._model,
        prompt=prompt,
        max_tokens=1024,
        operation="generate_skill",
    )

Why three on_failure modes? The migration from existing ``_call_model``
helpers maps cleanly:

- ``"raise"`` (default) — for future code. Lets the caller decide how to
  recover, instead of silently degrading.
- ``"return_none"`` — preserves the legacy ``maybe_create`` /
  ``maybe_refine_loaded`` contract that returns ``None`` / ``False`` on
  failure. The telemetry row still lands; the caller just doesn't see
  the exception.
- ``"log_only"`` — for emit-on-success paths where the caller intends to
  fall through. Effectively re-raises ``None`` then continues.

The point is that *failure is always observable* in telemetry.db. The
caller-visible behaviour stays compatible with the legacy contract.

The policy covers a failed call, never a cancelled one: a Stop
(``CancelledError``, ``KeyboardInterrupt``) re-raises under every mode.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator, Literal

if TYPE_CHECKING:
    from prometheus.engine.messages import ConversationMessage
    from prometheus.providers.base import (
        ApiMessageRequest,
        ApiStreamEvent,
        ModelProvider,
    )
    from prometheus.telemetry.tracker import ToolCallTelemetry

log = logging.getLogger(__name__)


OnFailure = Literal["raise", "log_only", "return_none"]


class LLMCallShapeError(TypeError):
    """Raised when a caller hands the envelope a malformed message list.

    Specifically: a ``ConversationMessage`` whose ``content`` is not a
    ``list[ContentBlock]``. The pydantic schema catches this at
    construction time; this exception type lets the envelope surface
    the same bug explicitly when it's handed a pre-built message list
    (the path some tests exercise).

    Named for ed8f1a6 — the original ValidationError shape that hid
    inside ``except Exception: log.exception(...)``.
    """


@dataclass
class LLMCallResult:
    """What :meth:`LLMCallEnvelope.call` returns when ``on_failure='log_only'``.

    On success: ``text`` populated, ``error`` is ``None``.
    On failure (log_only): ``text`` is ``""``, ``error`` is the exception.
    Callers that want a plain string should use ``on_failure="return_none"``
    (returns ``str | None``) instead.
    """

    text: str
    error: BaseException | None
    duration_ms: float


#: A Stop, not a failure: the task was cancelled (a user's Stop, a shutdown)
#: or the process was interrupted. Live, 13 of the 849 ``silent_failures`` rows
#: were exactly this. The round still gets its run row, as ``partial``.
_CANCELLATION = (asyncio.CancelledError, KeyboardInterrupt)


def _cancel_summary(exc: BaseException) -> dict[str, Any]:
    return {"reason": "cancelled", "exception_type": type(exc).__name__}


def _failure_summary(exc: BaseException) -> dict[str, Any]:
    """What a failed LLM call should leave behind in ``subsystem_runs`` (#321).

    This row used to carry ``{"exception_type": "HTTPStatusError"}`` and nothing
    else. Three real quota-exhaustion events against a flat-plan host sit in the
    database under exactly that summary, and it answers none of the questions
    anyone actually had: not the status, not the provider, not what the
    classifier made of it — and the classifier's answer IS the decision, because
    the fallback fires only on a terminal kind.

    The journal held slightly more, but the journal is unstructured, ages out,
    and cannot be queried by session. The durable row is the one that survives.

    Never raises: a diagnostic that can fail the write it decorates is worse
    than no diagnostic.
    """
    out: dict[str, Any] = {"exception_type": type(exc).__name__}
    try:
        from prometheus.api.turn_errors import classify_turn_error, quota_headers

        detail = classify_turn_error(exc)
        for key in ("kind", "status", "provider"):
            value = detail.get(key)
            if value is None:
                continue
            # `provider` is never empty — it falls back to the literal "the
            # model provider" so the user-facing HINT reads as a sentence.
            # That is a placeholder, and storing it in a durable row is noise
            # shaped like data: a later query for "which provider failed"
            # would get a string that names nothing. Absent is the honest
            # record, and matches how the same field is treated in
            # fallback.py, where the never-empty fallback made `or model`
            # dead code.
            if key == "provider" and value == "the model provider":
                continue
            out[key] = value
        response = getattr(exc, "response", None)
        if response is not None:
            headers = quota_headers(response)
            if headers:
                out["quota_headers"] = headers
    except Exception:  # noqa: BLE001 — diagnostics must not raise
        pass
    return out


class LLMCallEnvelope:
    """Shared LLM invocation envelope. See module docstring."""

    def __init__(
        self,
        subsystem: str,
        telemetry: "ToolCallTelemetry | None" = None,
        *,
        on_failure: OnFailure = "raise",
        redact_prompts: bool = True,
    ) -> None:
        if on_failure not in ("raise", "log_only", "return_none"):
            raise ValueError(
                f"on_failure must be one of 'raise' | 'log_only' | 'return_none' "
                f"(got {on_failure!r})"
            )
        self._subsystem = subsystem
        self._telemetry = telemetry
        self._on_failure = on_failure
        self._redact_prompts = redact_prompts
        # The subsystem_runs id of the usage row the most recent ``stream()``
        # wrote (telemetry v2, WP-X.54 T-3): a ``responses`` row links to its
        # round's ``loop_round`` row by it (ruling 1). None until a stream has
        # written one, and reset when the next stream starts. Read it from the
        # task that drove the stream, after the stream ended; the agent loop
        # makes one envelope per run, so concurrent turns never share it.
        self.last_run_id: str | None = None

    # ------------------------------------------------------------------
    # Primary entry point
    # ------------------------------------------------------------------

    async def call(
        self,
        *,
        provider: "ModelProvider",
        model: str,
        prompt: str,
        cut_before_answer: str | None = None,
        max_tokens: int = 2048,
        operation: str = "_call_model",
        context: dict[str, Any] | None = None,
        session_id: str | None = None,
        side_call: bool = True,
    ) -> Any:
        """Invoke the model and return concatenated text on success.

        Return type depends on ``on_failure`` mode:
          - ``"raise"``       — returns ``str`` on success; raises on failure.
          - ``"return_none"`` — returns ``str | None`` (None on failure).
          - ``"log_only"``    — returns :class:`LLMCallResult` always.

        A Stop (``CancelledError``, ``KeyboardInterrupt``) is not a failure and
        always propagates, under every mode, after its ``partial`` run row.

        ``cut_before_answer`` is returned in place of ``""`` when the output
        limit stopped the reply before its first word (a model that thinks
        first can spend all of it): no answer, which a caller that reads an
        empty reply as an answer has to tell apart.

        ``operation`` is recorded on both success and failure telemetry
        so a subsystem can distinguish "generate_skill" from "refine_skill"
        when multiple call paths share an envelope.

        ``session_id`` is the conversation the call serves, for the row's
        column (WP-X.21 T10); None for a call that serves none. Descriptive
        only, like every telemetry session id.

        ``side_call=False`` is for a caller whose model is there to think (the
        escalation teacher); every other call is a short one that asks the
        model not to (``ApiMessageRequest.side_call``).
        """
        from prometheus.engine.messages import ConversationMessage, TextBlock
        from prometheus.providers.base import (
            ApiMessageCompleteEvent,
            ApiMessageRequest,
            ApiTextDeltaEvent,
        )

        if self._redact_prompts:
            from prometheus.security.log_redaction import redact_secrets

            prompt = redact_secrets(prompt)

        # Build the request with the canonically correct content shape.
        # This is the structural barrier against ed8f1a6 — there is no
        # call site that can pass `content=prompt`.
        #
        # Side calls (memory extraction, summarization, curation, synthesis,
        # titles) never offer tools and expect plain text or non-tool JSON.
        # Setting suppress_tools=True and tool_choice="none" ensures local
        # providers (LlamaCppProvider) drop the boot tool-calling GBNF grammar
        # instead of constraining `{...}` outputs into fake tool calls.
        request = ApiMessageRequest(
            model=model,
            messages=[
                ConversationMessage(
                    role="user",
                    content=[TextBlock(text=prompt)],
                )
            ],
            max_tokens=max_tokens,
            suppress_tools=True,
            tool_choice="none",
            side_call=side_call,
        )

        # PAUSE EVERYTHING (engine/pause.py): no side model call while paused (titles, compaction, extraction, the
        # curator, synthesis). Not a failure of the call, so no silent_failures row; the caller's own policy decides
        # what it gets back.
        from prometheus.engine import pause as _pause
        from prometheus.engine.tool_context import (
            BotBudgetMeterUnavailableError,
            wrap_provider_for_bot_budget,
        )

        if (_paused := _pause.current()) is not None:
            log.info("%s.%s: not called, Prometheus is paused", self._subsystem, operation)
            if self._on_failure == "raise":
                raise _pause.Paused(_paused)
            if self._on_failure == "return_none":
                return None
            return LLMCallResult(text="", error=_pause.Paused(_paused), duration_ms=0.0)

        try:
            provider = wrap_provider_for_bot_budget(provider, session_id=session_id)
        except BotBudgetMeterUnavailableError as exc:
            log.warning("%s.%s: %s", self._subsystem, operation, exc)
            if self._on_failure == "raise":
                raise
            if self._on_failure == "return_none":
                return None
            return LLMCallResult(text="", error=exc, duration_ms=0.0)
        started = time.time()
        text_parts: list[str] = []
        usage = None
        stop_reason: str | None = None
        try:
            async for event in provider.stream_message(request):
                if isinstance(event, ApiTextDeltaEvent):
                    text_parts.append(event.text)
                elif isinstance(event, ApiMessageCompleteEvent):
                    usage = event.usage
                    stop_reason = event.stop_reason
        except BaseException as exc:  # noqa: BLE001 — we re-raise per policy
            duration_ms = (time.time() - started) * 1000.0
            if isinstance(exc, _CANCELLATION):
                # A Stop is not a failure: no silent_failures row, no traceback.
                # Nor is it this call's to absorb, whatever ``on_failure`` says:
                # a coroutine that catches CancelledError and returns is never
                # cancelled again (3.11+), so returning None here swallowed a
                # user's Stop — the compactor's summarizer, then the turn's own
                # model call, ran on.
                self._record_cancelled(operation, exc, duration_ms, model, provider,
                                       session_id=session_id)
                log.info("%s.%s: LLM call cancelled", self._subsystem, operation)
                raise
            else:
                self._record_failure(operation, exc, context, duration_ms, model, provider,
                                     session_id=session_id)
                log.exception(
                    "%s.%s: LLM call failed (on_failure=%s)",
                    self._subsystem, operation, self._on_failure,
                )
            if self._on_failure == "raise":
                raise
            if self._on_failure == "return_none":
                return None
            # log_only
            return LLMCallResult(text="", error=exc, duration_ms=duration_ms)

        text = "".join(text_parts)
        duration_ms = (time.time() - started) * 1000.0
        self._record_success(operation, text, duration_ms, context, model, provider,
                             usage=usage, session_id=session_id)
        if cut_before_answer is not None and not text.strip():
            from prometheus.providers.base import OUTPUT_LIMIT_STOPS

            spent = getattr(usage, "output_tokens", 0) or 0
            if stop_reason in OUTPUT_LIMIT_STOPS or spent >= max_tokens:
                text = cut_before_answer
        if self._on_failure == "log_only":
            return LLMCallResult(text=text, error=None, duration_ms=duration_ms)
        return text

    # ------------------------------------------------------------------
    # Streaming entry point (SPRINT-loop-envelope, F1)
    # ------------------------------------------------------------------

    async def stream(
        self,
        *,
        provider: "ModelProvider",
        request: "ApiMessageRequest",
        operation: str = "loop_round",
        round_index: int | None = None,
        session_id: str | None = None,
    ) -> "AsyncIterator[ApiStreamEvent]":
        """Pass a caller-built request through the provider, observing only.

        The streaming sibling of :meth:`call`, added so the agent loop —
        whose call shape (full message history, tool schemas, streamed
        tool-use events) ``call()`` cannot host — runs inside the envelope
        like every other ``_call_model`` path (bakeoff finding F1).

        Contract (behavior preservation is the point):

        - The ``request`` is handed to ``provider.stream_message``
          **by reference, unmodified** — the envelope never builds or
          rewrites payloads on this path.
        - Every event is yielded through **unchanged, by identity**.
        - Exceptions re-raise **always** — the loop owns recovery, so the
          constructor's ``on_failure`` policy deliberately does not apply
          here. Before re-raising, the failure lands in
          ``telemetry.silent_failures`` + a failed ``subsystem_runs`` row.
          ``GeneratorExit`` is NOT recorded as a failure: it is the
          generator-protocol close signal (consumer stopped iterating), not a
          model failure. Neither is a Stop (``CancelledError``,
          ``KeyboardInterrupt``): no ``silent_failures`` row, and the round's
          run row is ``partial`` with ``{"reason": "cancelled"}``.
        - A stream that ends without an ``ApiMessageCompleteEvent`` records
          a failed row (``empty_stream``) and returns normally — the loop's
          own "stream finished without a final message" error stays the
          caller-visible behavior, unchanged.
        - On completion, one ``subsystem_runs`` row records the
          ``UsageSnapshot`` tokens, duration, round index, session id,
          model id, and the EFFECTIVE thinking flag for the call
          (what the client says it asked for, when it says; else
          ``request.suppress_thinking`` when set, else the provider's
          configured default; NULL when the provider has no such knob).
        - While paused (engine/pause.py) the provider is never asked: ``Paused`` is raised before anything is
          recorded. Session titles and conversation summaries stream through here from background tasks a pause
          does not cancel; a turn's own rounds are also stopped at run_loop's round check.
        """
        from prometheus.engine import pause as _pause
        from prometheus.providers.base import ApiMessageCompleteEvent

        if (_paused := _pause.current()) is not None:
            log.info("%s.%s: not called, Prometheus is paused", self._subsystem, operation)
            raise _pause.Paused(_paused)

        from prometheus.engine.tool_context import wrap_provider_for_bot_budget

        provider = wrap_provider_for_bot_budget(provider, session_id=session_id)

        # Effective thinking flag — record what was actually sent.
        # ApiMessageRequest.suppress_thinking (None = provider default)
        # resolves against the provider's configured default the same way
        # LlamaCppProvider._effective_suppress_thinking does. Providers
        # without the knob (stubs, cloud) yield None → NULL in the row.
        suppress = request.suppress_thinking
        if suppress is None:
            suppress = getattr(provider, "_suppress_thinking", None)
        thinking: bool | None = None if suppress is None else not suppress

        self.last_run_id = None
        started = time.time()
        usage_in: int | None = None
        usage_out: int | None = None
        usage_cached: int | None = None
        usage_cache_write: int | None = None
        stop_reason: str | None = None
        dropped_malformed = 0
        complete_seen = False
        empty_content = False
        served_model: str | None = None

        try:
            async for event in provider.stream_message(request):
                if isinstance(event, ApiMessageCompleteEvent):
                    complete_seen = True
                    if event.usage is not None:
                        usage_in = event.usage.input_tokens
                        usage_out = event.usage.output_tokens
                        # None-safe: providers that report no cache info leave
                        # these None, which is stored as NULL (distinct from 0).
                        usage_cached = getattr(event.usage, "cached_input_tokens", None)
                        usage_cache_write = getattr(event.usage, "cache_write_tokens", None)
                    stop_reason = event.stop_reason
                    dropped_malformed = getattr(event, "dropped_malformed", 0)
                    served_model = getattr(event, "served_model", None)
                    if getattr(event, "thinking_asked", None) is not None:
                        thinking = event.thinking_asked
                    msg = event.message
                    empty_content = not (
                        (msg.text or "").strip() or msg.tool_uses
                    )
                yield event
        except GeneratorExit:
            # Consumer closed the stream — protocol signal, not a failure.
            raise
        except _CANCELLATION as exc:
            # A Stop: the user stopped the turn (the WS interrupt cancels its
            # task) or the daemon is shutting down. Not a failure, so no
            # silent_failures row; the round's run row says "partial".
            self.last_run_id = self._record_usage_row(
                operation=operation,
                outcome="partial",
                duration_ms=(time.time() - started) * 1000.0,
                summary=_cancel_summary(exc),
                input_tokens=usage_in,
                output_tokens=usage_out,
                cached_input_tokens=usage_cached,
                cache_write_tokens=usage_cache_write,
                round_index=round_index,
                session_id=session_id,
                model=request.model,
                thinking=thinking,
                provider=provider,
            )
            raise
        except BaseException as exc:  # noqa: BLE001 — observed, then re-raised
            duration_ms = (time.time() - started) * 1000.0
            # Not _record_failure: that helper also writes its own failed
            # run row (the call() shape), which would double-count here.
            if self._telemetry is not None:
                try:
                    self._telemetry.record_silent_failure(
                        subsystem=self._subsystem,
                        operation=operation,
                        exc=exc,
                        context={"round_index": round_index,
                                 "session_id": session_id,
                                 "model": request.model},
                    )
                except Exception:
                    log.debug(
                        "LLMCallEnvelope.stream: silent-failure write failed",
                        exc_info=True,
                    )
            self.last_run_id = self._record_usage_row(
                operation=operation,
                outcome="failed",
                duration_ms=duration_ms,
                summary=_failure_summary(exc),
                input_tokens=usage_in,
                output_tokens=usage_out,
                cached_input_tokens=usage_cached,
                cache_write_tokens=usage_cache_write,
                round_index=round_index,
                session_id=session_id,
                model=request.model,
                thinking=thinking,
                provider=provider,
            )
            raise

        duration_ms = (time.time() - started) * 1000.0
        if not complete_seen:
            self.last_run_id = self._record_usage_row(
                operation=operation,
                outcome="failed",
                duration_ms=duration_ms,
                summary={"reason": "empty_stream"},
                input_tokens=None,
                output_tokens=None,
                round_index=round_index,
                session_id=session_id,
                model=request.model,
                thinking=thinking,
                provider=provider,
            )
            return

        summary: dict[str, Any] = {}
        if stop_reason is not None:
            summary["stop_reason"] = stop_reason
        if dropped_malformed:
            summary["dropped_malformed"] = dropped_malformed
        if empty_content:
            # The collapse-arc shape: a complete event whose message has
            # neither prose nor tool calls. Recorded so it is queryable.
            summary["empty_content"] = True
        if served_model:
            # What the provider says served the round (WP-X.21 T13), beside the
            # row's model, which stays the requested name: a blank config name
            # otherwise leaves the round with no model at all.
            summary["served_model"] = served_model
        self.last_run_id = self._record_usage_row(
            operation=operation,
            outcome="success",
            duration_ms=duration_ms,
            summary=summary or None,
            input_tokens=usage_in,
            output_tokens=usage_out,
            # The success row never passed these (#119 added them to the
            # failure row only), so no row ever held a cache count (WP-X.21 T6).
            cached_input_tokens=usage_cached,
            cache_write_tokens=usage_cache_write,
            round_index=round_index,
            session_id=session_id,
            model=request.model,
            thinking=thinking,
            provider=provider,
        )

    def _record_usage_row(
        self,
        *,
        operation: str,
        outcome: str,
        duration_ms: float,
        summary: dict[str, Any] | None,
        input_tokens: int | None,
        output_tokens: int | None,
        round_index: int | None,
        session_id: str | None,
        model: str | None,
        thinking: bool | None,
        cached_input_tokens: int | None = None,
        cache_write_tokens: int | None = None,
        provider: object | None = None,
    ) -> str | None:
        """Best-effort ``subsystem_runs`` write with the F1 usage columns.

        Returns the row's id, or None when nothing was written.

        ``provider`` is the LIVE provider that served (or failed to serve) this
        call, and it is here for one reason: it is the only thing that knows
        which HOST the tokens were spent against. Resolving that later, from
        configuration, answers a different question — "where would this model go
        if it were called now" — and that answer changes under history's feet.

        The host itself goes no further than the classification: what lands on
        the row is the MODE. See ``telemetry/cost.billing_host_of``.
        """
        if self._telemetry is None:
            return None
        billing_mode, billing_marker = self._billing_of(model, provider)
        provider_id, plan_id = self._route_of(provider)
        try:
            return self._telemetry.record_run(
                subsystem=self._subsystem,
                operation=operation,
                outcome=outcome,
                duration_ms=duration_ms,
                summary=summary,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                cache_write_tokens=cache_write_tokens,
                round_index=round_index,
                session_id=session_id,
                model=model,
                thinking=thinking,
                billing_mode=billing_mode,
                billing_marker=billing_marker,
                provider_id=provider_id,
                plan_id=plan_id,
            )
        except Exception:
            log.debug(
                "LLMCallEnvelope: usage-row write failed for %s.%s",
                self._subsystem, operation,
                exc_info=True,
            )
            return None

    # ------------------------------------------------------------------
    # Explicit message-shape validator (used by tests + future callers)
    # ------------------------------------------------------------------

    @staticmethod
    def validate_messages(messages: "list[ConversationMessage]") -> None:
        """Raise :class:`LLMCallShapeError` if any message has the ed8f1a6 shape.

        The :class:`ConversationMessage` pydantic schema already catches
        this at construction time, but tests want a path that surfaces
        the bug explicitly without depending on pydantic's error text.
        """
        from prometheus.engine.messages import (
            ConversationMessage,
            TextBlock,
            ToolResultBlock,
            ToolUseBlock,
        )

        # `ContentBlock` is an Annotated Union with a discriminator —
        # isinstance() against it fails. Use the concrete types directly.
        _valid_block_types = (TextBlock, ToolUseBlock, ToolResultBlock)

        for i, msg in enumerate(messages):
            if not isinstance(msg, ConversationMessage):
                raise LLMCallShapeError(
                    f"messages[{i}] is {type(msg).__name__}, "
                    f"expected ConversationMessage"
                )
            content = msg.content
            if isinstance(content, str):
                raise LLMCallShapeError(
                    f"messages[{i}].content is a str — this is the ed8f1a6 "
                    f"shape. ConversationMessage.content must be "
                    f"list[ContentBlock]. Wrap your prompt: "
                    f"`content=[TextBlock(text=prompt)]`."
                )
            if not isinstance(content, list):
                raise LLMCallShapeError(
                    f"messages[{i}].content must be list[ContentBlock], "
                    f"got {type(content).__name__}"
                )
            for j, block in enumerate(content):
                if not isinstance(block, _valid_block_types):
                    raise LLMCallShapeError(
                        f"messages[{i}].content[{j}] is "
                        f"{type(block).__name__}, expected a ContentBlock "
                        f"subclass (TextBlock / ToolUseBlock / ToolResultBlock)"
                    )

    # ------------------------------------------------------------------
    # Internal — telemetry writes are best-effort, never raise
    # ------------------------------------------------------------------

    def _billing_of(
        self, model: str | None, provider: object | None
    ) -> tuple[str | None, str | None]:
        """(billing_mode, billing_marker) for a row about to be written.

        Here rather than inline because THREE writers need it and only one of
        them had it. `stream()` writes the full row; `call()` routes to the two
        abbreviated writers below, which is the same split that left the six
        call()-based subsystems with ~12,900 rows carrying no `model` (see the
        comment in `_record_failure`). Stamping only `stream()` would have
        recreated that asymmetry one column over, and this time it would have
        been invisible: an unstamped row is indistinguishable from one written
        before the column existed.

        The marker (#468) travels with the mode so the two are always computed
        together and can never disagree — a row stamped `subscription` with no
        marker, or a marker with no mode, would be a half-evidence. See
        ``telemetry/cost.billing_stamp_full``.
        """
        if provider is None:
            return None, None
        from prometheus.telemetry.cost import billing_stamp_full

        return billing_stamp_full(model, provider)

    def _route_of(self, provider: object | None) -> tuple[str | None, str | None]:
        """(provider id, plan id) for a row about to be written.

        Stamped beside the billing mode by every writer that stamps the mode, and
        for the same reason: from the provider object this call actually went
        through (the fallback's own provider on a degraded round, the override's
        on a hosted route), never from configuration read later. Ids only — the
        endpoint is matched to a plan id and dropped. See
        ``telemetry/cost.provider_plan_stamp``.
        """
        if provider is None:
            return None, None
        from prometheus.telemetry.cost import provider_plan_stamp

        return provider_plan_stamp(provider)

    def _record_failure(
        self,
        operation: str,
        exc: BaseException,
        context: dict[str, Any] | None,
        duration_ms: float,
        model: str | None = None,
        provider: object | None = None,
        *,
        session_id: str | None = None,
    ) -> None:
        # THE ASYMMETRY, and why the fix is here and not at the call sites.
        #
        # This envelope has TWO telemetry paths. ``stream()`` writes the full
        # row and passes ``model=request.model``; ``call()`` routes here, and
        # these two helpers wrote an abbreviated row with no model at all. So
        # ``agent_loop`` — which uses stream() — had 7,973 rows and ZERO empty
        # labels, while the six subsystems that use call()
        # (memory_extractor, knowledge_synth, skill_refiner, skill_creator,
        # context_compactor, curator) had 100%% empty, ~12,900 rows.
        #
        # It was never the callers: every one of them already passes ``model``
        # to call(). It simply stopped here. Threading it through is the whole
        # fix, and it belongs at this layer because this is the layer that
        # dropped it.
        #
        # Its own change came (WP-X.21 T10): the success row now carries the
        # completion's input/output tokens and cache counts, and both rows the
        # caller's session_id. round_index and thinking stay stream()'s: a
        # call() has no rounds, and no caller sets the thinking knob.

        if self._telemetry is None:
            return
        # Bound ONCE, not two subscripts: _billing_of classifies from the live
        # provider, and calling it twice could in principle return two answers
        # if the provider's base_url moved between them — a mode and a marker
        # from different instants. One call, one tuple, one row.
        billing_mode, billing_marker = self._billing_of(model, provider)
        provider_id, plan_id = self._route_of(provider)
        try:
            self._telemetry.record_silent_failure(
                subsystem=self._subsystem,
                operation=operation,
                exc=exc,
                context=context,
            )
            self._telemetry.record_run(
                subsystem=self._subsystem,
                operation=operation,
                outcome="failed",
                duration_ms=duration_ms,
                summary=_failure_summary(exc),
                model=model,
                billing_mode=billing_mode,
                billing_marker=billing_marker,
                provider_id=provider_id,
                plan_id=plan_id,
                session_id=session_id,
            )
        except Exception:
            log.debug(
                "LLMCallEnvelope: telemetry write failed for "
                "%s.%s — failure was still surfaced via on_failure=%s",
                self._subsystem, operation, self._on_failure,
                exc_info=True,
            )

    def _record_cancelled(
        self,
        operation: str,
        exc: BaseException,
        duration_ms: float,
        model: str | None = None,
        provider: object | None = None,
        *,
        session_id: str | None = None,
    ) -> None:
        """call()'s row for a Stop: a ``partial`` run, no ``silent_failures`` row."""
        if self._telemetry is None:
            return
        billing_mode, billing_marker = self._billing_of(model, provider)
        provider_id, plan_id = self._route_of(provider)
        try:
            self._telemetry.record_run(
                subsystem=self._subsystem,
                operation=operation,
                outcome="partial",
                duration_ms=duration_ms,
                summary=_cancel_summary(exc),
                model=model,
                billing_mode=billing_mode,
                billing_marker=billing_marker,
                provider_id=provider_id,
                plan_id=plan_id,
                session_id=session_id,
            )
        except Exception:
            log.debug(
                "LLMCallEnvelope: cancel telemetry write failed for %s.%s",
                self._subsystem, operation,
                exc_info=True,
            )

    def _record_success(
        self,
        operation: str,
        text: str,
        duration_ms: float,
        context: dict[str, Any] | None,
        model: str | None = None,
        provider: object | None = None,
        *,
        usage: Any = None,
        session_id: str | None = None,
    ) -> None:
        if self._telemetry is None:
            return
        # Bound once, same reason as _record_failure.
        billing_mode, billing_marker = self._billing_of(model, provider)
        provider_id, plan_id = self._route_of(provider)
        try:
            summary = {"output_chars": len(text)}
            if context:
                summary["context"] = context
            self._telemetry.record_run(
                subsystem=self._subsystem,
                operation=operation,
                outcome="success",
                duration_ms=duration_ms,
                summary=summary,
                model=model,
                billing_mode=billing_mode,
                billing_marker=billing_marker,
                provider_id=provider_id,
                plan_id=plan_id,
                input_tokens=getattr(usage, "input_tokens", None),
                output_tokens=getattr(usage, "output_tokens", None),
                cached_input_tokens=getattr(usage, "cached_input_tokens", None),
                cache_write_tokens=getattr(usage, "cache_write_tokens", None),
                session_id=session_id,
            )
        except Exception:
            log.debug(
                "LLMCallEnvelope: success telemetry write failed for %s.%s",
                self._subsystem, operation,
                exc_info=True,
            )
