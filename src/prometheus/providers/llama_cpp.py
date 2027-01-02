"""LlamaCppProvider — connects to llama-server's OpenAI-compatible API.

Target: llama-server at http://localhost:8080 (or any base_url you configure).

Differences from StubProvider:
  - Accepts an optional GBNF grammar string for constrained decoding
  - Sets model to "local" when not specified (llama-server ignores the model field)
  - Passes grammar via the `grammar` request field when provided
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator
from uuid import uuid4

import httpx

from prometheus.user_agent import with_user_agent
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.openrouter_attribution import with_openrouter_attribution
from prometheus.providers.retry import stream_with_retry
from prometheus.providers.stream_errors import raise_stream_error
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiStreamEvent,
    ApiTextDeltaEvent,
    ModelProvider,
)
from prometheus.providers.registry import provider_base_url
from prometheus.providers.thinking import SWITCHED_ON, room_for, saw_thinking, server_key, wanted
from prometheus.providers.stub import (
    MAX_RETRIES,
    RETRYABLE_STATUS_CODES,
    _build_openai_messages,
    _parse_assistant_message,
    _unreadable_call_ids,
    _unreadable_targets,
)

log = logging.getLogger(__name__)


# The llama-server unit on the model box runs with
# ``--reasoning-budget-message "[REASONING_BUDGET_EXHAUSTED]"`` — the server
# injects this string into the reasoning stream right before it forces the
# end-of-thinking tag when ``--reasoning-budget N`` runs out. It is the
# deterministic in-band signal that thinking was truncated; if the unit's
# message ever changes, change this constant with it.
REASONING_BUDGET_MARKER = "[REASONING_BUDGET_EXHAUSTED]"


class EmptyCompletionError(RuntimeError):
    """Raised inside the provider to mark an empty-content completion in telemetry.

    Never propagated to callers — we synthesise it solely as the
    ``exc`` argument to ``record_silent_failure`` so the row in
    ``silent_failures`` is type-tagged and findable.
    """


# ---------------------------------------------------------------------------
# TEMPORARY DIAGNOSTIC - Prometheus#355. Remove when that issue is closed.
#
# A local-model turn died with llama.cpp's generic 400 "Failed to tokenize prompt".
# The backend's own log gave the real reason:
#
#     mtmd_tokenize: error: number of media markers in text (1) exceeds number of bitmaps (0)
#
# i.e. the prompt carried one image marker and zero images. Three attempts to reproduce it from
# outside failed (marker in a plain string: 200; marker in an array text part: 200; undecodable
# image: a DIFFERENT 400), so the failing request itself is the missing evidence.
#
# This logs the payload's SHAPE, not the conversation: roles, content kinds, part types, lengths.
# The only raw text it emits is a bounded window either side of a media marker, because "what
# produced this marker" is the entire question. Nothing is logged unless the request already failed.
_MEDIA_MARKER = "<__media__>"


def _describe_payload_for_diagnosis(payload: dict) -> str:
    """Structural summary of a failed request. Shapes and counts, not content."""
    messages = payload.get("messages") or []
    markers = 0
    media_parts = 0
    windows: list[str] = []
    rows: list[str] = []

    def _scan_text(txt: str, where: str) -> int:
        n = txt.count(_MEDIA_MARKER)
        rest = txt
        for _ in range(min(n, 2)):
            i = rest.find(_MEDIA_MARKER)
            if i < 0:
                break
            windows.append("%s: ...%r..." % (where, rest[max(0, i - 120):i + 120]))
            rest = rest[i + len(_MEDIA_MARKER):]
        return n

    for idx, m in enumerate(messages):
        if not isinstance(m, dict):
            rows.append("#%d <%s>" % (idx, type(m).__name__))
            continue
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, str):
            n = _scan_text(content, "msg#%d/%s" % (idx, role))
            markers += n
            desc = "str(%dch%s)" % (len(content), (", %d MARKER" % n) if n else "")
        elif isinstance(content, list):
            parts = []
            for pi, p in enumerate(content):
                if not isinstance(p, dict):
                    parts.append(type(p).__name__)
                    continue
                ptype = p.get("type")
                if ptype == "text":
                    txt = p.get("text") or ""
                    n = _scan_text(txt, "msg#%d/%s/part%d" % (idx, role, pi))
                    markers += n
                    parts.append("text(%dch%s)" % (len(txt), (", %d MARKER" % n) if n else ""))
                else:
                    media_parts += 1
                    url = ""
                    if isinstance(p.get("image_url"), dict):
                        raw = str(p["image_url"].get("url") or "")
                        url = ("[%s...%dch]" % (raw[:24], len(raw))) if raw else "[EMPTY URL]"
                    parts.append("%s%s" % (ptype, url))
            desc = "[" + ", ".join(parts) + "]"
        elif content is None:
            desc = "None"
        else:
            desc = type(content).__name__
        extra = ""
        if m.get("tool_calls"):
            extra += " tool_calls=%d" % len(m["tool_calls"])
        if m.get("tool_call_id"):
            extra += " IS_TOOL_RESULT"
        rows.append("#%d %s %s%s" % (idx, role, desc, extra))

    head = "messages=%d media_markers_in_text=%d media_parts=%d tools=%d" % (
        len(messages), markers, media_parts, len(payload.get("tools") or []))
    body = " | ".join(rows)
    tail = ""
    if windows:
        tail = "\n  marker context: " + "\n  marker context: ".join(windows)
    return "%s\n  %s%s" % (head, body, tail)


class LlamaCppProvider(ModelProvider):
    """OpenAI-compatible provider targeting llama-server.

    Usage:
        provider = LlamaCppProvider(base_url="http://localhost:8080")
        async for event in provider.stream_message(request):
            ...

    With constrained grammar:
        provider = LlamaCppProvider(
            base_url="http://localhost:8080",
            grammar=enforcer.generate_grammar(tool_schemas),
        )
    """

    provider_name = "llama_cpp"

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        timeout: float = 120.0,
        grammar: str | None = None,
        suppress_thinking: bool = True,
        api_key: str | None = None,
    ) -> None:
        # .rstrip here too: an address that is not text (a blank or a list in the config) is refused, not guessed at.
        self._base_url = provider_base_url("llama_cpp", base_url.rstrip("/"))
        # A server started with --api-key: the key goes out as a bearer token on every request this provider
        # makes (completions and every /props and /v1/models probe). None for an open server, which then gets no
        # Authorization header at all. Held only in this header map, never logged.
        self._auth: dict[str, str] = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout = timeout
        self._grammar = grammar
        # When True (the default), every completion sends BOTH
        # chat_template_kwargs.thinking=False and .enable_thinking=False so
        # whichever toggle the loaded model's chat template responds to gets
        # suppressed. Gemma's template responds to ``thinking``, Qwen's
        # responds to ``enable_thinking`` — sending both is model-agnostic.
        # Overridable per call via ApiMessageRequest.suppress_thinking.
        # Backstory: gemma4-26b's default template hard-codes a thought-channel
        # prefill that, with no flag set, makes the model burn its whole
        # token budget thinking and emit empty ``content`` — silently
        # breaking the daily briefing, the memory extractor, and a large
        # share of tool calls until this knob shipped.
        self._suppress_thinking = suppress_thinking
        self.detected_model: str | None = None
        self.server_context_size: int | None = None
        # What K/V cache quantisation the server is running, once probed.
        # None until detect_kv_cache_types() runs, and "unknown" is a real
        # answer it can return — see that method.
        self.server_kv_cache: dict[str, Any] | None = None
        # force-search (IGNITION): the grammar SOURCE — the enforcer + tool
        # schemas the boot grammar was generated from — so per-call
        # required/{tool:X} grammars are derived through the SAME generate
        # path (never a string hack on the boot grammar). Wired at the boot
        # sites right after set_grammar(); absent => required/{tool} fail loud.
        self._grammar_enforcer: Any | None = None
        self._grammar_tool_schemas: list[dict[str, Any]] | None = None
        self._derived_grammars: dict[str, str] = {}  # "required" | "tool:<name>"

    @property
    def has_grammar(self) -> bool:
        """True when a GBNF grammar is wired onto this provider instance."""
        return bool(self._grammar)

    async def verify_thinking_suppression(self) -> tuple[str, str]:
        """Measure whether ``suppress_thinking`` ACTUALLY suppresses thinking.

        Returns ``(status, detail)`` where status is one of
        ``supported`` / ``unsupported`` / ``moot`` / ``unknown``.

        ⚠ WHY THIS EXISTS. The knob is a template kwarg, and a chat template
        that does not recognise the key ignores it in silence — the server
        returns 200, the completion looks normal, and the reasoning channel
        runs anyway, eating the output budget. Nothing anywhere reported
        that. It was not readable from the code (the payload is built three
        call-frames from the config key), not from the config (the key is
        just ``true``), and not from the logs (there were none). On
        2026-08-17 that gap produced a confidently WRONG root-cause report:
        a probe of ``{"thinking": false}`` alone — a payload this provider
        never sends — was read as proof the flag was inert, when the real
        payload sends ``enable_thinking`` alongside it and works.

        That error is the specification for this method:

        * IT SENDS THE REAL PAYLOAD. The body comes from
          ``_build_request_payload`` — the same builder the agent loop uses —
          so the probe can never test a payload production does not send.
          Hand-writing the body here would rebuild the exact mistake.
        * IT RUNS A CONTROL. Empty ``reasoning_content`` alone cannot tell
          "suppression worked" from "this model never reasons". The control
          call (suppression OFF) separates them, so the log line can state
          which is true instead of implying the stronger one.
        * A FAILED PROBE IS NOT A PASS. Network error, timeout or a server
          that omits the field yields ``unknown`` — never ``supported``.
          Absence of effect must not read as effect, and that applies to the
          instrument as much as to the flag it measures.

        Returns ``skipped`` when this provider is not configured to suppress
        — the provider is asked, rather than the config re-read. A second
        reader of one setting is how the two drift, and ``suppress_thinking``
        is documented commented-out in the template (absent means true), so a
        fresh ``model_config.get`` here would also have demanded a real
        template key and quietly undone #246.

        Two ~30-token completions, once per boot.
        """

        if not self._suppress_thinking:
            return "skipped", "provider is not configured to suppress thinking"

        async def _one(suppress: bool) -> str | None:
            req = ApiMessageRequest(
                model=self.detected_model or "",
                messages=[ConversationMessage(
                    role="user",
                    content=[TextBlock(text="Reply with the single word: ready")],
                )],
                max_tokens=64,
                thinking="off" if suppress else "default",
            )
            payload = self._build_request_payload(req)
            payload["stream"] = False
            payload.pop("stream_options", None)
            payload.pop("grammar", None)
            async with httpx.AsyncClient(timeout=30.0, headers=with_user_agent(with_openrouter_attribution(self._base_url, self._auth))) as client:
                resp = await client.post(
                    f"{self._base_url}/v1/chat/completions", json=payload
                )
                resp.raise_for_status()
                msg = (resp.json().get("choices") or [{}])[0].get("message") or {}
            return msg.get("reasoning_content") or ""

        try:
            suppressed = await _one(True)
            control = await _one(False)
        except Exception as exc:
            return "unknown", f"probe call failed ({type(exc).__name__}: {exc})"

        if suppressed is None or control is None:
            return "unknown", "server returned no message object"
        if suppressed.strip():
            return "unsupported", (
                f"the served model emitted {len(suppressed)} chars of "
                f"reasoning WITH suppression requested — the template "
                f"ignores both 'thinking' and 'enable_thinking'"
            )
        if not control.strip():
            return "moot", (
                "the served model emits no reasoning_content either way; "
                "the flag is harmless but is not doing anything"
            )
        return "supported", (
            f"reasoning suppressed (control emitted {len(control)} chars, "
            f"suppressed emitted 0)"
        )

    async def detect_context_size(self) -> int | None:
        """Query the server's actual context size via /props.

        llama.cpp's /props endpoint returns default_generation_settings.n_ctx.
        Returns the context size in tokens, or None if detection fails.
        """
        url = f"{self._base_url}/props"
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=with_user_agent(with_openrouter_attribution(self._base_url, self._auth))) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                props = resp.json()

            dgs = props.get("default_generation_settings", {})
            n_ctx = dgs.get("n_ctx")
            if n_ctx and isinstance(n_ctx, int):
                self.server_context_size = n_ctx
                log.info("Detected server context size: %d tokens", n_ctx)
                return n_ctx

            log.info("Could not read n_ctx from /props")
            return None
        except Exception as exc:
            log.warning("Context size detection failed: %s", exc)
            return None

    # Key spellings checked, in order. llama.cpp names the launch flags
    # --cache-type-k / --cache-type-v and the C fields type_k / type_v; if a
    # build ever publishes them, it will be under one of these. Read several,
    # invent none.
    _KV_KEY_CANDIDATES = (
        ("cache_type_k", "cache_type_v"),
        ("type_k", "type_v"),
        ("kv_cache_type_k", "kv_cache_type_v"),
    )

    async def detect_kv_cache_types(self) -> dict[str, Any]:
        """Record the server's K/V cache quantisation — or that it did not say.

        Prometheus does not launch llama-server, so it cannot SET the cache
        type. It can only record it, and recording it is what makes a gym A/B
        comparing q8_0 against f16 KV attributable after the fact: without
        provenance the two arms are indistinguishable once the run is over.

        MEASURED, NOT ASSUMED. Checked 2026-08-31 against the live endpoint
        (llama.cpp build ``b1-9d57ce456``): ``/props`` does not publish the
        cache types at ANY level — not top-level, not under
        ``default_generation_settings``, not under its ``params`` — and
        ``/slots`` and ``/metrics`` are disabled on that server (HTTP 501), so
        there is no second place to ask. The honest answer today is
        ``"unreported"``.

        It is NOT defaulted to f16, which is the tempting move because f16 is
        llama.cpp's own default. An unrecorded run must stay distinguishable
        from a confirmed-f16 run, exactly as the judge-provenance record
        requires — a plausible default silently converts "we never looked"
        into "we checked and it was f16", and every A/B built on top of that
        inherits the lie.

        Returns ``{"k", "v", "source", "detail"}`` where *source* is:

        ``props``       the server published them; k/v are its values
        ``unreported``  the server answered and has no such field; k/v None
        ``unreachable`` the server could not be asked; k/v None
        """
        url = f"{self._base_url}/props"
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=with_user_agent(with_openrouter_attribution(self._base_url, self._auth))) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                props = resp.json()
        except Exception as exc:
            result = {
                "k": None, "v": None, "source": "unreachable",
                "detail": f"{type(exc).__name__}: {exc}",
            }
            log.warning("KV cache type detection failed: %s", exc)
            self.server_kv_cache = result
            return result

        # Top-level first, then the two nested scopes llama.cpp uses for
        # generation settings. A dict at each level or nothing.
        dgs = props.get("default_generation_settings")
        dgs = dgs if isinstance(dgs, dict) else {}
        params = dgs.get("params")
        params = params if isinstance(params, dict) else {}
        for scope_name, scope in (
            ("props", props),
            ("props.default_generation_settings", dgs),
            ("props.default_generation_settings.params", params),
        ):
            for k_key, v_key in self._KV_KEY_CANDIDATES:
                k_val, v_val = scope.get(k_key), scope.get(v_key)
                if k_val is None and v_val is None:
                    continue
                result = {
                    "k": str(k_val) if k_val is not None else None,
                    "v": str(v_val) if v_val is not None else None,
                    "source": "props",
                    "detail": f"{scope_name}.{k_key}/{v_key}",
                }
                log.info(
                    "Server KV cache: k=%s v=%s (from %s)",
                    result["k"], result["v"], result["detail"],
                )
                self.server_kv_cache = result
                return result

        result = {
            "k": None, "v": None, "source": "unreported",
            "detail": (
                f"build {props.get('build_info', '?')} publishes no cache "
                "type at /props; not inferred"
            ),
        }
        log.info("Server KV cache: unknown — %s", result["detail"])
        self.server_kv_cache = result
        return result

    async def detect_vision(self) -> bool:
        """Check if llama.cpp was started with --mmproj.

        Three shapes, newest first — current llama-server builds report
        capability under ``modalities``:

            {"modalities": {"vision": true, "audio": false}}   # current
            {"multimodal": true}                               # older
            {"default_generation_settings": {"multimodal": true}}  # oldest

        Reading only the legacy two made this return False *unconditionally*
        on a current server: the live 4090 endpoint (build b7xxx, serving a
        27B) has no ``multimodal`` key at any level, only
        ``modalities: {"vision": false, ...}``. So loading an mmproj would
        have flipped nothing that Prometheus could see — vision would still
        report disabled, and the restart would look like it simply failed.
        Verified against the live /props payload on 2026-08-15.
        """
        try:
            self.can_see = await self._ask_vision()
            self.supports_vision = bool(self.can_see)
            log.info("Vision detection: multimodal=%s (endpoint=%s)",
                     self.supports_vision, self._base_url)
            return self.supports_vision

        except (httpx.HTTPError, httpx.ConnectError) as exc:
            log.warning("Vision detection failed (server unreachable): %s", exc)
            self.supports_vision, self.can_see = False, None
            return False
        except (KeyError, ValueError) as exc:
            log.warning("Vision detection failed (bad response): %s", exc)
            self.supports_vision, self.can_see = False, None
            return False

    async def _ask_vision(self) -> bool | None:
        """What ``/props`` says about vision, in any of the three shapes; None when it says nothing."""
        async with httpx.AsyncClient(timeout=10.0, headers=with_user_agent(with_openrouter_attribution(self._base_url, self._auth))) as client:
            resp = await client.get(f"{self._base_url}/props")
            resp.raise_for_status()
            props = resp.json()
        said = [
            shape[key]
            for shape, key in (
                (props.get("modalities") or {}, "vision"),
                (props, "multimodal"),
                (props.get("default_generation_settings") or {}, "multimodal"),
            )
            if key in shape
        ]
        return any(said) if said else None

    async def can_see_now(self) -> bool | None:
        if self.can_see is False:
            try:
                said = await self._ask_vision()
                self.can_see = False if said is None else said
            except Exception as exc:  # noqa: BLE001 - whatever /props answered, the last answer stands
                log.info("Vision could not be checked again (%s)", exc)
        return self.can_see

    def picture_refused(self) -> None:
        self.can_see = False

    async def detect_tool_template(self, model_name: str | None = None) -> Any:
        """What the served chat template does with tools, from ``/props``.

        llama-server publishes the template it renders (``chat_template``) and
        its own analysis of it (``chat_template_caps``: ``supports_tools``,
        ``supports_tool_calls``, ...). The verdict — an
        ``adapter.tier.ToolTemplate`` — decides the adapter tier for a model
        ``config/model_registry.yaml`` does not list (WP-X.28), and is cached
        on the instance as ``tool_template``. Verified against the /props
        payload recorded from the production server on 2026-09-25
        (``tests/fixtures/parity/tool_calls.trace.json``).

        A server that cannot be asked is a recorded fact (``native=None``),
        never a boot failure. ``model_name`` is unused here — llama-server
        serves one model — and exists so every local provider answers the
        same call.
        """
        from prometheus.adapter.tier import ToolTemplate, classify_template

        url = f"{self._base_url}/props"
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=with_user_agent(with_openrouter_attribution(self._base_url, self._auth))) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                props = resp.json()
        except Exception as exc:  # noqa: BLE001 — unreachable or unparseable: recorded, not fatal
            log.warning("Chat template detection failed (%s): %s", url, exc)
            self.tool_template = ToolTemplate(
                native=None, call_format=None,
                evidence=f"/props could not be read ({type(exc).__name__})",
            )
            return self.tool_template
        props = props if isinstance(props, dict) else {}
        self.tool_template = classify_template(
            chat_template=props.get("chat_template"), caps=props.get("chat_template_caps"),
        )
        log.info("Chat template: %s (endpoint=%s)", self.tool_template.evidence, self._base_url)
        return self.tool_template

    async def detect_loaded_model(self) -> str | None:
        """Query /v1/models to discover the model actually loaded on the server.

        Returns the model id string, or None if the endpoint is unreachable.
        Caches the result in ``self.detected_model``.

        ⚠ LOGS TRANSITIONS ONLY. This used to log at INFO on every call, which
        was harmless when it ran once at boot and became noise the moment it
        started running on an interval. First detection is a transition
        (``None`` -> a name), so the boot line is unchanged; a re-probe that
        agrees with the last answer drops to DEBUG. A model swap on the
        backend is the event worth a line, and it now gets one that says both
        sides of the change.
        """
        url = f"{self._base_url}/v1/models"
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=with_user_agent(with_openrouter_attribution(self._base_url, self._auth))) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                body = resp.json()
                # OpenAI-compatible: data[0].id
                models = body.get("data", [])
                if models:
                    previous = self.detected_model
                    self.detected_model = models[0].get("id")
                    if previous is None:
                        log.info("Detected loaded model: %s", self.detected_model)
                    elif previous != self.detected_model:
                        log.warning(
                            "SERVED MODEL CHANGED: %s -> %s. The backend is "
                            "now serving a different model than it was; "
                            "anything keyed on the old name (context "
                            "overrides, telemetry labels) is stale until it "
                            "re-reads.", previous, self.detected_model,
                        )
                    else:
                        log.debug("Served model unchanged: %s", self.detected_model)
                    return self.detected_model
        except Exception as exc:
            log.warning("Could not detect model from %s: %s", url, exc)
        return None

    def set_grammar(self, grammar: str | None) -> None:
        """Update the GBNF grammar used for constrained decoding."""
        self._grammar = grammar
        self._derived_grammars = {}  # force-search: derived grammars follow the boot grammar

    def set_grammar_source(self, enforcer: Any, tool_schemas: list[dict[str, Any]]) -> None:
        """force-search (IGNITION): hand over the grammar SOURCE (the enforcer +
        the schemas the boot grammar came from) so per-call ``required`` /
        ``{"tool": X}`` grammars are derived via the same
        ``enforcer.generate_grammar`` path — never a string edit of the boot
        grammar. Called at the boot sites right after ``set_grammar``."""
        self._grammar_enforcer = enforcer
        self._grammar_tool_schemas = list(tool_schemas)
        self._derived_grammars = {}

    def can_force_via_grammar(self, tool_choice: object) -> bool:
        """FIRST-ROUND FORCING (post-IGNITION follow-up 2): True when this
        provider can DETERMINISTICALLY enforce a forced directive via GBNF —
        i.e. it has a boot grammar AND a wired grammar source to derive the
        required / {tool:X} grammar from. The engine uses this to withhold
        native tools for the forced round: the grammar cannot be ignored by
        the server, unlike the OpenAI-shape function-forcing param, which the
        live llama-server build silently drops."""
        if not self._grammar:
            return False
        if not (tool_choice == "required" or isinstance(tool_choice, dict)):
            return False
        return self._grammar_enforcer is not None and self._grammar_tool_schemas is not None

    def _derived_grammar(self, cache_key: str, *, only_tool: str | None = None) -> str:
        """Generate-and-cache a constrained grammar via the enforcer.

        Cache is keyed by tool name (bounded by the registry: unknown names were
        already 400'd at ingress, and the enforcer ASSERTS by raising on a name
        outside its schemas — no re-validation here)."""
        cached = self._derived_grammars.get(cache_key)
        if cached is not None:
            return cached
        if self._grammar_enforcer is None or self._grammar_tool_schemas is None:
            raise RuntimeError(
                "tool_choice requires the grammar source, but set_grammar_source() was "
                "never wired for this provider — refusing to degrade a forced turn."
            )
        derived = self._grammar_enforcer.generate_grammar(
            self._grammar_tool_schemas,
            require_tool_use=True,
            only_tool=only_tool,
        )
        self._derived_grammars[cache_key] = derived
        return derived

    def _grammar_for(self, request: ApiMessageRequest) -> str | None:
        """force-search: SELECT the GBNF grammar for this per-call tool_choice.

        auto/absent -> the UNTOUCHED boot grammar object (identity, no
        regeneration — the dormant path); none / suppress_tools -> None
        (dropped — same as chat); required -> enforcer-generated tool-call-only
        root; {"tool": X} -> enforcer-generated single-alternative grammar
        admitting ONLY X. Unrecognized values raise — a forced turn must never
        silently degrade (same fail-loud contract as the cloud mapping)."""
        if not self._grammar:
            return None
        tc = getattr(request, "tool_choice", "auto")
        if getattr(request, "suppress_tools", False) or tc == "none":
            return None
        if tc == "auto" or tc is None:
            return self._grammar  # the boot grammar object itself — identity, not a copy
        if tc == "required":
            return self._derived_grammar("required")
        if isinstance(tc, dict) and isinstance(tc.get("tool"), str) and tc["tool"]:
            name = tc["tool"]
            return self._derived_grammar(f"tool:{name}", only_tool=name)
        raise ValueError(
            f"unmapped tool_choice {tc!r} for the llama.cpp grammar path — "
            "expected 'auto' | 'none' | 'required' | {'tool': <name>}. "
            "Refusing to degrade silently."
        )

    @property
    def thinking_server(self) -> str:
        return server_key("llama_cpp", self._base_url)

    def _asks(self, request: ApiMessageRequest) -> bool | None:
        """What is sent about thinking: False for none, True for some, None for nothing.

        Until the owner sets ``thinking:`` this is exactly what it was before there was such a setting: the call's own
        ``suppress_thinking``, else this client's. Then ``auto`` is that default (off, except in a coding run).
        """
        setting = self.configured_thinking
        if setting is None and request.thinking is None:
            suppress = self._suppress_thinking if request.suppress_thinking is None else request.suppress_thinking
            return False if suppress else None
        want = wanted(setting, request)
        if want is None and request.thinking is None and request.suppress_thinking is not False:
            return False
        return want

    def _build_request_payload(self, request: ApiMessageRequest) -> dict[str, Any]:
        """Build the /v1/chat/completions JSON body.

        Factored out of ``_call_once`` so the thinking-suppression behaviour
        is unit-testable without mocking httpx. Preserves any existing
        chat_template_kwargs in case a future field on ApiMessageRequest
        carries caller-supplied entries (today only suppress_thinking exists).
        """
        # `allow_images` is the DETECTED capability (detect_vision → /props
        # modalities), never a literal: with an mmproj loaded an ImageBlock rides
        # as an `image_url` part, without one the builder refuses loudly instead
        # of dropping the picture. #387.
        messages = _build_openai_messages(request, allow_images=self.supports_vision)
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
            # force-search: the native tools path (tier-light + --jinja) carries the
            # same OpenAI-shape mapping the compat provider uses — auto stays the
            # exact former "auto" hardcode (byte-identical dormant path), required /
            # {tool:X} force natively, anything else raises (never degrades).
            from prometheus.providers.openai_compat import _native_tool_choice
            payload["tool_choice"] = _native_tool_choice(getattr(request, "tool_choice", "auto"))

        # Inject GBNF grammar only when tools aren't in the payload — with --jinja,
        # the server handles tool calling natively and grammar conflicts with it. force-search:
        # _grammar_for SELECTS per the per-call tool_choice (auto=boot, none/suppress=dropped,
        # required/{tool}=prose-dropped) — auto/none stay byte-identical to before.
        _selected_grammar = self._grammar_for(request)
        if _selected_grammar and "tools" not in payload:
            payload["grammar"] = _selected_grammar
        if "tools" in payload and payload["tools"]:
            payload.pop("grammar", None)

        # Thinking suppression — send BOTH keys so the fix is model-agnostic
        # across gemma (responds to ``thinking``) and Qwen (responds to
        # ``enable_thinking``).  See __init__ docstring for the backstory.
        think = self._asks(request)
        if think is False:
            existing = payload.get("chat_template_kwargs") or {}
            merged = dict(existing)
            merged.setdefault("thinking", False)
            merged.setdefault("enable_thinking", False)
            payload["chat_template_kwargs"] = merged
        elif think:
            payload["chat_template_kwargs"] = {
                **(payload.get("chat_template_kwargs") or {}), **SWITCHED_ON["chat_template_kwargs"]}
        if self.configured_thinking is not None:
            payload["max_tokens"] += room_for(self.thinking_server, request.model, request)

        return payload

    def _record_reasoning_budget_exhaustion(
        self,
        *,
        model: str,
        reasoning_chars: int,
        finish_reason: str | None,
        content_chars: int,
    ) -> bool:
        """Record one ``subsystem_runs`` row when the server truncated thinking.

        Fires when the configured ``--reasoning-budget-message`` marker
        (:data:`REASONING_BUDGET_MARKER`) appears in the accumulated
        reasoning stream. Outcome is ``"partial"`` — the call itself
        succeeded (content was still generated after the forced
        end-of-thinking), but the reasoning was cut. Distinct from
        ``_finalize_content``'s empty-content path, which covers the old
        unbounded shape (thinking ate the whole token budget and content
        never arrived). Returns whether a row was written.
        """
        try:
            from prometheus.telemetry.tracker import get_telemetry_handle

            tel = get_telemetry_handle()
            if tel is not None and hasattr(tel, "record_run"):
                tel.record_run(
                    subsystem="llama_cpp_provider",
                    operation="reasoning_budget_exhausted",
                    outcome="partial",
                    summary={
                        "marker": REASONING_BUDGET_MARKER,
                        "reasoning_chars": reasoning_chars,
                        "content_chars": content_chars,
                        "finish_reason": finish_reason,
                    },
                    model=model,
                )
                return True
        except Exception:
            log.exception(
                "llama.cpp: budget-exhaustion telemetry write failed"
            )
        return False

    def _finalize_content(
        self,
        accumulated_text: str,
        accumulated_reasoning: str,
        finish_reason: str | None,
        *,
        model: str,
        output_tokens: int,
        has_tool_calls: bool = False,
    ) -> tuple[str, bool]:
        """Decide the final content and whether a silent failure was recorded.

        Returns ``(final_text, recorded_failure)`` so the caller can yield a
        terminal text-delta if a fallback was applied. When ``content`` is
        non-empty, returns it unchanged. When it's empty:

          - logs a warning,
          - records to telemetry.silent_failures (via the module-level handle)
            so the empty completion is OBSERVABLE — previously these were
            silently returned and the memory extractor's "0 chars" runs
            looked like quiet successes,
          - falls back to ``reasoning_content`` if present (best-effort
            recovery — the answer was thought, just not emitted),
          - if even reasoning is empty AND finish_reason == "length", surfaces
            "budget exhausted on thinking" explicitly in the recorded context.
        """
        if accumulated_text and accumulated_text.strip():
            return accumulated_text, False

        if has_tool_calls:
            # Empty TEXT content on a native tool-call completion is the normal
            # shape — the tool_calls were accumulated separately and ride the
            # complete event (rider triage 2026-07-02: 516/560 "silent failures"
            # were this). Not a failure; and no reasoning fallback here, which
            # would inject chain-of-thought text beside the tool calls.
            return "", False

        budget_exhausted = (
            finish_reason == "length"
            and not (accumulated_reasoning and accumulated_reasoning.strip())
        )
        used_fallback = bool(accumulated_reasoning and accumulated_reasoning.strip())

        log.warning(
            "llama.cpp returned empty content (finish=%s, reasoning_chars=%d, "
            "output_tokens=%d) — %s",
            finish_reason,
            len(accumulated_reasoning or ""),
            output_tokens,
            "falling back to reasoning_content" if used_fallback
            else "no reasoning to recover; budget exhausted on thinking"
            if budget_exhausted
            else "no content and no reasoning to recover",
        )

        recorded = False
        try:
            from prometheus.telemetry.tracker import get_telemetry_handle

            tel = get_telemetry_handle()
            if tel is not None and hasattr(tel, "record_silent_failure"):
                exc = EmptyCompletionError(
                    f"finish_reason={finish_reason}, "
                    f"reasoning_chars={len(accumulated_reasoning or '')}"
                )
                tel.record_silent_failure(
                    "llama_cpp_provider",
                    "stream_message",
                    exc,
                    context={
                        "model": model,
                        "finish_reason": finish_reason,
                        "output_tokens": output_tokens,
                        "reasoning_chars": len(accumulated_reasoning or ""),
                        "used_reasoning_fallback": used_fallback,
                        "budget_exhausted_on_thinking": budget_exhausted,
                    },
                )
                recorded = True
        except Exception:
            log.exception("llama.cpp: telemetry record_silent_failure failed")

        if used_fallback:
            return accumulated_reasoning, recorded
        return "", recorded

    async def stream_message(
        self, request: ApiMessageRequest
    ) -> AsyncIterator[ApiStreamEvent]:
        """Stream a response from llama-server with exponential-backoff retry."""

        async for event in stream_with_retry(
            lambda: self._call_once(request),
            retryable_status=RETRYABLE_STATUS_CODES,
            label="llama.cpp",
            max_retries=MAX_RETRIES,
        ):
            yield event

    async def _call_once(
        self, request: ApiMessageRequest
    ) -> AsyncIterator[ApiStreamEvent]:
        """Single attempt to /v1/chat/completions."""
        payload = self._build_request_payload(request)
        url = f"{self._base_url}/v1/chat/completions"
        log.debug("POST %s model=%s messages=%d grammar=%s suppress_thinking=%s",
                  url, request.model, len(payload["messages"]),
                  bool(payload.get("grammar")), self._asks(request) is False)

        accumulated_text = ""
        accumulated_reasoning = ""
        accumulated_tool_calls: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        input_tokens = 0
        output_tokens = 0
        cached_input: int | None = None
        cache_write: int | None = None
        served_model: str | None = None

        async with httpx.AsyncClient(timeout=self._timeout, headers=with_user_agent(with_openrouter_attribution(self._base_url, self._auth))) as client:
            from prometheus.providers.backend_settings import maybe_pin_async_client, redact_bearer_preview

            maybe_pin_async_client(client)
            async with client.stream("POST", url, json=payload) as response:
                if response.status_code >= 400:
                    await response.aread()
                    _sent_bearer = self._auth.get("Authorization", "").removeprefix("Bearer ").strip()
                    _body_preview = redact_bearer_preview(response.text, _sent_bearer, limit=500)
                    log.error("HTTP %d from %s: %s",
                              response.status_code, url, _body_preview)
                    # TEMPORARY - Prometheus#355. The response body says "Failed to tokenize
                    # prompt" without saying what about the prompt was wrong; the request is the
                    # only place that answers it. Never allowed to mask the original failure.
                    try:
                        log.error("PAYLOAD SHAPE (Prometheus#355): %s",
                                  _describe_payload_for_diagnosis(payload))
                    except Exception:
                        log.exception("payload diagnosis failed (does not affect the request)")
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

                    # Ground truth for "what served this call" — llama.cpp
                    # echoes it on every chunk. Cheap, and unlike a boot-time
                    # /v1/models probe it cannot go stale mid-session.
                    served_model = chunk.get("model") or served_model

                    if "usage" in chunk:
                        u = chunk["usage"] or {}
                        input_tokens = u.get("prompt_tokens", 0)
                        output_tokens = u.get("completion_tokens", 0)
                        # The server reports its prompt cache on every
                        # completion (prompt_tokens_details.cached_tokens);
                        # it was never read (WP-X.21 T7).
                        from prometheus.providers.openai_compat import _parse_cache_usage

                        cached_input, cache_write = _parse_cache_usage(u)

                    for choice in chunk.get("choices", []):
                        finish_reason = choice.get("finish_reason") or finish_reason
                        delta = choice.get("delta", {})

                        text = delta.get("content") or ""
                        if text:
                            accumulated_text += text
                            yield ApiTextDeltaEvent(text=text)

                        # Capture reasoning_content deltas separately. Previously
                        # dropped — that's why empty-content runs hit downstream
                        # subsystems silently. We use this both as a recovery
                        # fallback and to flag budget-exhausted-on-thinking
                        # situations in telemetry.
                        rtext = delta.get("reasoning_content") or ""
                        if rtext:
                            accumulated_reasoning += rtext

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

        # Reasoning-budget truncation: the server injects the configured
        # marker into the reasoning stream when --reasoning-budget runs out.
        # Record it (outcome="partial") so budget pressure is queryable —
        # coding-mode turns run thinking-on and need this observable.
        if accumulated_reasoning and REASONING_BUDGET_MARKER in accumulated_reasoning and request.thinking is None:
            log.warning(
                "llama.cpp reasoning budget exhausted (reasoning_chars=%d, "
                "content_chars=%d, finish=%s)",
                len(accumulated_reasoning), len(accumulated_text), finish_reason,
            )
            self._record_reasoning_budget_exhaustion(
                model=request.model,
                reasoning_chars=len(accumulated_reasoning),
                finish_reason=finish_reason,
                content_chars=len(accumulated_text),
            )

        # Empty-content handling: log + record + best-effort fallback to
        # reasoning_content so the call returns SOMETHING actionable instead
        # of silently swallowing the answer.
        # The thinking check's short questions may end that way: no failure.
        final_text = accumulated_text
        if request.thinking is None:
            final_text, _recorded = self._finalize_content(
                accumulated_text,
                accumulated_reasoning,
                finish_reason,
                model=request.model,
                output_tokens=output_tokens,
                has_tool_calls=bool(accumulated_tool_calls),
            )

        # When a fallback was applied, emit one terminal text delta so
        # streaming consumers (the briefing job accumulates from deltas, not
        # from the complete event) actually see the recovered text.
        if final_text and not accumulated_text:
            yield ApiTextDeltaEvent(text=final_text)

        final_choice: dict[str, Any] = {
            "message": {
                "content": final_text or None,
                "tool_calls": list(accumulated_tool_calls.values()) if accumulated_tool_calls else None,
            }
        }
        final_message, dropped_malformed = _parse_assistant_message(
            final_choice, model=request.model
        )

        asked = self._asks(request)
        thought_apart = bool(accumulated_reasoning.strip())
        if asked is False and request.thinking is None:
            saw_thinking(self.thinking_server, request.model, final_message, apart=thought_apart)
        unreadable = _unreadable_call_ids(final_choice, finish_reason)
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
            thinking_asked=asked,
            thought_apart=thought_apart,
        )
