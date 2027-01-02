"""Bot live execution runner and daemon-side routine scheduler (WP-X.48).

Every bot turn — whether triggered by a scheduled routine, a manual ``POST /api/bots/{id}/run``,
or an owner chat on a ``bot:<id>:*`` session — executes through :class:`BotRunGuard`:

1. Pause Everything check + active turn tracking (cancels mid-run on Pause; resume starts nothing).
2. Live unattended-plan eligibility check (B-5), including checking the live provider endpoint and
   clearing ``model_router`` / ``fallback`` so a bot can never silently route to an interactive plan.
3. Persisted UTC-day spend cap enforcement (:class:`BotSpendLedger`) from real usage rows (#987),
   serialized per ``bot_id`` and recorded in ``finally`` even on cancellation, error, or turn cap.
4. Per-bot turn cap (including ``max_tool_iterations_cloud``), ``bot_run_context``, isolated
   memory/wiki/LCM scope, additive ``extra_critical``, held ``bot_owned`` profile intersecting
   ``manifest.profile`` and ``manifest.allowed_tools`` (always excluding cron/spawn tools),
   confined ``bash`` floor, and approvals labeled with ``bot_id``.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import copy
import dataclasses
import json
import logging
import math
import os
import time
import uuid
from urllib.parse import urlsplit
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone, tzinfo
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

from prometheus.bots.local_queue import (
    DEFAULT_MAX_CONCURRENT_LOCAL_BG,
    LocalInferenceGate,
    LocalModelQueueTimeout,
    RunQueueClock,
    bind_run_clock,
    current_run_clock,
    get_local_inference_gate,
    is_local_bot_backend,
)
from prometheus.bots.manifest import (
    INTERNET_FACING_SAFE_TOOLS,
    BotManifest,
    BotManifestError,
    assert_provider_matches_manifest,
    assert_provider_unattended_eligible,
    resolve_bot_soul,
)
from prometheus.bots.runtime import (
    BotBudgetExceededError,
    BotRegistry,
    BotRunGuard,
    BotSpendLedger,
)
from prometheus.engine import pause as _pause
from prometheus.memory.session_kind import BOT_ID_PATTERN
from prometheus.push.bot_news import BotRunEnd
from prometheus.providers.registry import resolve_model_base_url
from prometheus.telemetry.cost import billing_host_of

log = logging.getLogger(__name__)

_T = TypeVar("_T")


@dataclass(frozen=True)
class BotTurnExecution:
    """Raw output of a single bot turn executor invocation."""

    reply: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    provider: str | None = None
    plan: str | None = None
    billing_mode: str | None = None
    provider_obj: object | None = None
    cost_usd_override: float | None = None
    stop_reason: str | None = None


@dataclass(frozen=True)
class BotTurnResult:
    """Completed bot turn receipt returned by :class:`BotRunner`."""

    run_id: str
    bot_id: str
    session_id: str
    reply: str
    model: str
    provider: str | None
    plan: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    spent_today_usd: float
    remaining_usd: float
    routine_id: str | None = None
    status: str = "completed"
    stop_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "run_id": self.run_id,
            "bot_id": self.bot_id,
            "session_id": self.session_id,
            "reply": self.reply,
            "model": self.model,
            "provider": self.provider,
            "plan": self.plan,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "spent_today_usd": round(self.spent_today_usd, 4),
            "remaining_usd": round(self.remaining_usd, 4),
            "routine_id": self.routine_id,
            "status": self.status,
            "stop_reason": self.stop_reason,
        }


TurnExecutor = Callable[[BotManifest, str, str, int, str], Awaitable[BotTurnExecution]]


def _extract_usage_tokens(usage: Any) -> tuple[int, int]:
    if usage is None:
        return 0, 0
    in_tok = int(
        getattr(usage, "input_tokens", None)
        or getattr(usage, "prompt_tokens", None)
        or (usage.get("input_tokens") if isinstance(usage, Mapping) else 0)
        or 0
    )
    out_tok = int(
        getattr(usage, "output_tokens", None)
        or getattr(usage, "completion_tokens", None)
        or (usage.get("output_tokens") if isinstance(usage, Mapping) else 0)
        or 0
    )
    return max(0, in_tok), max(0, out_tok)


_BOT_FORBIDDEN_TOOLS: frozenset[str] = frozenset(
    {"cron_create", "cron_list", "cron_delete", "sessions_spawn"}
)
_DEFAULT_UNATTENDED_RUN_TIMEOUT_SECONDS: float = 300.0
_DEFAULT_ATTENDED_RUN_TIMEOUT_SECONDS: float = 600.0
_MAX_BOT_RUN_TIMEOUT_SECONDS: float = 86400.0
#: Default cap on the time one bot run may spend queued for the local model (a background slot, or
#: yielding to the owner's chats). Separate from, and not counted in, the run timeout.
_DEFAULT_LOCAL_QUEUE_TIMEOUT_SECONDS: float = 7200.0
_MIN_LOCAL_QUEUE_TIMEOUT_SECONDS: float = 60.0
#: How often a queued run checks whether its own bot's lock is free (it waits for that without a slot).
_BOT_LOCK_POLL_SECONDS: float = 0.05
_CONSERVATIVE_CANCELLED_OUTPUT_TOKENS: int = 64
_TTS_STANDARD_USD_PER_M_CHARS: float = 15.0
_TTS_CONSERVATIVE_USD_PER_M_CHARS: float = 30.0
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _configured_run_timeout(config: Mapping[str, Any] | None, *, unattended: bool) -> float:
    """Resolve the wall-clock cap for a bot run from ``bots.*_run_timeout_seconds``."""
    bots_cfg = config.get("bots", {}) if isinstance(config, Mapping) else {}
    if not isinstance(bots_cfg, Mapping):
        bots_cfg = {}
    if unattended:
        raw = bots_cfg.get("unattended_run_timeout_seconds", 300)
        fallback = _DEFAULT_UNATTENDED_RUN_TIMEOUT_SECONDS
    else:
        raw = bots_cfg.get("attended_run_timeout_seconds", 600)
        fallback = _DEFAULT_ATTENDED_RUN_TIMEOUT_SECONDS
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return fallback
    val = float(raw)
    if not math.isfinite(val) or val <= 0:
        return fallback
    return min(val, _MAX_BOT_RUN_TIMEOUT_SECONDS)


def _configured_local_queue_timeout(config: Mapping[str, Any] | None) -> float:
    """Resolve ``bots.local_queue_timeout_seconds``: the cap on time a run spends queued for the local model."""
    bots_cfg = config.get("bots", {}) if isinstance(config, Mapping) else {}
    raw = bots_cfg.get("local_queue_timeout_seconds") if isinstance(bots_cfg, Mapping) else None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return _DEFAULT_LOCAL_QUEUE_TIMEOUT_SECONDS
    val = float(raw)
    if not math.isfinite(val) or val <= 0:
        return _DEFAULT_LOCAL_QUEUE_TIMEOUT_SECONDS
    return max(_MIN_LOCAL_QUEUE_TIMEOUT_SECONDS, min(val, _MAX_BOT_RUN_TIMEOUT_SECONDS))


def _format_wait(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} h"
    if seconds >= 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds:.0f} s"


def _estimate_request_input_tokens(request: Any) -> int:
    """Conservative character-based input-token estimate for cancelled/unreported rounds."""
    chars = 0
    sys_p = getattr(request, "system", None) or getattr(request, "system_prompt", None)
    if isinstance(sys_p, str):
        chars += len(sys_p)
    msgs = getattr(request, "messages", None)
    if isinstance(msgs, (list, tuple)):
        for m in msgs:
            content = getattr(m, "content", None) if not isinstance(m, Mapping) else m.get("content")
            if isinstance(content, str):
                chars += len(content)
            elif isinstance(content, (list, tuple)):
                for b in content:
                    txt = getattr(b, "text", None) if not isinstance(b, Mapping) else b.get("text")
                    if isinstance(txt, str):
                        chars += len(txt)
                    else:
                        chars += len(str(b))
    return max(1, chars // 4)


#: How long the runner waits, after a turn's timed section, for the LCM compaction that turn scheduled, so
#: the turn's reported cost includes it. Not part of the run timeout; compaction still finishes (and is
#: billed per call) if it outlasts this.
_COMPACTION_SETTLE_SECONDS = 30.0
#: Maximum seconds a delegated bot handoff waits to acquire the target bot's run lock.
_DELEGATION_LOCK_TIMEOUT_SECONDS = 15.0
#: Default remaining-turn threshold for the wrap-up nudge on unattended bot runs.
_DEFAULT_ROUTINE_WRAP_UP_REMAINING = 3


def _compute_wrap_up_threshold(max_turns: int) -> int | None:
    """Compute the remaining-turn wrap-up nudge threshold for an unattended bot run.

    Returns 3 for standard caps (``max_turns >= 7``), scales down for smaller
    turn caps so the nudge never fires on round 0, and returns ``None`` for
    single-turn caps where no mid-run wrap-up is possible.
    """
    if max_turns <= 1:
        return None
    return min(_DEFAULT_ROUTINE_WRAP_UP_REMAINING, max(1, (max_turns - 1) // 2))


class _BotBudgetProviderProxy:
    """Per-call spend-enforcing proxy wrapping a bot's main and side-model providers.

    Security invariants:
    - Checks ``spend_ledger.check_budget(manifest)`` BEFORE every single model call (fail closed
      on budget exhaustion AND on any ledger/SQLite error).
    - Records usage per call inside ``finally`` (stamped at record time, NEVER run start time),
      including cancelled/errored rounds and providers that omit usage (conservative estimate).
    - Fails closed if writing to the spend ledger raises an error.
    - Also serves as the active ``RUN_BOT_BUDGET_METER`` so side-model calls (vision, remote TTS,
      compactor, summarizers) share the exact same per-call cap and spend ledger.
    """

    _is_bot_budget_proxy: bool = True

    def __init__(
        self,
        provider: Any,
        *,
        manifest: BotManifest,
        spend_ledger: BotSpendLedger,
        run_id: str,
        now_provider: Callable[[], float | None] | None = None,
        parent: _BotBudgetProviderProxy | None = None,
        local_priority_gate: LocalInferenceGate | None = None,
    ) -> None:
        self._provider = provider
        self._manifest = manifest
        self._spend_ledger = spend_ledger
        self._run_id = run_id
        self._now_provider = now_provider
        self._parent = parent
        self._local_priority_gate = local_priority_gate
        self.recorded_cost_usd: float = 0.0
        self.recorded_input_tokens: int = 0
        self.recorded_output_tokens: int = 0
        self.calls_billed: int = 0

    @property
    def bot_id(self) -> str:
        return self._manifest.id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._provider, name)

    def _current_now(self) -> float | None:
        return self._now_provider() if self._now_provider is not None else None

    def check_budget(self) -> None:
        """Verify the bot's daily spend limit has not been exhausted (fails closed)."""
        self._spend_ledger.check_budget(self._manifest, now=self._current_now())

    def wrap_provider(self, provider: Any) -> Any:
        """Return a budget-proxied provider sharing this turn's ledger and run_id (no double-wrap).

        Verifies unattended eligibility (B-5) on every wrapped side-model provider so a bot can
        never invoke an interactive-only subscription provider through side-model compaction/vision.
        """
        if provider is None or getattr(provider, "_is_bot_budget_proxy", False):
            return provider
        assert_provider_unattended_eligible(provider)
        if provider is self._provider:
            return self
        root = self._parent if self._parent is not None else self
        return _BotBudgetProviderProxy(
            provider,
            manifest=self._manifest,
            spend_ledger=self._spend_ledger,
            run_id=self._run_id,
            now_provider=self._now_provider,
            parent=root,
            local_priority_gate=self._local_priority_gate,
        )

    def _accumulate(self, *, cost_usd: float, input_tokens: int, output_tokens: int) -> None:
        self.recorded_cost_usd += float(cost_usd)
        self.recorded_input_tokens += max(0, int(input_tokens))
        self.recorded_output_tokens += max(0, int(output_tokens))
        self.calls_billed += 1
        if self._parent is not None:
            self._parent._accumulate(
                cost_usd=cost_usd,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

    def meter_tts_call(
        self,
        *,
        text: str,
        remote_url: str,
        model: str = "",
    ) -> float:
        """Record a remote TTS side-model call against the bot's daily spend ledger."""
        host = (urlsplit((remote_url or "").strip()).hostname or "").lower()
        char_count = max(1, len(text or ""))
        if host in _LOOPBACK_HOSTS:
            billing_mode = "local"
            cost_usd = 0.0
        else:
            billing_mode = "api"
            clean_model = (model or "").strip().lower()
            if clean_model in ("tts-1", "gpt-4o-mini-tts"):
                rate = _TTS_STANDARD_USD_PER_M_CHARS
            else:
                rate = _TTS_CONSERVATIVE_USD_PER_M_CHARS
            cost_usd = (char_count * rate) / 1_000_000.0
        self._spend_ledger.record_spend(
            self._manifest.id,
            cost_usd,
            now=self._current_now(),
            provider="tts_remote",
            plan=self._manifest.model.plan,
            model=model or "tts",
            input_tokens=char_count,
            output_tokens=0,
            billing_mode=billing_mode,
            run_id=self._run_id,
        )
        self._accumulate(cost_usd=cost_usd, input_tokens=char_count, output_tokens=0)
        return cost_usd

    def _bill_call(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        # Side-model child proxies let record_usage_row stamp provider/plan from the actual side provider_obj.
        is_side_model = self._parent is not None
        cost = self._spend_ledger.record_usage_row(
            self._manifest.id,
            model=model or self._manifest.model.model or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            provider=None if is_side_model else self._manifest.model.backend,
            plan=None if is_side_model else self._manifest.model.plan,
            provider_obj=self._provider,
            run_id=self._run_id,
            now=self._current_now(),
        )
        self._accumulate(
            cost_usd=float(cost),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        return float(cost)

    async def stream_message(self, request: Any) -> AsyncIterator[Any]:
        # Pre-call budget check: fails closed on budget exhaustion OR ledger error.
        self._spend_ledger.check_budget(self._manifest, now=self._current_now())
        if self._local_priority_gate is not None:
            await self._local_priority_gate.wait_for_interactive_idle()
        req_model = str(getattr(request, "model", None) or self._manifest.model.model or "")
        reported_in = 0
        reported_out = 0
        streamed_chars = 0
        call_started = False
        try:
            call_started = True
            async for event in self._provider.stream_message(request):
                txt = getattr(event, "text", None)
                if isinstance(txt, str) and txt:
                    streamed_chars += len(txt)
                usage = getattr(event, "usage", None)
                if usage is not None:
                    in_t, out_t = _extract_usage_tokens(usage)
                    if in_t > 0 or out_t > 0:
                        reported_in += in_t
                        reported_out += out_t
                ev_model = getattr(event, "model", None) or getattr(event, "served_model", None)
                if isinstance(ev_model, str) and ev_model:
                    req_model = ev_model
                yield event
        finally:
            if call_started:
                if reported_in > 0 or reported_out > 0:
                    bill_in, bill_out = reported_in, reported_out
                else:
                    # Cancelled mid-stream, errored, or provider omitted usage: conservative estimate.
                    bill_in = _estimate_request_input_tokens(request)
                    bill_out = max(_CONSERVATIVE_CANCELLED_OUTPUT_TOKENS, streamed_chars // 4)
                # Fail closed on ledger write error: never swallow and allow unbilled rounds.
                self._bill_call(model=req_model, input_tokens=bill_in, output_tokens=bill_out)

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        """Proxy non-streaming side-model calls (e.g. compactor summaries) under the same cap."""
        self._spend_ledger.check_budget(self._manifest, now=self._current_now())
        if self._local_priority_gate is not None:
            await self._local_priority_gate.wait_for_interactive_idle()
        reported_in = 0
        reported_out = 0
        model_name = str(kwargs.get("model") or self._manifest.model.model or "")
        resp = None
        try:
            resp = await self._provider.complete(*args, **kwargs)
            usage = getattr(resp, "usage", None)
            if usage is not None:
                reported_in, reported_out = _extract_usage_tokens(usage)
            rm = getattr(resp, "model", None)
            if isinstance(rm, str) and rm:
                model_name = rm
            return resp
        finally:
            if reported_in <= 0 and reported_out <= 0:
                prompt_text = " ".join(str(a) for a in args) + str(kwargs.get("prompt") or kwargs.get("messages") or "")
                reported_in = max(1, len(prompt_text) // 4)
                resp_text = str(getattr(resp, "text", "") or getattr(resp, "content", "") or "")
                reported_out = max(_CONSERVATIVE_CANCELLED_OUTPUT_TOKENS, len(resp_text) // 4)
            self._bill_call(model=model_name, input_tokens=reported_in, output_tokens=reported_out)


def _wrap_side_model_compactor(
    compactor: Any | None,
    *,
    manifest: BotManifest,
    spend_ledger: BotSpendLedger,
    run_id: str,
    now_provider: Callable[[], float | None] | None = None,
    parent: _BotBudgetProviderProxy | None = None,
    local_priority_gate: LocalInferenceGate | None = None,
) -> Any | None:
    """Wrap any side-model provider inside *compactor* with the budget proxy, or disable if unwrappable."""
    if compactor is None:
        return None
    for attr in ("provider", "_provider", "llm_provider", "summary_provider"):
        inner = getattr(compactor, attr, None)
        if inner is not None and (hasattr(inner, "stream_message") or hasattr(inner, "complete")):
            try:
                cloned = copy.copy(compactor)
                setattr(
                    cloned,
                    attr,
                    _BotBudgetProviderProxy(
                        inner,
                        manifest=manifest,
                        spend_ledger=spend_ledger,
                        run_id=run_id,
                        now_provider=now_provider,
                        parent=parent,
                        local_priority_gate=local_priority_gate,
                    ),
                )
                return cloned
            except Exception:  # noqa: BLE001
                # Fail closed: never allow an unbudgeted side-model compactor to run.
                return None
    return compactor


def _mcp_server_configs_from(
    config: Mapping[str, Any] | None,
    base_ctx: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Collect configured MCP server definitions without constructing the boot/REST store.

    Merges any live ``McpRuntime._server_configs`` already attached to registered
    MCP tool adapters with ``config["mcp_servers"]`` (yaml overrides runtime).
    """
    merged: dict[str, dict[str, Any]] = {}
    registry = getattr(base_ctx, "tool_registry", None) if base_ctx is not None else None
    if registry is not None and hasattr(registry, "list_tools"):
        try:
            for tool in registry.list_tools():
                rt = getattr(tool, "_runtime", None)
                rt_cfgs = getattr(rt, "_server_configs", None)
                if isinstance(rt_cfgs, Mapping):
                    for k, v in rt_cfgs.items():
                        if isinstance(k, str) and isinstance(v, Mapping):
                            merged[k] = dict(v)
        except Exception:  # noqa: BLE001
            pass
    if isinstance(config, Mapping):
        raw_servers = config.get("mcp_servers")
        if isinstance(raw_servers, Mapping):
            for k, v in raw_servers.items():
                if isinstance(k, str) and isinstance(v, Mapping):
                    merged[k] = dict(v)
    return merged


def _classify_mcp_tools_for_bot(
    base_ctx: Any | None,
    mcp_server_configs: dict[str, dict[str, Any]],
) -> tuple[set[str], set[str]]:
    """Return ``(kept_mcp_names, dropped_mcp_names)`` under fail-closed ``unattended_safe_tools``.

    Returns ``(set(), set())`` when no tool registry is present or listing fails, so callers
    intersecting against ``kept_mcp_names`` always fail closed.
    """
    registry = getattr(base_ctx, "tool_registry", None) if base_ctx is not None else None
    if registry is None or not hasattr(registry, "list_tools"):
        return set(), set()
    try:
        all_tools = list(registry.list_tools())
    except Exception:  # noqa: BLE001
        return set(), set()
    if not all_tools:
        return set(), set()
    from prometheus.mcp.unattended import _extract_mcp_identity, filter_unattended_mcp_tools

    kept = filter_unattended_mcp_tools(all_tools, mcp_server_configs, unattended=True)
    kept_names = {str(getattr(t, "name", "")) for t in kept if getattr(t, "name", "")}
    kept_mcp: set[str] = set()
    dropped_mcp: set[str] = set()
    for tool in all_tools:
        if _extract_mcp_identity(tool) is None:
            continue
        tname = str(getattr(tool, "name", ""))
        if not tname:
            continue
        if tname in kept_names:
            kept_mcp.add(tname)
        else:
            dropped_mcp.add(tname)
    return kept_mcp, dropped_mcp


def _lookup_profile_store(base_ctx: Any | None) -> Any | None:
    if base_ctx is None:
        return None
    resolver = getattr(base_ctx, "profile_resolver", None)
    if resolver is None:
        return None
    # Support both bound methods (e.g. profile_state.get) and callable objects.
    owner = getattr(resolver, "__self__", None)
    store = getattr(owner, "_store", None) if owner is not None else None
    if store is None:
        store = getattr(resolver, "_store", None)
    return store


def _build_bot_profile(
    manifest: BotManifest,
    base_ctx: Any | None = None,
    *,
    mcp_server_configs: dict[str, dict[str, Any]] | None = None,
) -> Any:
    """Build a held, bot-owned ``AgentProfile`` intersecting profile + allowed_tools - forbidden tools.

    Always applies ``filter_unattended_mcp_tools`` (``unattended_safe_tools``) fail-closed and, for
    ``exposure: internet-facing``, intersects strictly with :data:`INTERNET_FACING_SAFE_TOOLS`.
    """
    from prometheus.config.profiles import _BUILTINS, AgentProfile

    # Check live ProfileStore first so custom YAML overrides of builtin profiles apply (NB-3).
    base_profile = None
    store = _lookup_profile_store(base_ctx)
    if store is not None and hasattr(store, "get"):
        try:
            base_profile = store.get(manifest.profile)
        except Exception:  # noqa: BLE001
            base_profile = None
    if base_profile is None:
        base_profile = _BUILTINS.get(manifest.profile)

    exclude = set(_BOT_FORBIDDEN_TOOLS)
    if base_profile is not None and getattr(base_profile, "exclude_tools", None):
        exclude.update(base_profile.exclude_tools)
    if not manifest.browser.enabled or manifest.exposure == "internet-facing":
        exclude.add("browser")
    # Phase 5: scoped opt-in delegate_to_bot is excluded unless this internal bot declares delegates_to.
    allow_delegation = bool(manifest.delegates_to and manifest.exposure == "internal")
    if not allow_delegation:
        exclude.add("delegate_to_bot")
    # Apply unattended_safe_tools fail-closed on EVERY bot path.
    kept_mcp_names, dropped_mcp_names = _classify_mcp_tools_for_bot(
        base_ctx, mcp_server_configs or {}
    )
    exclude.update(dropped_mcp_names)

    base_tools: list[str] | None
    if base_profile is None:
        # Unknown profile name fails closed rather than opening all tools.
        base_tools = []
    else:
        base_tools = list(base_profile.tools) if base_profile.tools is not None else None

    if manifest.allowed_tools:
        manifest_allowed = [t for t in manifest.allowed_tools if t not in exclude]
        if base_tools is None:
            effective_tools: list[str] | None = manifest_allowed
        else:
            allowed_set = set(manifest_allowed)
            effective_tools = [t for t in base_tools if t in allowed_set and t not in exclude]
    else:
        if base_tools is None:
            effective_tools = None
        else:
            effective_tools = [t for t in base_tools if t not in exclude]

    # Per-bot MCP connector scoping (fail closed via positive membership in `kept_mcp_names`
    # AND `AgentProfile.allowed_mcp_tools`, which also guards against absent registries and
    # mid-turn dynamic MCP registrations):
    # - `internet-facing` or unknown profiles get `allowed_mcp_tools=[]`.
    # - When `manifest.mcp_tools` is declared on an internal bot, ONLY those names that also
    #   passed `unattended_safe_tools` (`kept_mcp_names`) are admitted; on narrow profiles
    #   (minimal/research/coder) they are appended without widening built-in tools; on
    #   unrestricted profiles (`full`), every other MCP tool is excluded.
    # - When `manifest.mcp_tools` is empty on an internal bot, `allowed_mcp_tools` stays bounded
    #   to `kept_mcp_names - exclude` (fail closed if registry is absent).
    if manifest.exposure == "internet-facing" or base_profile is None:
        bot_allowed_mcp: list[str] = []
    elif manifest.mcp_tools:
        bot_allowed_mcp = [
            t for t in manifest.mcp_tools
            if t in kept_mcp_names and t not in exclude
        ]
        if effective_tools is not None:
            seen_eff = set(effective_tools)
            for t in bot_allowed_mcp:
                if t not in seen_eff:
                    effective_tools.append(t)
                    seen_eff.add(t)
        else:
            allowed_mcp_set = set(bot_allowed_mcp)
            for tname in kept_mcp_names:
                if tname not in allowed_mcp_set:
                    exclude.add(tname)
    else:
        bot_allowed_mcp = sorted(t for t in kept_mcp_names if t not in exclude)

    # Phase 5: add delegate_to_bot explicitly when declared on an internal bot.
    if allow_delegation and base_profile is not None and effective_tools is not None:
        if "delegate_to_bot" not in effective_tools:
            effective_tools.append("delegate_to_bot")

    # Defense in depth: internet-facing bots may NEVER receive any tool outside INTERNET_FACING_SAFE_TOOLS.
    if manifest.exposure == "internet-facing":
        bot_allowed_mcp = []
        if effective_tools is None:
            effective_tools = sorted(t for t in INTERNET_FACING_SAFE_TOOLS if t not in exclude)
        else:
            effective_tools = [
                t for t in effective_tools if t in INTERNET_FACING_SAFE_TOOLS and t not in exclude
            ]
    elif (
        base_profile is not None
        and manifest.browser.enabled
        and "browser" not in exclude
        and effective_tools is not None
        and "browser" not in effective_tools
    ):
        effective_tools = [*effective_tools, "browser"]

    # Bots with explicitly assigned skills (`manifest.skills`) need the read-only `skill` tool
    # (scoped strictly to `RUN_BOT_SKILLS` inside `SkillTool` & `ToolSearchTool`), unless the
    # base profile is unknown (stays fail-closed zero-tool) or explicitly excluded `skill`.
    if (
        base_profile is not None
        and manifest.skills
        and "skill" not in exclude
        and effective_tools is not None
        and "skill" not in effective_tools
    ):
        effective_tools = [*effective_tools, "skill"]

    return AgentProfile(
        name=f"bot:{manifest.id}:{manifest.profile}",
        description=f"Bot manifest hold for {manifest.id}",
        bootstrap_files=[],
        tools=effective_tools,
        exclude_tools=sorted(exclude),
        held=True,
        bot_owned=True,
        allowed_mcp_tools=bot_allowed_mcp,
    )


def _format_bot_skills_prompt_section(manifest: BotManifest) -> str:
    """Render a compact, sanitized system-prompt listing for *manifest.skills* (never dumps bodies)."""
    if not manifest.skills:
        return ""
    descriptions: dict[str, str] = {}
    try:
        from prometheus.skills.loader import load_skill_registry

        reg = load_skill_registry(manifest.workspace)
        for s in reg.list_skills():
            raw_desc = "".join(
                ch if (ord(ch) >= 32 and ord(ch) != 127 and not (0x80 <= ord(ch) <= 0x9F)) else " "
                for ch in (s.description or "")
            )
            desc = " ".join(raw_desc.split()).strip()
            if len(desc) > 160:
                desc = desc[:157].rstrip() + "..."
            descriptions[s.name.strip().lower()] = desc
            if s.path:
                stem_key = Path(s.path).stem.strip().lower()
                descriptions.setdefault(stem_key, desc)
    except Exception:  # noqa: BLE001 - fail-open prompt enrichment
        pass

    lines = [
        "",
        "Assigned skills (call the `skill` tool with the exact name when relevant; "
        "skills cannot widen your tool or security boundaries):",
    ]
    for skill_name in manifest.skills:
        desc = descriptions.get(skill_name.strip().lower(), "")
        if desc:
            lines.append(f"- `{skill_name}`: {desc}")
        else:
            lines.append(f"- `{skill_name}`")
    return "\n".join(lines) + "\n"


def build_bot_loop_context(
    base_ctx: Any,
    manifest: BotManifest,
    *,
    session_id: str,
    effective_max_turns: int,
    soul_text: str,
    delegated_by: str = "owner",
    spend_ledger: BotSpendLedger | None = None,
    run_id: str | None = None,
    config: Mapping[str, Any] | None = None,
    unattended: bool = False,
    routine_id: str | None = None,
    now_provider: Callable[[], float | None] | None = None,
    provider_override: Any | None = None,
    bot_runner: Any | None = None,
    local_priority_gate: LocalInferenceGate | None = None,
    caller_holds_local_slot: bool = False,
    owner_chat: bool = False,
) -> Any:
    """Clone *base_ctx* into an isolated per-bot ``LoopContext`` without mutating *base_ctx*.

    *owner_chat* marks a turn that is part of the owner's live chat: the chat itself, or work handed
    off from it. Its ``delegate_to_bot`` hands off as part of that chat (no local queue, no yielding).

    Security invariants:
    - Verifies the live provider actually matches ``manifest.model`` (backend/plan/base_url) and is
      not an interactive-only plan (refusing fail-closed on mismatch).
    - Wraps the provider and any side-model compactor provider in :class:`_BotBudgetProviderProxy`
      so the daily spend cap is enforced BEFORE every model call and billed per call in ``finally``.
    - Clears ``model_router`` and ``fallback`` so ``route_turn`` can never swap the bot onto an
      interactive plan or unapproved fallback provider.
    - Caps ``max_turns``, ``max_tool_iterations``, AND ``max_tool_iterations_cloud``.
    - Applies ``unattended_safe_tools`` on every bot path and disables interactive approval prompts
      when ``unattended=True``.
    """
    raw_provider = provider_override if provider_override is not None else getattr(base_ctx, "provider", None)
    assert_provider_unattended_eligible(raw_provider)
    assert_provider_matches_manifest(manifest, raw_provider, unattended=unattended)

    mcp_server_configs = _mcp_server_configs_from(config, base_ctx=base_ctx)
    skills_section = _format_bot_skills_prompt_section(manifest)
    browser_line = (
        f"- Browser automation is enabled ({'persistent profile' if manifest.browser.persistent else 'ephemeral session'}), "
        f"strictly fenced to HTTPS domains: {', '.join(manifest.browser.allowed_domains)}.\n"
        if manifest.browser.enabled and manifest.exposure == "internal"
        else ""
    )
    delegation_line = (
        f"- Scoped bot-to-bot handoff is enabled via `delegate_to_bot` strictly for: "
        f"{', '.join(manifest.delegates_to)}. Direct `sessions_send` remains disabled.\n"
        if (manifest.delegates_to and manifest.exposure == "internal")
        else "- Cron management and bot-to-bot messaging are disabled.\n"
    )
    bot_prompt = (
        f"# Bot Persona: {manifest.name} (`{manifest.id}`)\n\n"
        f"{soul_text}\n\n"
        f"Operating rules:\n"
        f"- You are running as bot `{manifest.id}` in isolated workspace `{manifest.workspace}`.\n"
        f"- Memory mode: `{manifest.memory}` (main memory is never writable by bots).\n"
        f"{delegation_line}"
        f"{skills_section}"
        f"{browser_line}"
    )
    bot_profile = _build_bot_profile(
        manifest,
        base_ctx=base_ctx,
        mcp_server_configs=mcp_server_configs,
    )
    existing_meta = getattr(base_ctx, "tool_metadata", None)
    merged_meta: dict[str, Any] = dict(existing_meta) if isinstance(existing_meta, Mapping) else {}
    merged_meta["mcp_server_configs"] = mcp_server_configs

    effective_provider = raw_provider
    budget_proxy: _BotBudgetProviderProxy | None = None
    yield_gate = (
        local_priority_gate
        if (
            local_priority_gate is not None
            and unattended
            and is_local_bot_backend(
                manifest.model.backend, manifest.model.plan, manifest.model.base_url or billing_host_of(raw_provider)
            )
        )
        else None
    )
    if spend_ledger is not None and raw_provider is not None:
        budget_proxy = _BotBudgetProviderProxy(
            raw_provider,
            manifest=manifest,
            spend_ledger=spend_ledger,
            run_id=run_id or uuid.uuid4().hex,
            now_provider=now_provider,
            local_priority_gate=yield_gate,
        )
        effective_provider = budget_proxy
    if effective_provider is not None:
        merged_meta["provider"] = effective_provider

    updates: dict[str, Any] = {
        "system_prompt": bot_prompt,
        "cwd": manifest.workspace,
        "max_turns": effective_max_turns,
        "max_tool_iterations": min(
            int(getattr(base_ctx, "max_tool_iterations", effective_max_turns) or effective_max_turns),
            effective_max_turns,
        ),
        "acting_agent": f"bot:{manifest.id}",
        "delegated_by": delegated_by,
    }
    if hasattr(base_ctx, "provider") and effective_provider is not None:
        updates["provider"] = effective_provider
    if raw_provider is not None and raw_provider is getattr(base_ctx, "provider", None):
        # On the main model: its adapter as the router has it now. The shared context keeps the one from boot, and
        # what the server is found to say about tool calls can replace that (__main__.watch_tool_calls).
        current = getattr(getattr(base_ctx, "model_router", None), "primary_adapter", None)
        if current is not None and hasattr(base_ctx, "adapter"):
            updates["adapter"] = current
    if hasattr(base_ctx, "tool_metadata"):
        updates["tool_metadata"] = merged_meta
    if (
        unattended
        and (manifest.approval_mode != "ask" or manifest.exposure != "internal")
        and hasattr(base_ctx, "permission_prompt")
    ):
        updates["permission_prompt"] = None
    if hasattr(base_ctx, "owner_present"):
        updates["owner_present"] = False  # a bot's run is never the owner at the keyboard
    if hasattr(base_ctx, "compactor") and spend_ledger is not None:
        updates["compactor"] = _wrap_side_model_compactor(
            getattr(base_ctx, "compactor", None),
            manifest=manifest,
            spend_ledger=spend_ledger,
            run_id=run_id or uuid.uuid4().hex,
            now_provider=now_provider,
            parent=budget_proxy,
            local_priority_gate=yield_gate,
        )
    if hasattr(base_ctx, "max_tool_iterations_cloud"):
        cloud_cap = getattr(base_ctx, "max_tool_iterations_cloud", None)
        if cloud_cap is not None:
            updates["max_tool_iterations_cloud"] = min(int(cloud_cap), effective_max_turns)
    if hasattr(base_ctx, "model_router"):
        updates["model_router"] = None
    if hasattr(base_ctx, "fallback"):
        updates["fallback"] = None
    if hasattr(base_ctx, "session_id"):
        updates["session_id"] = session_id
    if hasattr(base_ctx, "workspace_resolver"):
        ws = manifest.workspace
        updates["workspace_resolver"] = lambda _sid, _ws=ws: _ws
    if hasattr(base_ctx, "profile_resolver"):
        updates["profile_resolver"] = lambda *_args, _p=bot_profile: _p
    # Phase 5: register DelegateToBotTool dynamically on a cloned ToolRegistry (never mutating base_ctx).
    if (
        manifest.delegates_to
        and manifest.exposure == "internal"
        and bot_runner is not None
        and hasattr(base_ctx, "tool_registry")
    ):
        base_reg = getattr(base_ctx, "tool_registry", None)
        if base_reg is not None and hasattr(base_reg, "_tools"):
            from prometheus.tools.base import ToolRegistry
            from prometheus.tools.builtin.delegate_to_bot import DelegateToBotTool

            cloned_reg = ToolRegistry()
            cloned_reg._tools = dict(base_reg._tools)
            cloned_reg.register(
                DelegateToBotTool(
                    runner=bot_runner,
                    caller_holds_local_slot=bool(
                        not owner_chat
                        and (caller_holds_local_slot or local_priority_gate is not None)
                    ),
                    from_owner_chat=owner_chat,
                )
            )
            updates["tool_registry"] = cloned_reg
    if manifest.model.model and hasattr(base_ctx, "model"):
        updates["model"] = manifest.model.model
    if hasattr(base_ctx, "wrap_up_nudge_remaining"):
        updates["wrap_up_nudge_remaining"] = (
            _compute_wrap_up_threshold(effective_max_turns)
            if unattended
            else None
        )
    return dataclasses.replace(base_ctx, **updates)


async def default_app_turn_executor(
    app: Any,
    manifest: BotManifest,
    session_id: str,
    prompt: str,
    effective_max_turns: int,
    soul_text: str,
    *,
    delegated_by: str = "owner",
    partial_usage: dict[str, Any] | None = None,
    spend_ledger: BotSpendLedger | None = None,
    run_id: str | None = None,
    config: Mapping[str, Any] | None = None,
    unattended: bool = True,
    routine_id: str | None = None,
    now_provider: Callable[[], float | None] | None = None,
    bot_runner: Any | None = None,
    local_priority_gate: LocalInferenceGate | None = None,
    caller_holds_local_slot: bool = False,
    owner_chat: bool = False,
) -> BotTurnExecution:
    """Execute one bot turn through the daemon's real ``run_loop`` + ``session_mgr``.

    When *spend_ledger* is provided, wraps the live provider (and any side-model compactor
    provider) in :class:`_BotBudgetProviderProxy` so every round and side-model call checks
    and writes spend in real time.
    """
    from prometheus.engine.agent_loop import MaxTurnsExhausted, _StopReason, run_loop

    bridge = getattr(app.state, "ws_bridge", None)
    base_ctx = getattr(bridge, "loop_context", None) if bridge is not None else None
    if base_ctx is None:
        base_ctx = getattr(app.state, "loop_context", None)
    if base_ctx is None:
        raise RuntimeError("bot runner unavailable — daemon loop_context is not wired")

    session_mgr = getattr(bridge, "session_mgr", None) if bridge is not None else None
    if session_mgr is None:
        session_mgr = getattr(app.state, "session_mgr", None) or getattr(app.state, "session_manager", None)

    manifest.workspace.mkdir(parents=True, exist_ok=True)
    bot_ctx = build_bot_loop_context(
        base_ctx,
        manifest,
        session_id=session_id,
        effective_max_turns=effective_max_turns,
        soul_text=soul_text,
        delegated_by=delegated_by,
        spend_ledger=spend_ledger,
        run_id=run_id,
        config=config,
        unattended=unattended,
        routine_id=routine_id,
        now_provider=now_provider,
        bot_runner=bot_runner,
        local_priority_gate=local_priority_gate,
        caller_holds_local_slot=caller_holds_local_slot,
        owner_chat=owner_chat,
    )

    from contextlib import nullcontext

    from prometheus.engine.tool_context import bot_budget_meter_context

    reply_chunks: list[str] = []
    final_text = ""
    served_model = str(getattr(bot_ctx, "model", "") or manifest.model.model or "")
    total_in = 0
    total_out = 0
    stop_reason: str | None = None
    proxied_provider = getattr(bot_ctx, "provider", None)
    budget_proxy = proxied_provider if isinstance(proxied_provider, _BotBudgetProviderProxy) else None
    if partial_usage is not None:
        partial_usage["model"] = served_model
        partial_usage["provider_obj"] = (
            budget_proxy._provider if budget_proxy is not None else proxied_provider
        )
        partial_usage["billed_by_proxy"] = budget_proxy is not None

    meter_cm = bot_budget_meter_context(budget_proxy) if budget_proxy is not None else nullcontext()
    session = None
    original_len: int | None = None
    pre_compaction_tasks: set[Any] = set()
    # Keep the bot budget meter bound across the ENTIRE turn — including add_user_message
    # and persist_loop_result — so any background LCM compaction task scheduled by session
    # ingestion inherits RUN_BOT_BUDGET_METER and bills this bot's ledger and cap.
    with meter_cm:
        if session_mgr is not None:
            if hasattr(session_mgr, "rehydrate_if_cold"):
                session_mgr.rehydrate_if_cold(session_id)
            session = session_mgr.get_or_create(session_id)
            pre_compaction_tasks = set(getattr(session, "_compaction_tasks", ()) or ())
            session.add_user_message(prompt)
            messages = session.get_messages()
            original_len = len(messages)
        else:
            from prometheus.engine.messages import ConversationMessage, TextBlock

            messages = [ConversationMessage(role="user", content=[TextBlock(text=prompt)])]

        try:
            async for event, usage in run_loop(
                bot_ctx,
                messages,
                mode="agent",
                session_id=session_id,
                surface="bot",
            ):
                ev_name = type(event).__name__
                if ev_name in ("AssistantTextDelta", "TextDelta"):
                    delta = getattr(event, "text", "") or ""
                    if delta:
                        reply_chunks.append(delta)
                elif ev_name == "AssistantTurnComplete":
                    text = getattr(event, "text", None) or getattr(event, "final_text", None) or ""
                    if not text:
                        msg = getattr(event, "message", None)
                        if msg is not None and hasattr(msg, "text"):
                            text = msg.text or ""
                    if text:
                        final_text = text
                    ev_stop = getattr(event, "stop_reason", None)
                    if ev_stop in (_StopReason.ITERATION_LIMIT, _StopReason.MAX_TURNS):
                        stop_reason = "max_turns"
                    sm = getattr(event, "served_model", None)
                    if sm:
                        served_model = str(sm)
                    in_t, out_t = _extract_usage_tokens(usage)
                    total_in += in_t
                    total_out += out_t
                    if partial_usage is not None:
                        partial_usage["input_tokens"] = total_in
                        partial_usage["output_tokens"] = total_out
                        partial_usage["model"] = served_model
        except MaxTurnsExhausted as exc:
            stop_reason = "max_turns"
            if not final_text and not reply_chunks:
                final_text = exc.notice
        finally:
            if session is not None and original_len is not None and hasattr(session, "persist_loop_result"):
                try:
                    session.persist_loop_result(original_len)
                except Exception:  # noqa: BLE001
                    log.debug("bot turn persist_loop_result failed for %s", session_id, exc_info=True)
            # Compaction scheduled by this turn runs as a background task. It is NOT awaited here: this
            # code runs inside the run's wall-clock timeout, and a slow summarizer must never turn a
            # finished reply into a timeout. The runner settles these tasks after the timed section
            # (BotRunner._settle_compaction) and then refreshes the cost snapshot from the proxy.
            if session is not None and budget_proxy is not None and partial_usage is not None:
                partial_usage["_compaction_tasks"] = [
                    t
                    for t in list(getattr(session, "_compaction_tasks", ()) or ())
                    if t not in pre_compaction_tasks and not t.done()
                ]
                partial_usage["_budget_proxy"] = budget_proxy
            if budget_proxy is not None and partial_usage is not None:
                partial_usage["billed_by_proxy"] = budget_proxy.calls_billed > 0
                partial_usage["proxy_cost_usd"] = budget_proxy.recorded_cost_usd
                partial_usage["proxy_input_tokens"] = budget_proxy.recorded_input_tokens
                partial_usage["proxy_output_tokens"] = budget_proxy.recorded_output_tokens

    reply = final_text or "".join(reply_chunks)
    if budget_proxy is not None:
        return BotTurnExecution(
            reply=reply,
            model=served_model,
            input_tokens=budget_proxy.recorded_input_tokens or total_in,
            output_tokens=budget_proxy.recorded_output_tokens or total_out,
            provider_obj=budget_proxy._provider,
            cost_usd_override=budget_proxy.recorded_cost_usd,
            stop_reason=stop_reason,
        )
    return BotTurnExecution(
        reply=reply,
        model=served_model,
        input_tokens=total_in,
        output_tokens=total_out,
        provider_obj=proxied_provider,
        stop_reason=stop_reason,
    )


class BotRunner:
    """Executes every bot turn (manual, scheduled routine, or owner chat) under :class:`BotRunGuard`.

    Turns for the same ``bot_id`` are serialized by a per-bot ``asyncio.Lock`` so concurrent
    requests can never race past ``check_budget``. Partial token usage is persisted in a
    ``finally`` block even when a turn raises ``MaxTurnsExhausted``, errors, or is cancelled.
    """

    def __init__(
        self,
        *,
        registry: BotRegistry,
        spend_ledger: BotSpendLedger,
        config_provider: Callable[[], Mapping[str, Any]] | None = None,
        env_provider: Callable[[], Mapping[str, str]] | None = None,
        turn_executor: TurnExecutor | None = None,
        app: Any | None = None,
        history_limit: int = 200,
        local_gate: LocalInferenceGate | None = None,
        on_news: Callable[[BotRunEnd], Awaitable[None]] | None = None,
    ) -> None:
        self.registry = registry
        self.spend_ledger = spend_ledger
        self._config_provider = config_provider or (lambda: {})
        self._env_provider = env_provider or (lambda: os.environ)
        self._turn_executor = turn_executor
        self._app = app
        self._local_gate = local_gate
        self._active_tasks: dict[str, set[asyncio.Task[Any]]] = {}
        self._bot_locks: dict[str, asyncio.Lock] = {}
        # Active wait-for edges (waiting_bot_id -> target_bot_id) for AB-BA deadlock detection.
        self._waiting_for: dict[str, str] = {}
        # Bots currently executing inside (or inheriting) a LocalInferenceGate background slot,
        # so delegated peer handoffs re-enter the caller's slot instead of deadlocking.
        self._local_slot_holders: set[str] = set()
        # Bots whose current turn is the owner's live chat, or work handed off from one. Their handoffs
        # are part of that chat: never queued for a background slot and never yielding (only one turn
        # per bot runs at a time, under its per-bot lock, so a bot id names exactly one turn).
        self._owner_chat_bots: set[str] = set()
        self._run_history: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=max(1, history_limit)
        )
        self._last_run_by_bot: dict[str, dict[str, Any]] = {}
        # Told when a run of a bot with ``notify: news`` ended with something for its owner (push/bot_news.py), in a
        # task of its own, held here until it is done: a slow push never holds up a run's end.
        self._on_news = on_news
        self._news_tasks: set[asyncio.Task[None]] = set()

    @property
    def run_history(self) -> list[dict[str, Any]]:
        """Recent bot run history across scheduled routines and manual turns."""
        return [dict(item) for item in self._run_history]

    def last_run(self, bot_id: str) -> dict[str, Any] | None:
        """Most recent recorded run entry for *bot_id*, or ``None`` if never run."""
        entry = self._last_run_by_bot.get(bot_id)
        return dict(entry) if entry is not None else None

    def recent_runs(self, bot_id: str | None = None, *, limit: int = 20) -> list[dict[str, Any]]:
        """Most recent bot runs (newest first), optionally filtered to *bot_id*."""
        cap = max(1, min(200, int(limit)))
        out: list[dict[str, Any]] = []
        for item in reversed(self._run_history):
            if bot_id is not None and item.get("bot_id") != bot_id:
                continue
            out.append(dict(item))
            if len(out) >= cap:
                break
        return out

    def run_summary(self, *, window_seconds: float = 86400.0, now: float | None = None) -> dict[str, Any]:
        """Compact operational summary of bot runs within the last *window_seconds*."""
        ref = float(now) if now is not None else time.time()
        cutoff = ref - max(60.0, float(window_seconds))
        total = completed = failed = timed_out = budget_exceeded = cancelled = paused = max_turns = catch_up = 0
        cost_usd = 0.0
        for item in self._run_history:
            ts = item.get("finished_at") or item.get("started_at") or 0.0
            if not isinstance(ts, (int, float)) or float(ts) < cutoff:
                continue
            total += 1
            st = str(item.get("status") or "")
            if st == "completed":
                completed += 1
            elif st == "failed":
                failed += 1
            elif st == "timed_out":
                timed_out += 1
            elif st == "budget_exceeded":
                budget_exceeded += 1
            elif st == "cancelled":
                cancelled += 1
            elif st == "paused":
                paused += 1
            elif st == "max_turns":
                max_turns += 1
            if item.get("catch_up") is True:
                catch_up += 1
            c = item.get("cost_usd")
            if isinstance(c, (int, float)) and math.isfinite(float(c)) and float(c) > 0:
                cost_usd += float(c)
        return {
            "window_hours": round(max(60.0, float(window_seconds)) / 3600.0, 2),
            "total": total,
            "completed": completed,
            "failed": failed,
            "timed_out": timed_out,
            "budget_exceeded": budget_exceeded,
            "cancelled": cancelled,
            "paused": paused,
            "max_turns": max_turns,
            "catch_up": catch_up,
            "cost_usd": round(cost_usd, 4),
        }

    def bot_holds_local_slot(self, bot_id: str) -> bool:
        """Return True while *bot_id* is executing under an active local background slot."""
        return bot_id in self._local_slot_holders

    @property
    def local_inference_gate(self) -> LocalInferenceGate:
        """The local-model priority gate this runner queues on (the daemon-wide one unless injected)."""
        return self._local_gate if self._local_gate is not None else get_local_inference_gate()

    def bot_serves_owner_chat(self, bot_id: str) -> bool:
        """Return True while *bot_id*'s current turn is the owner's live chat or work handed off from it."""
        return bot_id in self._owner_chat_bots

    def _effective_local_gate(self, cfg: Mapping[str, Any] | None = None) -> LocalInferenceGate:
        gate = self._local_gate if self._local_gate is not None else get_local_inference_gate()
        if isinstance(cfg, Mapping):
            bots_cfg = cfg.get("bots")
            if isinstance(bots_cfg, Mapping) and "max_concurrent_local_background" in bots_cfg:
                raw_lim = bots_cfg.get("max_concurrent_local_background", 1)
                if isinstance(raw_lim, int) and not isinstance(raw_lim, bool):
                    gate.set_max_concurrent_bg(raw_lim)
                else:
                    gate.set_max_concurrent_bg(DEFAULT_MAX_CONCURRENT_LOCAL_BG)
        return gate

    def _record_run(
        self,
        *,
        bot_id: str,
        status: str,
        finished_at: float,
        started_at: float | None = None,
        routine_id: str | None = None,
        run_id: str | None = None,
        cost_usd: float | None = None,
        error: str | None = None,
        stop_reason: str | None = None,
        catch_up: bool = False,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "bot_id": bot_id,
            "routine_id": routine_id,
            "status": status,
            "started_at": started_at if started_at is not None else finished_at,
            "finished_at": finished_at,
        }
        if run_id is not None:
            entry["run_id"] = run_id
        if cost_usd is not None:
            entry["cost_usd"] = round(float(cost_usd), 6)
        if error is not None:
            entry["error"] = error
        if stop_reason is not None:
            entry["stop_reason"] = stop_reason
        if catch_up:
            entry["catch_up"] = True
        self._run_history.append(entry)
        self._last_run_by_bot[bot_id] = entry
        return dict(entry)

    def _tell_news(self, bot_id: str, session_id: str, *, began_at: float | None, failed: bool) -> None:
        """Say that a run ended with something for its owner, if the bot's switch is on. Never raises.

        The switch is read from the manifest as it is NOW, not as it was when the run began: switched off (or the bot
        deleted, or its manifest broken) while the run went on means nothing is sent."""
        if self._on_news is None:
            return
        try:
            if self._resolve_manifest(bot_id).notify != "news":
                return
            began = began_at if began_at is not None else time.time()
            task = asyncio.ensure_future(
                self._on_news(BotRunEnd(bot_id, session_id, began_at=began, failed=failed))
            )
        except Exception:  # noqa: BLE001 - the run has ended, and how it ended stands
            log.warning("bot %s: its news could not be told", bot_id, exc_info=True)
            return
        self._news_tasks.add(task)
        task.add_done_callback(self._news_told)

    def _news_told(self, task: asyncio.Task[None]) -> None:
        self._news_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.warning("bot news failed: %s", type(task.exception()).__name__)

    @staticmethod
    async def _settle_compaction(partial_usage: dict[str, Any]) -> None:
        """Wait (bounded, outside the run timeout) for LCM compaction scheduled by the turn, then refresh the
        proxy cost snapshot so ``cost_usd`` includes it. Every compaction call is already billed per call in the
        ledger; this only keeps the reported figure honest."""
        tasks = partial_usage.pop("_compaction_tasks", None) or []
        proxy = partial_usage.pop("_budget_proxy", None)
        pending = [t for t in tasks if not t.done()]
        if pending:
            try:
                await asyncio.wait(pending, timeout=_COMPACTION_SETTLE_SECONDS)
            except Exception:  # noqa: BLE001
                log.debug("bot turn compaction settle failed", exc_info=True)
        if proxy is not None:
            partial_usage["billed_by_proxy"] = proxy.calls_billed > 0
            partial_usage["proxy_cost_usd"] = proxy.recorded_cost_usd
            partial_usage["proxy_input_tokens"] = proxy.recorded_input_tokens
            partial_usage["proxy_output_tokens"] = proxy.recorded_output_tokens

    def _lock_for(self, bot_id: str) -> asyncio.Lock:
        lock = self._bot_locks.get(bot_id)
        if lock is None:
            lock = asyncio.Lock()
            self._bot_locks[bot_id] = lock
        return lock

    def _guard(self) -> BotRunGuard:
        return BotRunGuard(
            spend_ledger=self.spend_ledger,
            config=self._config_provider() or {},
            env=self._env_provider(),
        )

    def _resolve_manifest(self, bot_id: str) -> BotManifest:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            raise BotManifestError(f"invalid bot_id: {bot_id!r}")
        self.registry.reload(
            config=self._config_provider() or {},
            env=self._env_provider(),
        )
        manifest = self.registry.get(bot_id)
        if manifest is None:
            raise LookupError(f"unknown bot: {bot_id!r}")
        return manifest

    def _bot_root_for(self, manifest: BotManifest) -> Path | None:
        cand = self.registry.bots_dir / manifest.id
        return cand if cand.is_dir() else None

    def _track_task(self, bot_id: str, task: asyncio.Task[Any]) -> set[asyncio.Task[Any]]:
        bucket = self._active_tasks.setdefault(bot_id, set())
        bucket.add(task)
        return bucket

    def cancel_bot(self, bot_id: str) -> int:
        """Cancel all currently running child turn tasks for *bot_id*."""
        bucket = list(self._active_tasks.get(bot_id, ()))
        cancelled = 0
        for task in bucket:
            if not task.done():
                task.cancel()
                cancelled += 1
        return cancelled

    def active_count(self, bot_id: str | None = None) -> int:
        if bot_id is not None:
            return sum(1 for t in self._active_tasks.get(bot_id, ()) if not t.done())
        return sum(
            sum(1 for t in bucket if not t.done())
            for bucket in self._active_tasks.values()
        )

    def _record_turn_usage(
        self,
        manifest: BotManifest,
        execution: BotTurnExecution,
        *,
        run_id: str,
        now: float | None,
    ) -> float:
        if execution.cost_usd_override is not None:
            self.spend_ledger.record_spend(
                manifest.id,
                execution.cost_usd_override,
                now=now,
                provider=execution.provider or manifest.model.backend,
                plan=execution.plan or manifest.model.plan,
                model=execution.model or manifest.model.model,
                input_tokens=execution.input_tokens,
                output_tokens=execution.output_tokens,
                billing_mode=execution.billing_mode,
                run_id=run_id,
            )
            return float(execution.cost_usd_override)
        return self.spend_ledger.record_usage_row(
            manifest.id,
            model=execution.model or manifest.model.model or "",
            input_tokens=execution.input_tokens,
            output_tokens=execution.output_tokens,
            provider=execution.provider or manifest.model.backend,
            plan=execution.plan or manifest.model.plan,
            billing_mode=execution.billing_mode,
            provider_obj=execution.provider_obj,
            run_id=run_id,
            now=now,
        )

    def _record_partial_usage_if_any(
        self,
        manifest: BotManifest,
        partial: Mapping[str, Any],
        *,
        run_id: str,
        now: float | None,
    ) -> None:
        in_tok = max(0, int(partial.get("input_tokens") or 0))
        out_tok = max(0, int(partial.get("output_tokens") or 0))
        if in_tok <= 0 and out_tok <= 0:
            return
        self.spend_ledger.record_usage_row(
            manifest.id,
            model=str(partial.get("model") or manifest.model.model or ""),
            input_tokens=in_tok,
            output_tokens=out_tok,
            provider=partial.get("provider") or manifest.model.backend,
            plan=partial.get("plan") or manifest.model.plan,
            billing_mode=partial.get("billing_mode"),
            provider_obj=partial.get("provider_obj"),
            run_id=run_id,
            now=now,
        )

    @contextlib.asynccontextmanager
    async def _acquire_bot_lock(
        self,
        target_bot_id: str,
        *,
        delegation_chain: tuple[str, ...] | None = None,
        lock_timeout_seconds: float | None = None,
    ) -> AsyncIterator[None]:
        """Acquire the per-bot lock with wait-for cycle detection and bounded delegation wait."""
        lock = self._lock_for(target_bot_id)
        caller_id = self._enter_wait_for(target_bot_id, delegation_chain)
        try:
            if lock_timeout_seconds is not None and lock_timeout_seconds > 0:
                try:
                    await asyncio.wait_for(lock.acquire(), timeout=lock_timeout_seconds)
                except asyncio.TimeoutError as exc:
                    raise RuntimeError(
                        f"bot {target_bot_id!r} is busy; delegation lock acquisition timed out"
                    ) from exc
            else:
                await lock.acquire()
        finally:
            if caller_id is not None and self._waiting_for.get(caller_id) == target_bot_id:
                self._waiting_for.pop(caller_id, None)
        try:
            yield
        finally:
            lock.release()

    async def _take_local_slot_then_lock(
        self,
        bot_id: str,
        gate: LocalInferenceGate,
        *,
        clock: RunQueueClock,
        run_stack: contextlib.AsyncExitStack,
        bot_lock: contextlib.AsyncExitStack,
        delegation_chain: tuple[str, ...] | None,
        lock_wait_cap: float | None,
    ) -> None:
        """Queue for a background slot on the local model, then take *bot_id*'s lock.

        A queued run never holds a slot while it waits for its own bot's lock: that lock may be
        held by a turn that has no slot (an attended run, the owner's chat) and that then hands
        work to a local bot needing the slot, which would deadlock. So the run waits for the lock
        to be free (holding nothing, and without queueing on it), queues for the slot (without the
        lock), and takes the lock only if it is free at once; if not, it gives the slot back and
        starts over. The slot is
        pushed on *run_stack* (released when the run ends), the lock on *bot_lock*."""
        lock = self._lock_for(bot_id)
        deadline = time.monotonic() + lock_wait_cap if lock_wait_cap is not None and lock_wait_cap > 0 else None
        while True:
            if self._bot_lock_busy(lock):
                # Wait for the lock to be free without queueing on it (two queued runs of one bot
                # queued on the lock would keep handing it to each other and never take a slot).
                with clock.waiting_for_bot():
                    caller_id = self._enter_wait_for(bot_id, delegation_chain)
                    try:
                        while self._bot_lock_busy(lock):
                            if deadline is not None and time.monotonic() >= deadline:
                                raise RuntimeError(
                                    f"bot {bot_id!r} is busy; delegation lock acquisition timed out"
                                )
                            await asyncio.sleep(_BOT_LOCK_POLL_SECONDS)
                    finally:
                        if caller_id is not None and self._waiting_for.get(caller_id) == bot_id:
                            self._waiting_for.pop(caller_id, None)
            slot = contextlib.AsyncExitStack()
            await slot.enter_async_context(gate.background())
            taken = False
            try:
                # asyncio.Lock has no try-acquire. When it is free and nobody is waiting for it,
                # acquire() completes without suspending, so the run never waits here with the slot.
                if not self._bot_lock_busy(lock):
                    await lock.acquire()
                    bot_lock.callback(lock.release)
                    taken = True
            finally:
                if not taken:
                    await slot.aclose()
            if taken:
                run_stack.push_async_callback(slot.aclose)
                return

    def _enter_wait_for(self, target_bot_id: str, delegation_chain: tuple[str, ...] | None) -> str | None:
        """Record that a delegated run's caller waits for *target_bot_id*, refusing a wait cycle."""
        if not delegation_chain:
            return None
        chain_set = set(delegation_chain)
        caller_id = delegation_chain[-1]
        cur: str | None = target_bot_id
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            if cur in chain_set:
                raise RuntimeError(
                    f"bot delegation deadlock detected: {caller_id!r} -> {target_bot_id!r} "
                    f"conflicts with active wait cycle involving {cur!r}"
                )
            seen.add(cur)
            cur = self._waiting_for.get(cur)
        self._waiting_for[caller_id] = target_bot_id
        return caller_id

    @staticmethod
    def _bot_lock_busy(lock: asyncio.Lock) -> bool:
        """True unless *lock* is free with nobody waiting for it (then acquire() takes it at once)."""
        waiters = getattr(lock, "_waiters", None) or ()
        return lock.locked() or any(not w.cancelled() for w in waiters)

    @staticmethod
    async def _await_run(
        task: asyncio.Task[_T],
        clock: RunQueueClock,
        *,
        run_timeout: float,
        queue_timeout: float,
        bot_id: str,
    ) -> _T:
        """Await *task*, timing out on running time only.

        Time the run spends queued for the local model (a background slot, or yielding to the owner's
        chats) counts against *queue_timeout* instead of *run_timeout*, and ends in
        :class:`LocalModelQueueTimeout`. Time spent waiting for the bot's own earlier turn counts
        against neither (a delegated handoff bounds that wait itself)."""
        while True:
            now = time.monotonic()
            left: float | None
            if clock.is_waiting_for_local_model:
                waited = clock.local_model_wait_seconds(now)
                left = queue_timeout - waited
                if left <= 0:
                    raise LocalModelQueueTimeout(
                        f"bot {bot_id!r} gave up after waiting {_format_wait(waited)} for the local model "
                        "(other bot runs or the owner's chats were using it); "
                        "bots.local_queue_timeout_seconds caps that wait"
                    )
            elif clock.is_waiting:
                left = None
            else:
                left = run_timeout - clock.running_seconds(now)
                if left <= 0:
                    raise asyncio.TimeoutError()
            clock.changed.clear()
            changed = asyncio.ensure_future(clock.changed.wait())
            try:
                await asyncio.wait({task, changed}, timeout=left, return_when=asyncio.FIRST_COMPLETED)
            finally:
                changed.cancel()
            if task.done():
                return task.result()

    async def run_turn(
        self,
        bot_id: str,
        prompt: str,
        *,
        session_suffix: str = "main",
        routine_id: str | None = None,
        requested_max_turns: int | None = None,
        now: float | None = None,
        unattended: bool = True,
        timeout_seconds: float | None = None,
        delegated_by: str | None = None,
        delegation_chain: tuple[str, ...] | None = None,
        catch_up: bool = False,
        caller_holds_local_slot: bool = False,
        from_owner_chat: bool = False,
        on_run_start: Callable[[], None] | None = None,
    ) -> BotTurnResult:
        """Run one guarded bot turn (manual run-now, routine, trigger, or peer handoff) and persist real usage spend.

        Defaults to ``unattended=True`` (approvals fail closed with zero wait). Both unattended
        and attended manual runs enforce a configurable wall-clock cap (``bots.*_run_timeout_seconds``)
        so a stalled run cannot hold the per-bot lock indefinitely. Spend is stamped at record time
        (``now=None`` unless an explicit clock override is supplied).

        An unattended run on a local backend first queues for a background slot on the local model,
        WITHOUT this bot's lock, so the owner's chat with the bot and handoffs to it are not held up
        by a run that has not started. Queue time (and time yielding to the owner's chats) is not
        part of the run timeout; ``bots.local_queue_timeout_seconds`` caps it. Pause Everything,
        disable and delete drop a queued run, and a run that was queued across a pause never starts.

        ``caller_holds_local_slot`` and ``from_owner_chat`` are honoured only on a delegated handoff
        (non-empty ``delegation_chain``). ``from_owner_chat`` marks work handed off from the owner's
        live chat: it is part of that chat, so it never queues and never yields, and on a local
        model it counts as interactive work itself. It changes queueing only: the run stays
        unattended for approvals.

        ``on_run_start`` is called once, when the run begins: every check has passed and nothing is
        queued any more. An error raised before it means the run never started and did nothing; an
        error after it (a pause, the budget, a timeout) may follow actions the run already took.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        manifest = self._resolve_manifest(bot_id)
        if delegation_chain and manifest.exposure != "internal":
            raise BotManifestError(
                f"bot {manifest.id!r} cannot receive delegated handoffs because its exposure is "
                f"{manifest.exposure!r} (only 'internal' bots may be delegation targets)"
            )
        cfg = self._config_provider() or {}
        effective_unattended = True if (routine_id or delegation_chain) else bool(unattended)
        owner_chain = bool(delegation_chain and from_owner_chat)
        # Option A (re-entrant local slot): only honored on an actual delegated handoff. While the
        # caller is awaiting delegate_to_bot it is idle and already owns a local background slot;
        # re-entering that slot prevents self-deadlock on A -> B (and A -> B -> C, including
        # A(local) -> B(cloud) -> C(local)) under max_concurrent_bg=1 while keeping local inference
        # serialized and still yielding to interactive turns.
        caller_slot_held = bool(delegation_chain and caller_holds_local_slot and not owner_chain)
        gate = (
            self._effective_local_gate(cfg)
            if effective_unattended and is_local_bot_backend(
                manifest.model.backend, manifest.model.plan,
                manifest.model.base_url or resolve_model_base_url(cfg.get("model") or {}),
            )
            else None
        )
        bg_gate = gate if not owner_chain else None
        interactive_gate = gate if owner_chain else None
        needs_new_local_slot = bool(bg_gate is not None and not caller_slot_held)
        run_holds_local_slot = bool(bg_gate is not None or caller_slot_held)

        if timeout_seconds is not None and timeout_seconds > 0:
            lock_wait_cap: float | None = min(float(timeout_seconds), _DELEGATION_LOCK_TIMEOUT_SECONDS)
        elif delegation_chain:
            lock_wait_cap = min(
                _configured_run_timeout(cfg, unattended=effective_unattended),
                _DELEGATION_LOCK_TIMEOUT_SECONDS,
            )
        else:
            lock_wait_cap = None

        if timeout_seconds is not None and timeout_seconds > 0:
            effective_timeout = min(float(timeout_seconds), _MAX_BOT_RUN_TIMEOUT_SECONDS)
        else:
            effective_timeout = _configured_run_timeout(cfg, unattended=effective_unattended)
            if (
                effective_unattended
                and manifest.approval_mode == "ask"
                and manifest.exposure == "internal"
            ):
                from prometheus.permissions.approval_queue import DEFAULT_APPROVAL_TIMEOUT_SECONDS

                bots_cfg = cfg.get("bots", {}) if isinstance(cfg, Mapping) else {}
                raw_wait = (
                    bots_cfg.get(
                        "unattended_approval_timeout_seconds",
                        DEFAULT_APPROVAL_TIMEOUT_SECONDS,
                    )
                    if isinstance(bots_cfg, Mapping)
                    else DEFAULT_APPROVAL_TIMEOUT_SECONDS
                )
                wait_budget = (
                    float(raw_wait)
                    if not isinstance(raw_wait, bool)
                    and isinstance(raw_wait, (int, float))
                    and math.isfinite(float(raw_wait))
                    and float(raw_wait) > 0
                    else float(DEFAULT_APPROVAL_TIMEOUT_SECONDS)
                )
                effective_timeout = min(
                    effective_timeout + wait_budget,
                    _MAX_BOT_RUN_TIMEOUT_SECONDS,
                )
        queue_timeout = _configured_local_queue_timeout(cfg)

        run_id = uuid.uuid4().hex
        started_ts = float(now) if now is not None else time.time()
        # A Pause Everything + resume while this run waits (queue or lock) changes the saved resume
        # record; compared by value, so a wall-clock step cannot refuse later runs.
        resumed_at_queued = _last_resumed_at()
        effective_delegated_by = (
            delegated_by
            if isinstance(delegated_by, str) and delegated_by.strip()
            else (f"bot_routine:{routine_id}" if routine_id else "owner")
        )
        partial_usage: dict[str, Any] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "model": manifest.model.model or "",
            "provider_obj": None,
            "billed_by_proxy": False,
        }
        now_fn = (lambda: now) if now is not None else None
        soul_text = ""
        began_at: float | None = None
        # Nobody is watching: not a run a person attends, and not work another bot handed over, which ends in that
        # bot's own run.
        unwatched = effective_unattended and not delegation_chain

        async def _execute_inner(session_id: str, effective_max_turns: int) -> BotTurnExecution:
            if self._turn_executor is not None:
                return await self._turn_executor(
                    manifest, session_id, prompt.strip(), effective_max_turns, soul_text
                )
            if self._app is not None:
                return await default_app_turn_executor(
                    self._app,
                    manifest,
                    session_id,
                    prompt.strip(),
                    effective_max_turns,
                    soul_text,
                    delegated_by=effective_delegated_by,
                    partial_usage=partial_usage,
                    spend_ledger=self.spend_ledger,
                    run_id=run_id,
                    config=cfg,
                    unattended=effective_unattended,
                    routine_id=routine_id,
                    now_provider=now_fn,
                    bot_runner=self,
                    local_priority_gate=bg_gate,
                    caller_holds_local_slot=run_holds_local_slot,
                    owner_chat=owner_chain,
                )
            raise RuntimeError("no bot turn executor wired")

        async def _execute(session_id: str, effective_max_turns: int) -> BotTurnExecution:
            nonlocal began_at
            began_at = time.time()
            if on_run_start is not None:
                try:
                    on_run_start()
                except Exception:  # noqa: BLE001
                    log.warning("bot %s: on_run_start callback raised", manifest.id, exc_info=True)
            if owner_chain:
                self._owner_chat_bots.add(manifest.id)
                try:
                    if interactive_gate is not None:
                        # Local work for the owner's live chat: background bots yield to it.
                        async with interactive_gate.interactive():
                            return await _execute_inner(session_id, effective_max_turns)
                    return await _execute_inner(session_id, effective_max_turns)
                finally:
                    self._owner_chat_bots.discard(manifest.id)
            if run_holds_local_slot:
                self._local_slot_holders.add(manifest.id)
                try:
                    return await _execute_inner(session_id, effective_max_turns)
                finally:
                    self._local_slot_holders.discard(manifest.id)
            return await _execute_inner(session_id, effective_max_turns)

        async def _queue_then_run() -> BotTurnExecution:
            nonlocal manifest, soul_text
            async with contextlib.AsyncExitStack() as stack:
                # This bot's lock is held on run_turn's own stack (bot_lock), not this one: it stays
                # held until the run's spend and history are recorded, so the bot's next turn sees
                # this run's spend.
                if bg_gate is not None and needs_new_local_slot:
                    # Refuse at once a run that could not start (disabled, paused, over budget...)
                    # rather than after it waited its turn; BotRunGuard.run checks again at the start.
                    self._guard().precheck(manifest, now=now, delegation_chain=delegation_chain)
                    await self._take_local_slot_then_lock(
                        manifest.id,
                        bg_gate,
                        clock=clock,
                        run_stack=stack,
                        bot_lock=bot_lock,
                        delegation_chain=delegation_chain,
                        lock_wait_cap=lock_wait_cap if delegation_chain else None,
                    )
                else:
                    with clock.waiting_for_bot():
                        await bot_lock.enter_async_context(
                            self._acquire_bot_lock(
                                manifest.id,
                                delegation_chain=delegation_chain,
                                lock_timeout_seconds=lock_wait_cap if delegation_chain else None,
                            )
                        )
                # The run can start now. Re-validate: the bot may have been edited, disabled or
                # deleted, or the routine removed or disabled, while this run waited, and a run that
                # was queued across a Pause Everything must not start after the resume.
                manifest = self._resolve_manifest(bot_id)
                if delegation_chain and manifest.exposure != "internal":
                    raise BotManifestError(
                        f"bot {manifest.id!r} cannot receive delegated handoffs because its exposure is "
                        f"{manifest.exposure!r} (only 'internal' bots may be delegation targets)"
                    )
                if routine_id is not None:
                    routine = next((r for r in manifest.routines if r.id == routine_id), None)
                    if routine is None:
                        raise LookupError(f"unknown routine {routine_id!r} for bot {bot_id!r}")
                    if not routine.enabled:
                        raise BotManifestError(f"routine {routine_id!r} for bot {bot_id!r} is disabled")
                resumed_at = _last_resumed_at()
                if resumed_at is not None and resumed_at != resumed_at_queued:
                    raise _pause.Paused(_pause.current() or _pause.PauseInfo(since=resumed_at, by="unknown"))
                soul_text = resolve_bot_soul(manifest, bot_root=self._bot_root_for(manifest))
                partial_usage["model"] = manifest.model.model or ""
                return await self._guard().run(
                    manifest,
                    _execute,
                    session_suffix=session_suffix,
                    requested_max_turns=requested_max_turns,
                    now=now,
                    unattended=effective_unattended,
                    delegation_chain=delegation_chain,
                )

        # A delegated run's clock has its caller's as parent: while this run waits for the local
        # model, so does the caller (which only waits for this run).
        clock = RunQueueClock(parent=current_run_clock() if delegation_chain else None)
        # Run inside a dedicated child task with a fresh contextvars.Context so:
        # 1) cancel_bot() NEVER cancels a caller's outer task (B-5), and
        # 2) zero ambient caller ContextVars (TURN_MCP_HEADERS, OWNER_APPROVED,
        #    RUN_BOT_BUDGET_METER, etc.) can ever bleed into the target bot run.
        # The one variable set in it is this run's own queue clock. The whole run, queue included,
        # is a pause-tracked turn: Pause Everything drops it whether it is queued or running.
        run_ctx = contextvars.Context()
        bind_run_clock(run_ctx, clock)
        bot_lock = contextlib.AsyncExitStack()
        child_task: asyncio.Task[BotTurnExecution] = asyncio.create_task(
            _pause.run_as_turn(_queue_then_run()),
            context=run_ctx,
        )
        try:
            bucket = self._track_task(manifest.id, child_task)
            execution: BotTurnExecution | None = None
            try:
                execution = await self._await_run(
                    child_task,
                    clock,
                    run_timeout=effective_timeout,
                    queue_timeout=queue_timeout,
                    bot_id=manifest.id,
                )
            except BaseException as exc:
                if not child_task.done():
                    child_task.cancel()
                    try:
                        await child_task
                    except BaseException:
                        pass
                finished_ts = float(now) if now is not None else time.time()
                from prometheus.engine.agent_loop import MaxTurnsExhausted

                err_stop_reason: str | None = None
                if isinstance(exc, _pause.Paused):
                    err_status, err_msg = "paused", None
                elif isinstance(exc, BotBudgetExceededError):
                    err_status, err_msg = "budget_exceeded", str(exc)
                elif isinstance(exc, MaxTurnsExhausted):
                    err_status, err_msg, err_stop_reason = "max_turns", str(exc), "max_turns"
                elif isinstance(exc, LocalModelQueueTimeout):
                    err_status, err_msg = "timed_out", str(exc)
                elif isinstance(exc, asyncio.TimeoutError):
                    err_status, err_msg = "timed_out", None
                elif isinstance(exc, asyncio.CancelledError):
                    err_status, err_msg = "cancelled", None
                else:
                    err_status, err_msg = "failed", str(exc)
                self._record_run(
                    bot_id=manifest.id,
                    status=err_status,
                    started_at=started_ts,
                    finished_at=finished_ts,
                    routine_id=routine_id,
                    run_id=run_id,
                    error=err_msg,
                    stop_reason=err_stop_reason,
                    catch_up=catch_up,
                )
                # A run that did not get done is news too: one that began and broke off, or gave up waiting for the
                # local model. Not one that was stopped or paused, nor one that was refused before it began.
                broke_off = began_at is not None and err_status in ("failed", "timed_out", "budget_exceeded", "max_turns")
                if unwatched and (broke_off or isinstance(exc, LocalModelQueueTimeout)):
                    self._tell_news(
                        manifest.id,
                        manifest.session_id(session_suffix),
                        began_at=began_at,
                        failed=err_status != "max_turns",
                    )
                raise
            finally:
                clock.close()
                bucket.discard(child_task)
                if execution is None and not partial_usage.get("billed_by_proxy"):
                    # Stamp at record time (now=None unless explicit test override) and fail closed
                    # on ledger errors (never silently swallow spend-ledger corruption).
                    self._record_partial_usage_if_any(
                        manifest, partial_usage, run_id=run_id, now=now
                    )

            await self._settle_compaction(partial_usage)
            if partial_usage.get("billed_by_proxy"):
                cost_usd = float(partial_usage.get("proxy_cost_usd") or 0.0)
            else:
                cost_usd = self._record_turn_usage(manifest, execution, run_id=run_id, now=now)
            spent_today = self.spend_ledger.spent_today(manifest.id, now=now)
            remaining = self.spend_ledger.remaining_usd(
                manifest.id, manifest.limits.spend_daily_usd, now=now
            )
            finished_ts = float(now) if now is not None else time.time()
            run_status = "max_turns" if execution.stop_reason == "max_turns" else "completed"
            self._record_run(
                bot_id=manifest.id,
                status=run_status,
                started_at=started_ts,
                finished_at=finished_ts,
                routine_id=routine_id,
                run_id=run_id,
                cost_usd=cost_usd,
                stop_reason=execution.stop_reason,
                catch_up=catch_up,
            )
            # Something in its chat. Stopping at the turn limit is not a failure, and the chat says so.
            if unwatched and execution.reply.strip():
                self._tell_news(
                    manifest.id, manifest.session_id(session_suffix), began_at=began_at, failed=False
                )
            return BotTurnResult(
                run_id=run_id,
                bot_id=manifest.id,
                session_id=manifest.session_id(session_suffix),
                reply=execution.reply,
                model=execution.model or manifest.model.model or "",
                provider=execution.provider or manifest.model.backend,
                plan=execution.plan or manifest.model.plan,
                input_tokens=execution.input_tokens,
                output_tokens=execution.output_tokens,
                cost_usd=cost_usd,
                spent_today_usd=spent_today,
                remaining_usd=remaining,
                routine_id=routine_id,
                status=run_status,
                stop_reason=execution.stop_reason,
            )
        finally:
            # Released only now, after this run's spend and history are recorded (the next turn of
            # this bot must see them); the child's local-model slot was already freed when it ended.
            await bot_lock.aclose()

    async def run_routine(
        self,
        bot_id: str,
        routine_id: str,
        *,
        requested_max_turns: int | None = None,
        now: float | None = None,
        timeout_seconds: float | None = None,
        tz: tzinfo | None = None,
        catch_up: bool = False,
        scheduled_for: str | None = None,
    ) -> BotTurnResult:
        """Execute a declared routine for *bot_id* strictly unattended through :meth:`run_turn`."""
        manifest = self._resolve_manifest(bot_id)
        routine = next((r for r in manifest.routines if r.id == routine_id), None)
        if routine is None:
            raise LookupError(f"unknown routine {routine_id!r} for bot {bot_id!r}")
        if not routine.enabled:
            raise BotManifestError(f"routine {routine_id!r} for bot {bot_id!r} is disabled")
        cfg = self._config_provider() or {}
        routine_tz = tz if tz is not None else _resolve_routine_tz(cfg)
        base_prompt = routine.prompt
        if catch_up:
            note = (
                f"[Catch-up run — originally scheduled for {scheduled_for}; host was asleep/offline]"
                if scheduled_for
                else "[Catch-up run — missed while host was asleep/offline]"
            )
            base_prompt = f"{note}\n\n{base_prompt.strip()}"
        stamped_prompt = _format_routine_prompt(base_prompt, now=now, tz=routine_tz)
        return await self.run_turn(
            bot_id,
            stamped_prompt,
            session_suffix=f"routine-{routine.id}",
            routine_id=routine.id,
            requested_max_turns=requested_max_turns,
            now=now,
            unattended=True,
            timeout_seconds=timeout_seconds,
            catch_up=catch_up,
        )

    async def run_guarded_session_turn(
        self,
        bot_id: str,
        session_id: str,
        coro_factory: Callable[
            [BotManifest, str, int, str, dict[str, Any]],
            Awaitable[tuple[Any, BotTurnExecution | None]],
        ],
        *,
        now: float | None = None,
    ) -> Any:
        """Wrap an attended owner chat turn on ``bot:<id>:<suffix>`` inside :class:`BotRunGuard`."""
        clean_sid = session_id.strip()
        manifest = self._resolve_manifest(bot_id)
        async with self._lock_for(manifest.id):
            manifest = self._resolve_manifest(bot_id)
            soul_text = resolve_bot_soul(manifest, bot_root=self._bot_root_for(manifest))
            prefix = f"bot:{manifest.id}:"
            suffix = clean_sid[len(prefix):] if clean_sid.startswith(prefix) else "main"
            if not suffix:
                suffix = "main"
            run_id = uuid.uuid4().hex
            partial_usage: dict[str, Any] = {
                "input_tokens": 0,
                "output_tokens": 0,
                "model": manifest.model.model or "",
                "provider_obj": None,
                "billed_by_proxy": False,
                "run_id": run_id,
                "spend_ledger": self.spend_ledger,
                "config": self._config_provider() or {},
            }

            async def _wrapped(guarded_sid: str, effective_max_turns: int) -> tuple[Any, BotTurnExecution | None]:
                # The owner's live chat: work this bot hands off is part of it (no queue, no yielding).
                self._owner_chat_bots.add(manifest.id)
                try:
                    return await coro_factory(
                        manifest, soul_text, effective_max_turns, guarded_sid, partial_usage
                    )
                finally:
                    self._owner_chat_bots.discard(manifest.id)

            child_task: asyncio.Task[tuple[Any, BotTurnExecution | None]] = asyncio.create_task(
                self._guard().run(
                    manifest,
                    _wrapped,
                    session_suffix=suffix,
                    now=now,
                    unattended=False,
                )
            )
            bucket = self._track_task(manifest.id, child_task)
            execution: BotTurnExecution | None = None
            try:
                result, execution = await child_task
            except BaseException:
                if not child_task.done():
                    child_task.cancel()
                    try:
                        await child_task
                    except BaseException:
                        pass
                raise
            finally:
                bucket.discard(child_task)
                if execution is None and not partial_usage.get("billed_by_proxy"):
                    self._record_partial_usage_if_any(
                        manifest, partial_usage, run_id=run_id, now=now
                    )

            await self._settle_compaction(partial_usage)
            if execution is not None and not partial_usage.get("billed_by_proxy"):
                self._record_turn_usage(manifest, execution, run_id=run_id, now=now)
            return result


_WARNED_INVALID_ROUTINE_TZS: set[str] = set()


def _resolve_routine_tz(config: Mapping[str, Any] | None = None) -> tzinfo:
    """Resolve the timezone for evaluating bot routine cron expressions.

    Matches :class:`prometheus.gateway.cron_scheduler.CronScheduler`: checks
    ``gateway.cron_timezone`` from the live daemon config first, then falls back
    to :func:`prometheus.gateway.cron_service._default_cron_tz` (which reads
    ``prometheus.yaml`` or defaults to ``America/New_York``). Invalid timezone
    names log a warning once per value and fall back safely to UTC rather than
    crashing the scheduler tick loop.
    """
    if isinstance(config, Mapping):
        gw = config.get("gateway")
        if isinstance(gw, Mapping):
            configured = gw.get("cron_timezone", "America/New_York")
            if isinstance(configured, str) and configured.strip():
                tz_name = configured.strip()
                try:
                    return ZoneInfo(tz_name)
                except Exception as exc:  # noqa: BLE001
                    if tz_name not in _WARNED_INVALID_ROUTINE_TZS:
                        _WARNED_INVALID_ROUTINE_TZS.add(tz_name)
                        log.warning(
                            "BotRoutineScheduler: invalid gateway.cron_timezone %r (%s); falling back to UTC",
                            configured,
                            exc,
                        )
                    return timezone.utc
    try:
        from prometheus.gateway.cron_service import _default_cron_tz

        return _default_cron_tz()
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "BotRoutineScheduler: could not resolve default cron timezone (%s); falling back to UTC",
            exc,
        )
        return timezone.utc


def _format_routine_prompt(
    prompt: str,
    *,
    now: float | None = None,
    tz: tzinfo | None = None,
) -> str:
    """Prepend the current local date and time in *tz* to a routine prompt.

    Persistent routine sessions (``bot:<id>:routine-<routine_id>``) reuse prior
    conversation turns, so stamping every tick with the current local date and
    time in ``gateway.cron_timezone`` prevents a bot from carrying forward a
    stale date from an earlier run.
    """
    target_tz = tz if tz is not None else timezone.utc
    dt_utc = (
        datetime.fromtimestamp(now, tz=timezone.utc)
        if now is not None
        else datetime.now(timezone.utc)
    )
    local_dt = dt_utc.astimezone(target_tz)
    tz_label = local_dt.tzname() or ""
    if isinstance(target_tz, ZoneInfo):
        tz_suffix = (
            f" {tz_label} ({target_tz.key})"
            if tz_label and tz_label != target_tz.key
            else f" {target_tz.key}"
        )
    else:
        tz_suffix = f" {tz_label}" if tz_label else ""
    stamp = f"{local_dt.strftime('%Y-%m-%d %H:%M')}{tz_suffix}"
    return f"[Current local date/time: {stamp}]\n\n{prompt.strip()}"


def _routine_occurrence_dt(
    schedule: str,
    now_dt: datetime,
    *,
    tz: tzinfo | None = None,
) -> datetime | None:
    """Most recent cron occurrence at or before *now_dt*, evaluated in *tz* and returned in UTC."""
    try:
        from croniter import croniter
    except Exception:
        return None
    target_tz = tz if tz is not None else timezone.utc
    base = now_dt.astimezone(target_tz)
    try:
        # Advance to second=59 so an exact boundary minute matches itself.
        prev = croniter(schedule, base.replace(second=59, microsecond=0)).get_prev(datetime)
        return prev.astimezone(timezone.utc)
    except Exception:
        return None


def _last_resumed_at() -> float | None:
    """Read ``resumed_at`` from ``pause.json`` if present (NB-2: never replay ticks across short pauses)."""
    state = _pause.installed()
    path = state.path if state is not None else _pause.pause_path()
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        log.warning("bot scheduler could not read pause file %s: %s", path, exc)
        return None
    try:
        data = json.loads(raw)
    except ValueError as exc:
        log.warning("bot scheduler could not parse pause file %s: %s", path, exc)
        return None
    if isinstance(data, dict) and data.get("paused") is False:
        val = data.get("resumed_at")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
    return None


MISSED_GRACE_SECONDS: float = 120.0


def _parse_utc_watermark(raw: str | None) -> datetime | None:
    """Strictly parse a stored ISO-8601 watermark into a tz-aware UTC ``datetime``."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def _load_watermarks_from_ledger(ledger: BotSpendLedger) -> dict[tuple[str, str], datetime]:
    """Load and validate durable routine watermarks from the floored ``bot_spend_ledger.db``."""
    try:
        raw_map = ledger.load_routine_watermarks()
    except Exception as exc:  # noqa: BLE001
        log.warning("bot scheduler could not load routine watermarks from ledger: %s", exc)
        return {}
    out: dict[tuple[str, str], datetime] = {}
    for key, raw_occ in raw_map.items():
        parsed = _parse_utc_watermark(raw_occ)
        if parsed is not None:
            out[key] = parsed
    return out


class BotRoutineScheduler:
    """Daemon-side scheduler for bot ``routines`` (stamped as each bot; bots cannot touch cron).

    Pause Everything & laptop sleep/wake contract:
    - While paused, :meth:`tick` advances occurrence watermarks WITHOUT dispatching any routine.
    - When resumed (even after a short pause between poll ticks), any occurrence at or before
      ``resumed_at`` is watermarked and skipped; routines wait for their next natural slot.
    - Disabled bots and disabled routines also advance their watermarks so re-enabling them
      never replays missed slots as sleep catch-up.
    - On-time occurrences (age <= ``MISSED_GRACE_SECONDS``) dispatch normally for all policies.
    - Stale occurrences missed during OS sleep or daemon downtime (age > ``MISSED_GRACE_SECONDS``):
      ``missed_policy="run_once"`` (the default) dispatches AT MOST ONE catch-up run if within
      ``missed_window_hours`` (and never replays occurrences covered by Pause Everything);
      ``missed_policy="skip"`` advances the watermark without firing. Each occurrence skipped as
      missed is logged once.
    - Durable watermarks persist inside the existing OS-floored ``bot_spend_ledger.db`` SQLite
      database when ``watermark_ledger`` is provided. The saved row is kept current for every
      policy (a stale row would replay a run that already happened once a routine is switched back
      to ``run_once``), and rows for deleted bots and routines are removed.
    - A routine with no saved row (the first start after an upgrade, or one added while the daemon
      was stopped) starts from its current slot and never replays anything.
    - Each due routine executes in its own isolated child task so cancelling/disabling one bot
      never kills the scheduler or stalls other bots (B-5).
    """

    def __init__(
        self,
        runner: BotRunner,
        *,
        history_limit: int = 200,
        tz: tzinfo | None = None,
        watermark_ledger: BotSpendLedger | None = None,
        missed_grace_seconds: float = MISSED_GRACE_SECONDS,
    ) -> None:
        self.runner = runner
        self._tz_override: tzinfo | None = tz
        self._watermark_ledger: BotSpendLedger | None = watermark_ledger
        self._missed_grace_seconds: float = max(1.0, float(missed_grace_seconds))
        self._watermarks: dict[tuple[str, str], datetime] = (
            _load_watermarks_from_ledger(watermark_ledger) if watermark_ledger is not None else {}
        )
        self._seeded: bool = False
        self._history: collections.deque[dict[str, Any]] = collections.deque(maxlen=max(1, history_limit))
        self._inflight: set[asyncio.Task[dict[str, Any]]] = set()

    def _persist_watermarks(self, updates: Mapping[tuple[str, str], datetime]) -> None:
        if self._watermark_ledger is None or not updates:
            return
        try:
            self._watermark_ledger.save_routine_watermarks(
                {k: dt.astimezone(timezone.utc).isoformat() for k, dt in updates.items()}
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("bot scheduler could not persist routine watermarks: %s", exc)

    def forget_routines(self, bot_id: str, routine_ids: Any = None) -> None:
        """Drop watermarks (in memory and saved) for a deleted bot (*routine_ids* None) or deleted routines."""
        ids = None if routine_ids is None else {rid for rid in routine_ids if isinstance(rid, str) and rid}
        keys = [k for k in self._watermarks if k[0] == bot_id and (ids is None or k[1] in ids)]
        for key in keys:
            self._watermarks.pop(key, None)
        if self._watermark_ledger is None:
            return
        try:
            self._watermark_ledger.delete_routine_watermarks(bot_id, None if ids is None else sorted(ids))
        except Exception as exc:  # noqa: BLE001
            log.warning("bot scheduler could not delete routine watermarks for %s: %s", bot_id, exc)

    def _prune_watermarks(self, manifests: list[BotManifest]) -> None:
        """Forget watermarks of bots and routines that no longer exist (deleted by any route, or by hand)."""
        live = {(m.id, r.id) for m in manifests for r in m.routines}
        listed = {m.id for m in manifests}
        gone: dict[str, set[str]] = {}
        for bid, rid in self._watermarks:
            if (bid, rid) not in live:
                gone.setdefault(bid, set()).add(rid)
        for bid, rids in gone.items():
            if bid not in listed and self._manifest_on_disk(bid):
                # Not loaded but still there (a hand edit that does not parse yet, say): keep its rows.
                continue
            self.forget_routines(bid, rids)

    def _manifest_on_disk(self, bot_id: str) -> bool:
        bots_dir = getattr(self.runner.registry, "bots_dir", None)
        if not isinstance(bots_dir, Path):
            return False
        candidates = (
            bots_dir / f"{bot_id}.yaml",
            bots_dir / f"{bot_id}.yml",
            bots_dir / bot_id / "bot.yaml",
            bots_dir / bot_id / "bot.yml",
        )
        try:
            return any(c.is_file() for c in candidates)
        except OSError:
            return True

    @staticmethod
    def _log_missed_skip(bot_id: str, routine_id: str, occ_dt: datetime, why: str) -> None:
        log.info(
            "bot routine %s/%s: the run due %s was missed while the host was asleep or offline "
            "and is skipped (%s)",
            bot_id,
            routine_id,
            occ_dt.isoformat(),
            why,
        )

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    async def drain(self, *, timeout: float | None = 10.0) -> list[dict[str, Any]]:
        """Await all currently dispatched background routine tasks (for tests and graceful shutdown)."""
        pending = list(self._inflight)
        if not pending:
            return []
        if timeout is not None:
            done, _ = await asyncio.wait(pending, timeout=timeout)
            tasks = list(done)
        else:
            await asyncio.gather(*pending, return_exceptions=True)
            tasks = pending
        out: list[dict[str, Any]] = []
        for t in tasks:
            if t.done() and not t.cancelled() and t.exception() is None:
                out.append(t.result())
        return out

    def _seed_watermarks(
        self,
        manifests: list[BotManifest],
        now_dt: datetime,
        *,
        tz: tzinfo | None = None,
    ) -> None:
        dirty: dict[tuple[str, str], datetime] = {}
        for m in manifests:
            for r in m.routines:
                key = (m.id, r.id)
                saved = self._watermarks.get(key)
                # Keep a saved watermark ONLY for enabled ``run_once`` routines on enabled bots, so a
                # daemon restart after laptop sleep can catch up once within ``missed_window_hours``
                # without ever replaying disabled bots/routines. Everything else starts from its
                # current slot; with no saved row (first start after an upgrade, or a routine added
                # while the daemon was stopped) nothing is replayed.
                if m.enabled and r.enabled and r.missed_policy == "run_once" and saved is not None:
                    continue
                occ_dt = _routine_occurrence_dt(r.schedule, now_dt, tz=tz)
                if occ_dt is None:
                    continue
                if m.enabled and r.enabled and saved is not None and occ_dt > saved:
                    self._log_missed_skip(m.id, r.id, occ_dt, f"missed_policy={r.missed_policy}")
                if saved != occ_dt:
                    self._watermarks[key] = occ_dt
                    dirty[key] = occ_dt
        self._seeded = True
        self._persist_watermarks(dirty)

    async def _run_one_routine(
        self,
        bot_id: str,
        routine_id: str,
        occ: str,
        started_ts: float,
        *,
        clock_override: float | None = None,
        routine_tz: tzinfo | None = None,
        catch_up: bool = False,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "bot_id": bot_id,
            "routine_id": routine_id,
            "occurrence": occ,
            "started_at": started_ts,
        }
        if catch_up:
            entry["catch_up"] = True
        try:
            # Pass now=clock_override ONLY if the caller injected a synthetic clock; in production
            # clock_override is None so spend is stamped at record time (never stale tick start time).
            result = await self.runner.run_routine(
                bot_id,
                routine_id,
                now=clock_override,
                tz=routine_tz,
                catch_up=catch_up,
                scheduled_for=occ if catch_up else None,
            )
            entry["status"] = result.status
            entry["run_id"] = result.run_id
            entry["cost_usd"] = result.cost_usd
            if result.stop_reason is not None:
                entry["stop_reason"] = result.stop_reason
            if result.status == "max_turns":
                log.warning(
                    "BotRoutineScheduler: %s/%s hit max_turns cap (run_id=%s)",
                    bot_id,
                    routine_id,
                    result.run_id,
                )
        except _pause.Paused:
            entry["status"] = "paused"
        except BotBudgetExceededError as exc:
            entry["status"] = "budget_exceeded"
            entry["error"] = str(exc)
            log.warning("BotRoutineScheduler: %s/%s skipped: %s", bot_id, routine_id, exc)
        except asyncio.TimeoutError as exc:
            entry["status"] = "timed_out"
            if str(exc):
                entry["error"] = str(exc)
            log.warning("BotRoutineScheduler: %s/%s timed out%s", bot_id, routine_id, f": {exc}" if str(exc) else "")
        except asyncio.CancelledError:
            # Child routine cancelled (e.g. bot disabled/deleted mid-run): record and keep
            # scheduler alive unless the scheduler's own task is being cancelled.
            outer = asyncio.current_task()
            if outer is not None and outer.cancelling() > 0:
                raise
            entry["status"] = "cancelled"
        except Exception as exc:  # noqa: BLE001
            from prometheus.engine.agent_loop import MaxTurnsExhausted

            if isinstance(exc, MaxTurnsExhausted):
                entry["status"] = "max_turns"
                entry["stop_reason"] = "max_turns"
                entry["error"] = str(exc)
                log.warning("BotRoutineScheduler: %s/%s hit max_turns cap: %s", bot_id, routine_id, exc)
            else:
                entry["status"] = "failed"
                entry["error"] = str(exc)
                log.warning("BotRoutineScheduler: %s/%s failed: %s", bot_id, routine_id, exc)
        return entry

    async def tick(
        self,
        *,
        now: datetime | None = None,
        seed_only: bool = False,
        wait: bool = False,
    ) -> list[dict[str, Any]]:
        """Evaluate all enabled bot routines at *now* and dispatch newly-due occurrences.

        By default (``wait=False``), dispatches each due routine as an independent background task
        without awaiting it inside ``tick()``, so one slow routine can never stall dispatch for
        other bots or cause missed watermarks.
        """
        clock_override = now.astimezone(timezone.utc).timestamp() if now is not None else None
        now_dt = (
            now.astimezone(timezone.utc)
            if now is not None
            else datetime.now(timezone.utc)
        )
        now_ts = now_dt.timestamp()

        cfg = self.runner._config_provider() or {}
        routine_tz = self._tz_override if self._tz_override is not None else _resolve_routine_tz(cfg)

        self.runner.registry.reload(
            config=cfg,
            env=self.runner._env_provider(),
        )
        manifests = self.runner.registry.list_manifests()
        self._prune_watermarks(manifests)

        if seed_only or not self._seeded:
            self._seed_watermarks(manifests, now_dt, tz=routine_tz)
            return []

        # Pause Everything holds the schedule and advances watermarks so resume
        # never replays ticks that fell while paused.
        if _pause.current() is not None:
            dirty_paused: dict[tuple[str, str], datetime] = {}
            for m in manifests:
                for r in m.routines:
                    occ_dt = _routine_occurrence_dt(r.schedule, now_dt, tz=routine_tz)
                    if occ_dt is not None and self._watermarks.get((m.id, r.id)) != occ_dt:
                        self._watermarks[(m.id, r.id)] = occ_dt
                        dirty_paused[(m.id, r.id)] = occ_dt
            self._persist_watermarks(dirty_paused)
            return []

        resumed_at = _last_resumed_at()
        due_tasks: list[asyncio.Task[dict[str, Any]]] = []
        dispatched_receipts: list[dict[str, Any]] = []
        dirty: dict[tuple[str, str], datetime] = {}

        def _on_done(t: asyncio.Task[dict[str, Any]]) -> None:
            self._inflight.discard(t)
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None:
                log.warning("BotRoutineScheduler child routine raised unexpectedly", exc_info=exc)
                return
            self._history.append(t.result())

        for m in manifests:
            for r in m.routines:
                occ_dt = _routine_occurrence_dt(r.schedule, now_dt, tz=routine_tz)
                if occ_dt is None:
                    continue
                key = (m.id, r.id)
                if not m.enabled or not r.enabled:
                    # Advance watermarks while disabled so re-enabling never replays skipped slots.
                    if self._watermarks.get(key) != occ_dt:
                        self._watermarks[key] = occ_dt
                        dirty[key] = occ_dt
                    continue
                prev = self._watermarks.get(key)
                if prev is None:
                    # Newly added routine: watermark to current slot; fires on next slot.
                    self._watermarks[key] = occ_dt
                    dirty[key] = occ_dt
                    continue
                if occ_dt <= prev:
                    continue
                # NB-2: If a short pause started and resumed between scheduler polls,
                # any occurrence at or before resumed_at is watermarked and skipped.
                # Only skip resumed_at when a synthetic future/past test clock is explicitly
                # earlier than wall-clock resumed_at; on live ticks, suppress even across
                # backward NTP steps.
                if (
                    resumed_at is not None
                    and (clock_override is None or resumed_at <= now_ts)
                    and occ_dt.timestamp() <= resumed_at
                ):
                    self._watermarks[key] = occ_dt
                    dirty[key] = occ_dt
                    continue
                # Laptop sleep/wake missed-occurrence policy:
                age_seconds = max(0.0, now_ts - occ_dt.timestamp())
                is_catch_up = False
                if age_seconds > self._missed_grace_seconds:
                    if r.missed_policy != "run_once":
                        self._watermarks[key] = occ_dt
                        dirty[key] = occ_dt
                        self._log_missed_skip(m.id, r.id, occ_dt, "missed_policy=skip")
                        continue
                    max_window_seconds = float(r.missed_window_hours) * 3600.0
                    if age_seconds > max_window_seconds:
                        self._watermarks[key] = occ_dt
                        dirty[key] = occ_dt
                        self._log_missed_skip(
                            m.id, r.id, occ_dt, f"older than missed_window_hours={r.missed_window_hours}"
                        )
                        continue
                    is_catch_up = True
                # Remember dispatch BEFORE running so a crash never causes a runaway loop.
                occ = occ_dt.isoformat()
                self._watermarks[key] = occ_dt
                dirty[key] = occ_dt
                task = asyncio.create_task(
                    self._run_one_routine(
                        m.id,
                        r.id,
                        occ,
                        now_ts,
                        clock_override=clock_override,
                        routine_tz=routine_tz,
                        catch_up=is_catch_up,
                    ),
                    name=f"bot-routine-{m.id}-{r.id}",
                )
                self._inflight.add(task)
                task.add_done_callback(_on_done)
                due_tasks.append(task)
                receipt: dict[str, Any] = {
                    "bot_id": m.id,
                    "routine_id": r.id,
                    "occurrence": occ,
                    "started_at": now_ts,
                    "status": "dispatched",
                }
                if is_catch_up:
                    receipt["catch_up"] = True
                dispatched_receipts.append(receipt)

        self._persist_watermarks(dirty)

        if not due_tasks:
            return []

        if not wait:
            return dispatched_receipts

        dispatched: list[dict[str, Any]] = []
        results = await asyncio.gather(*due_tasks, return_exceptions=True)
        for item in results:
            if isinstance(item, asyncio.CancelledError):
                raise item
            if isinstance(item, BaseException):
                log.warning("BotRoutineScheduler child routine raised unexpectedly", exc_info=item)
                continue
            dispatched.append(item)
        return dispatched

    async def run_loop(self, *, interval_seconds: float = 30.0) -> None:
        """Background daemon tick loop (exits cleanly on cancellation)."""
        await self.tick(seed_only=True)
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.warning("BotRoutineScheduler tick error", exc_info=True)
