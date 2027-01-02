# Source: OpenHarness (HKUDS/OpenHarness)
# Original: src/openharness/engine/query.py
# License: MIT
# Modified: decoupled from Anthropic API — replaced SupportsStreamingMessages + openharness.api.client
#           with abstract ModelProvider from prometheus.providers.base;
#           renamed all imports (openharness → prometheus);
#           removed auto-compact (Sprint 4 concern — openharness.services.compact not yet ported);
#           wrapped run_query() async generator into AgentLoop class with run() sync entry point;
#           ToolRegistry / PermissionChecker are optional (stubs used when not provided)

"""Core tool-aware agent loop."""

from __future__ import annotations

import asyncio
import copy
import contextvars
import hashlib
import logging
import time
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, ClassVar

from prometheus.adapter import markup_guard
from prometheus.engine.degeneration import Degeneration
from prometheus.engine.degeneration import detect as detect_degeneration
from prometheus.engine.messages import (
    ConversationMessage,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    render_messages_for_model,
)
from prometheus.engine import newest_first as _newest_first
from prometheus.engine.stream_events import (
    AssistantTextDelta,
    DriftNotice,
    ProviderDegraded,
    AssistantTurnComplete,
    PicturesUnseen,
    RoundDiscarded,
    StreamEvent,
    ToolExecutionCompleted,
    ToolExecutionStarted,
)
from prometheus.config.ephemeral import is_session_ephemeral
from prometheus.config.shipped_defaults import SHIPPED_MAX_TOOL_ITERATIONS, SHIPPED_MAX_TURNS
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
    ModelProvider,
    OUTPUT_LIMIT_STOPS,
)
from prometheus.context.prompt_assembler import (
    is_hosted_provider,
    prompt_for_route,
)
from prometheus.context.system_prompt import (
    SYSTEM_PROMPT_DYNAMIC_BOUNDARY,
    rewrite_model_identity,
    rewrite_working_directory,
)
from prometheus.engine import pause as _pause  # pause everything (engine/pause.py)
from prometheus.engine.fallback import stream_round_with_fallback
from prometheus.engine.pictures import Pictures
from prometheus.engine.stages.routing import route_turn

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Sprint 10 / Phase 2: Model Router + Divergence Detector
    # Lazy-imported at runtime to avoid circular import
    # (coordinator.__init__ → subagent → engine.agent_loop)
    pass

#: The task AgentLoop.run_async runs its turn in (engine/pause.py run_as_turn). That task, not a flag: every task
#: the turn spawns copies this value, and a turn run from one of those (a worker's re-engage) must get a turn task
#: of its own, or a pause cannot cancel it. A weak reference, so a long-lived spawned task does not keep a finished
#: turn (and its result) alive.
_IN_TURN_TASK: contextvars.ContextVar[weakref.ref[asyncio.Task[object]] | None] = contextvars.ContextVar(
    "prometheus_in_turn_task", default=None)


def _in_own_turn_task() -> bool:
    ref = _IN_TURN_TASK.get()
    task = asyncio.current_task()
    return ref is not None and task is not None and ref() is task

log = logging.getLogger(__name__)

# SPRINT-4 audit HIGH-RISK #13 — one-shot WARN guard for legacy
# permission_checker.evaluate signature (without `origin` kwarg). Flipped
# True the first time the TypeError fallback fires per process so the
# deprecation surfaces without spamming logs every tool call.
_LEGACY_PERMISSION_CHECKER_WARNED: bool = False
#: One-shot deprecation notice for a `permission_prompt` that cannot accept
#: the call's arguments. Module-level so a legacy prompt does not log on
#: every single tool call.
_LEGACY_PERMISSION_PROMPT_WARNED: bool = False

PermissionPrompt = Callable[[str, str], Awaitable[bool]]
AskUserPrompt = Callable[[str], Awaitable[str]]


@dataclass
class RunResult:
    """The outcome of a completed agent run."""

    text: str
    messages: list[ConversationMessage]
    usage: UsageSnapshot = field(default_factory=UsageSnapshot)
    turns: int = 0
    # The model that answered the turn's last answered round (AssistantTurnComplete.served_model).
    served_model: str | None = None


class _IterationReason:
    """Constants for why the agent loop continued on each iteration."""
    TOOL_SUCCESS = "tool_success"
    TOOL_ERROR_RETRY = "tool_error_retry"
    GRAMMAR_REPAIR = "grammar_repair"
    CIRCUIT_BREAKER_TRIP = "circuit_breaker_trip"
    MAX_ITERATIONS_HIT = "max_iterations_hit"
    MODEL_FALLBACK = "model_fallback"
    # Provider dropped every tool call as malformed-empty (no name); the
    # loop fed structured guidance back and is retrying, breaker-bounded.
    MALFORMED_DROPPED = "malformed_dropped"
    EMPTY_RESPONSE = "empty_response"
    # Final-text hygiene stripped a tool-call envelope to nothing because the
    # extractor could not parse what the stripper could delete. Distinct from
    # EMPTY_RESPONSE on purpose: the model produced output, we removed it.
    # Telling these apart in telemetry is the whole point — 13 of these were
    # filed as empty_response and read as "the rig is broken".
    STRIPPED_TO_EMPTY = "stripped_to_empty"
    # LONGHAUL-1: the turn kept re-issuing the SAME call and kept getting the
    # SAME thing back. Distinct from MAX_ITERATIONS_HIT: that one fires on
    # round count alone and cannot tell a long productive run from a stuck
    # one. This fires on lack of PROGRESS, regardless of how many rounds in.
    UNPRODUCTIVE_REPEAT = "unproductive_repeat"
    DIVERGENCE_HALT = "divergence_halt"
    # #772: the round's output was garbage (control bytes, or a one-character
    # flood) and was dropped before anything kept or ran it.
    DEGENERATE_OUTPUT = "degenerate_output"


_FAILURE_CATEGORIES = (
    "empty_output",
    "raw_text",
    "special_char_escape",
    "malformed_json",
    "wrong_schema",
    "other",
)


def _categorize_failure(raw: str) -> str:
    """Categorize a failed tool-call attempt from its raw error/output text.

    Circuit Breaker Self-Diagnosis sprint. Pure logic, no LLM call.
    Exposed at module scope for direct unit testing.

    Categories:
      - empty_output: output is empty or whitespace
      - raw_text: no JSON-like delimiters at all (plain prose)
      - special_char_escape: JSON-like, but contains unescaped special chars
                            (%, backticks, literal newlines) that break parsing
      - malformed_json: JSON-like brackets but doesn't parse
      - wrong_schema: parses as JSON but isn't a tool-call shape
      - other: catch-all

    TODO(phase-4-followup): ``malformed_json`` conflates two distinct root
    causes that look identical from this function's perspective:
      (a) the MODEL emitted syntactically broken JSON
      (b) something UPSTREAM (e.g. a provider's streaming tool_use parser)
          dropped the model's real input and left a bare ``{}`` to be
          categorized — the model's output was fine, our code ate it.
    Case (b) is what the Haiku ``/claude`` bug looked like: the label sent
    users debugging Haiku when the bug was in AnthropicProvider's SSE
    finalize step. Worth a separate sprint to plumb a richer signal up from
    the provider layer so this function can return "parser_dropped_input"
    vs "model_bad_json" instead of the ambiguous shared label.
    """
    import json as _json
    import re as _re

    if raw is None:
        return "empty_output"
    stripped = raw.strip()
    if not stripped:
        return "empty_output"

    has_brackets = "{" in stripped or "[" in stripped
    if not has_brackets:
        return "raw_text"

    # Special-char detection — unescaped % or ` inside what looks like JSON args
    # These routinely break llama.cpp JSON emission (e.g. `ps -o %cpu,%mem`).
    # We check the original raw (not stripped) to catch cases like '"command":
    # "ps %cpu"'.
    if _re.search(r'(?<!\\)[%`]', raw):
        # If there's a brackets + unescaped % or `, that's the signature
        return "special_char_escape"

    # Try to parse. If it parses, decide between wrong_schema and other.
    try:
        parsed = _json.loads(stripped)
    except _json.JSONDecodeError:
        return "malformed_json"

    # Parsed — check if it looks like a tool call
    if isinstance(parsed, dict):
        keys = set(parsed.keys())
        # Rough tool-call shape markers
        if not (keys & {"name", "tool", "tool_name", "tool_use", "function"}):
            return "wrong_schema"
        return "wrong_schema"
    return "other"


@dataclass
class _CircuitBreaker:
    """Detect repeated tool-call failures and break the loop.

    Two thresholds:
      - max_identical: consecutive IDENTICAL errors (same tool+error) → stop
      - max_any: consecutive errors of ANY kind in a single turn → hard stop

    Circuit Breaker Self-Diagnosis sprint: the breaker now retains the last
    few raw error payloads and can run ONE diagnose-and-recover attempt via
    ``diagnose_and_recover()`` before the loop gives up.
    """

    max_identical: int = 3
    max_any: int = 5
    _last_error_key: str = ""
    _identical_count: int = 0
    _any_error_count: int = 0
    # Circuit Breaker Self-Diagnosis sprint state:
    _recent_errors: list[str] = field(default_factory=list)   # last 3 raw messages
    recovery_attempted: bool = False                           # one-shot guard
    last_failure_category: str = ""                            # from diagnose()

    def record_error(self, tool_name: str, error_msg: str) -> str | None:
        """Record an error. Returns a trip reason string, or None if OK."""
        error_key = f"{tool_name}:{error_msg[:120]}"
        self._any_error_count += 1

        # Retain last 3 raw messages for diagnose_and_recover()
        self._recent_errors.append(error_msg)
        if len(self._recent_errors) > self.max_identical:
            self._recent_errors = self._recent_errors[-self.max_identical:]

        if error_key == self._last_error_key:
            self._identical_count += 1
        else:
            self._last_error_key = error_key
            self._identical_count = 1

        if self._identical_count >= self.max_identical:
            return (
                f"{self._identical_count} consecutive identical errors "
                f"({self._last_error_key[:200]})"
            )
        if self._any_error_count >= self.max_any:
            return (
                f"{self._any_error_count} consecutive errors of mixed types "
                f"(last: {self._last_error_key[:200]})"
            )
        return None

    def record_success(self) -> None:
        """Reset all counters on successful tool execution."""
        self._last_error_key = ""
        self._identical_count = 0
        self._any_error_count = 0
        self._recent_errors = []
        # Note: recovery_attempted intentionally NOT reset — a successful tool
        # call after recovery should not re-arm the breaker for another
        # recovery in the same run. That's the "only ONE recovery attempt" rule.

    @property
    def is_formatting_error(self) -> bool:
        """True if the last trip was likely a tool-call formatting issue."""
        key = self._last_error_key.lower()
        return any(s in key for s in ("empty tool name", "unknown tool: ''", "malformed"))

    def diagnose_and_recover(
        self,
        *,
        context: "LoopContext",
        tool_name: str,
        intended_action: str = "",
    ) -> "_RecoveryResult":
        """Diagnose the circuit-breaker trip and attempt ONE recovery.

        Steps (per Circuit Breaker Self-Diagnosis sprint):
          1. Classify each retained raw error into a failure_category
          2. Log a diagnostic row to telemetry SQLite
          3. Attempt recovery (tier bump) if possible and not already tried
          4. Return a structured result with a user-facing message

        Never raises — any failure inside this method logs and returns a
        "recovery not possible" result so the caller can fall through to the
        normal circuit-breaker-trip message.
        """
        try:
            return _do_diagnose_and_recover(
                breaker=self,
                context=context,
                tool_name=tool_name,
                intended_action=intended_action,
            )
        except Exception as exc:
            log.warning("diagnose_and_recover crashed, suppressing: %s", exc, exc_info=True)
            # SPRINT-4 audit HIGH-RISK #10 fix: write a silent_failures row
            # alongside the WARN so /health can detect when the breaker's
            # own diagnostic path is failing. Pre-fix, the WARN-only path
            # meant a chronically-broken diagnose_and_recover would never
            # show up in telemetry. Best-effort — never raises.
            tel = getattr(context, "telemetry", None)
            if tel is not None and hasattr(tel, "record_silent_failure"):
                try:
                    tel.record_silent_failure(
                        subsystem="circuit_breaker",
                        operation="diagnose_and_recover",
                        exc=exc,
                        context={
                            "tool_name": tool_name,
                            "intended_action": intended_action,
                            "identical_count": self._identical_count,
                            "last_error_key": self._last_error_key[:200],
                        },
                    )
                except Exception:
                    log.debug(
                        "circuit_breaker: silent_failure write failed",
                        exc_info=True,
                    )
            return _RecoveryResult(
                recovered=False,
                recovery_method="error",
                failure_category="other",
                diagnostic_message=(
                    f"⚠️ Tool call failed {self._identical_count} times. "
                    f"Diagnosis unavailable (internal error)."
                ),
            )


@dataclass
class _RecoveryResult:
    """Structured return value from _CircuitBreaker.diagnose_and_recover().

    Used by run_loop to decide whether to continue (recovered=True) or give
    up while reporting the diagnostic message to the user.
    """
    recovered: bool
    recovery_method: str                    # "tier_bump", "none", "error", etc.
    failure_category: str
    diagnostic_message: str
    config_drift: bool = False
    new_tier: str | None = None             # set when tier_bump succeeded


_TIER_BUMP_LADDER: dict[str, str] = {
    "off": "light",
    "light": "full",
    # "full" has no bump target — full tier + still failing = give up
}


def _provider_name_for_telemetry(provider_instance: object) -> str:
    """Best-effort provider-name string for golden-trace flagging.

    Golden Trace Capture sprint: we need to know whether the current
    provider is cloud (anthropic/openai/gemini/xai/groq) vs local
    (llama_cpp/ollama) so ``ToolCallTelemetry.record()`` can compute
    ``is_golden``. Provider instances don't uniformly expose a
    ``provider_name`` attribute, so this falls back to mapping the
    concrete class name.

    Returns the provider name string (or "" if unknown — in which case
    golden flagging auto-fails, which is the safe default).
    """
    if provider_instance is None:
        return ""
    explicit = getattr(provider_instance, "provider_name", None)
    if explicit:
        return str(explicit)
    class_name = type(provider_instance).__name__.lower()
    if "anthropic" in class_name:
        return "anthropic"
    if "llamacpp" in class_name:
        return "llama_cpp"
    if "ollama" in class_name:
        return "ollama"
    if "openaicompat" in class_name:
        # OpenAICompatProvider is shared by openai / gemini / xai / groq.
        # Without access to the original config dict, we cannot distinguish
        # them — return "openai" as the most common case. Callers who need
        # precision should set provider_name on the instance explicitly.
        return "openai"
    if "stub" in class_name:
        return "stub"
    return ""


def _detect_config_drift(active_model: str) -> bool:
    """Compare the live model id against what's on disk in prometheus.yaml.

    Returns True iff the on-disk config specifies a model different from the
    one currently running. Silent False when no config file found or the
    file can't be parsed — we never block or mutate on this signal.

    Note: we intentionally do NOT auto-fix the config (denied_paths protects
    prometheus.yaml). The result just feeds the user-facing diagnostic.
    """
    import yaml
    candidates = [
        Path("config") / "prometheus.yaml",
        Path.home() / ".prometheus" / "prometheus.yaml",
    ]
    for candidate in candidates:
        # SPRINT-4 audit HIGH-RISK #9 fix: narrow the catch to genuine I/O +
        # YAML-parse errors and log them. Pre-fix, ``except Exception:
        # continue`` silently swallowed any error (including programming
        # bugs in the parser walker) — config drift would go undetected
        # without a warning. Same fix shape as PR #3 / 035f1fb.
        try:
            if not candidate.is_file():
                continue
            raw = candidate.read_text(encoding="utf-8")
            cfg = yaml.safe_load(raw) or {}
            expected = (cfg.get("model") or {}).get("model", "")
            if expected and expected != active_model:
                return True
            return False
        except (OSError, yaml.YAMLError) as exc:
            log.warning(
                "_detect_config_drift: could not read/parse %s (%s: %s); "
                "skipping this candidate",
                candidate, type(exc).__name__, exc, exc_info=True,
            )
            continue
    return False


def _format_diagnostic_message(
    *,
    trip_count: int,
    model_id: str,
    adapter_tier: str,
    failure_category: str,
    config_drift: bool,
    recovery_status: str,
    intended_action: str = "",
    golden_reference: str | None = None,
) -> str:
    """Build the user-facing circuit-breaker diagnostic message.

    Replaces the pre-sprint cryptic 'Circuit breaker tripped: ...' with a
    structured report the user can act on.

    Golden Trace Capture sprint: when ``golden_reference`` is provided, a
    "Reference" line is appended showing a cloud-teacher's successful call
    shape. This is purely additive — the diagnostic works unchanged when
    no golden trace exists.
    """
    lines = [
        f"⚠️ Tool call failed {trip_count} times. Diagnosis:",
        f" - Model: {model_id or 'unknown'}",
        f" - Adapter tier: {adapter_tier or 'unknown'}",
        f" - Failure type: {failure_category}",
        f" - Config drift: {'yes' if config_drift else 'no'}",
        f" - Recovery: {recovery_status}",
    ]
    if intended_action and recovery_status.startswith(("not possible", "attempted, failed")):
        lines.append(f" - Intended action: {intended_action[:300]}")
    if golden_reference:
        # Truncate for safety — the full reference is on the SQLite row.
        lines.append(f" - Reference (cloud teacher's call shape): {golden_reference[:400]}")
    return "\n".join(lines)


def _do_diagnose_and_recover(
    *,
    breaker: "_CircuitBreaker",
    context: "LoopContext",
    tool_name: str,
    intended_action: str,
) -> _RecoveryResult:
    """Actual diagnose + recover implementation (pulled out for try/except wrap)."""
    # ── Step 1: Diagnose ──────────────────────────────────────────
    raw_samples = list(breaker._recent_errors)
    category = (
        _categorize_failure(raw_samples[-1]) if raw_samples else "empty_output"
    )
    breaker.last_failure_category = category

    active_tier = getattr(context.adapter, "tier", "unknown") if context.adapter else "none"
    active_model_id = context.model or ""
    config_drift = _detect_config_drift(active_model_id)

    # ── Step 3: Recover (decide method, then act) ─────────────────
    from prometheus.providers.registry import ProviderRegistry

    recovery_method = "none"
    recovered = False
    new_tier: str | None = None

    if breaker.recovery_attempted:
        # Already tried once this run — give up cleanly per the one-shot rule.
        recovery_method = "already_attempted"
    elif category == "special_char_escape":
        # v1: we diagnose it but don't auto-rewrite the arguments. The user's
        # diagnostic message surfaces the category so they know what broke.
        recovery_method = "diagnostic_only:special_char_escape"
    elif active_tier == "off" and ProviderRegistry.is_cloud(
            _provider_name_for_telemetry(context.provider)):
        # Cloud: the API already enforces tool-call structure, so the adapter
        # has nothing to repair, and lifting tier "off" turns on local-only
        # trimming (X.41): on 2026-09-23 a bumped qwen3.8-max run then
        # microcompacted 65 times, each rewrite discarding its prompt cache.
        # Keep what the bump actually bought: a counter reset and one more chance.
        recovery_method = "retry:cloud_tier_off"
        recovered = True
        breaker.record_success()
    elif active_tier in _TIER_BUMP_LADDER and context.adapter is not None:
        # Bump the adapter tier one rung up (off → light, light → full).
        #
        # ⚠ ON A COPY. This used to write `context.adapter.tier` straight
        # through to the ADAPTER OBJECT, which the daemon shares with every
        # session — and it is the only write to `.tier` outside the adapter's
        # constructor, so nothing ever put it back. One turn that tripped the
        # breaker raised strictness for every session, on every surface, for
        # the life of the process. The bump is meant to be one-shot recovery
        # for THIS run (`breaker.recovery_attempted` says so), and a copy is
        # what makes the scope match the intent. Shallow: the adapter's own
        # collaborators stay shared, only the tier binding is ours.
        next_tier = _TIER_BUMP_LADDER[active_tier]
        try:
            context.adapter = copy.copy(context.adapter)
            context.adapter.tier = next_tier
            new_tier = next_tier
            recovery_method = f"tier_bump:{active_tier}->{next_tier}"
            recovered = True
            breaker.record_success()   # clear counters so the loop can continue
        except Exception as exc:
            log.warning("Tier bump failed: %s", exc, exc_info=True)
            recovery_method = "tier_bump_failed"
    else:
        # Tier is already full (or unknown) — no recovery available.
        recovery_method = "no_recovery_available"

    # Mark as attempted regardless of outcome so we don't loop the diagnosis.
    breaker.recovery_attempted = True

    # ── Golden Trace Capture sprint: fetch golden reference for this tool ─
    # If cloud teacher models have successfully called this tool with zero
    # adapter retries, surface the most recent "parsed_tool_call" JSON in
    # the user-facing diagnostic and persist it on the SQLite row.
    golden_reference: str | None = None
    if context.telemetry is not None and hasattr(context.telemetry, "get_golden_traces"):
        try:
            golden = context.telemetry.get_golden_traces(tool_name=tool_name, limit=3)
            if golden:
                best = golden[0]
                golden_reference = best.get("parsed_tool_call") or None
        except Exception:
            log.debug("get_golden_traces failed in diagnose", exc_info=True)

    # ── Step 2: Log (write SQLite row AFTER we know recovery outcome) ─
    if context.telemetry is not None and hasattr(context.telemetry, "record_diagnosis"):
        try:
            context.telemetry.record_diagnosis(
                model_id=active_model_id,
                adapter_tier=str(active_tier),
                tool_name=tool_name,
                failure_category=category,
                config_drift=config_drift,
                raw_sample=(raw_samples[-1] if raw_samples else None),
                recovered=recovered,
                recovery_method=recovery_method,
                golden_reference=golden_reference,
            )
        except Exception:
            log.warning("Telemetry record_diagnosis failed", exc_info=True)

    # ── Step 4: Build user-facing message ─────────────────────────
    if recovery_method == "retry:cloud_tier_off":
        status = (
            "attempted (retry at tier 'off' — a cloud provider's tool calls are "
            "structured by its API, so there is no adapter tier to raise), "
            "will retry once"
        )
    elif recovered:
        status = f"attempted ({recovery_method}), will retry once"
    elif recovery_method == "already_attempted":
        status = "not possible (recovery already tried once this run)"
    elif recovery_method == "diagnostic_only:special_char_escape":
        status = (
            "not possible automatically — the model's arguments contained "
            "unescaped special characters (%, backticks). Simplify the "
            "command by hand and retry."
        )
    elif recovery_method == "no_recovery_available":
        status = (
            f"not possible at tier '{active_tier}' — already at the strictest "
            f"adapter configuration."
        )
    elif recovery_method == "tier_bump_failed":
        status = "attempted, failed (could not bump adapter tier)"
    else:
        status = f"not possible ({recovery_method})"

    message = _format_diagnostic_message(
        trip_count=breaker._identical_count or len(raw_samples),
        model_id=active_model_id,
        adapter_tier=str(active_tier),
        failure_category=category,
        config_drift=config_drift,
        recovery_status=status,
        intended_action=intended_action,
        golden_reference=golden_reference,
    )

    return _RecoveryResult(
        recovered=recovered,
        recovery_method=recovery_method,
        failure_category=category,
        diagnostic_message=message,
        config_drift=config_drift,
        new_tier=new_tier,
    )


class SharedLoopContextMutation(RuntimeError):
    """A per-run field was written on a context that is shared across runs."""


@dataclass
class LoopContext:
    """Context shared across a loop run.

    ⚠ ONE INSTANCE SERVES EVERY SESSION. ``run_daemon`` builds the web
    context ONCE at startup and hands the same object to every Beacon, REST
    and WebSocket turn (``daemon.py`` → ``launch_web(loop_context=...)``).
    That is deliberate — most of what lives here is a service bundle (the
    tool registry, the security gate, the hook executor, telemetry, the
    router) that SHOULD be shared and is never written to.

    A handful of fields are not like that. ``provider``, ``adapter``,
    ``model``, ``backend`` and ``system_prompt`` are rewritten mid-run by the
    router, by provider fallback and by the identity-line rewrite, and
    ``pair_pending`` accumulates within a run. Written on the shared
    instance, each of those crosses into every other session:

    * the ROUTER RACE — ``/claude`` in one chat swapped the provider,
      adapter and model for every concurrent session, because turn locks are
      per-session and this object is not;
    * the IDENTITY-LINE LEAK — ``system_prompt`` was rewritten IN PLACE to
      name the routed model, so the next session's prompt claimed to be the
      previous session's model, and each rewrite compounded on the last;
    * the TIER-BUMP LEAK — ``context.adapter.tier = next_tier`` mutated the
      shared ADAPTER OBJECT, and nothing anywhere restores it, so one bad
      turn raised strictness for every session for the life of the daemon;
    * the PAIR STASH — a rejected call in one session could pair with a
      matching success in ANOTHER, manufacturing a repair pair that never
      happened and filing it as training data.

    The fix is structural rather than remembered: :meth:`for_run` makes a
    per-run copy that every mutation lands on, ``run_loop`` calls it once per
    turn so both loop construction sites get it for free, and :meth:`seal`
    makes the shared instance REFUSE those writes so a future mutation is an
    exception instead of a leak.

    The precedent is already here: ``mode``, ``session_id``, ``ephemeral``,
    ``profile_resolver`` and ``workspace_resolver`` were each moved off this
    object one at a time for exactly this reason. This generalises it.
    """

    provider: ModelProvider
    model: str
    system_prompt: str
    max_tokens: int
    tool_registry: object | None = None       # ToolRegistry — wired in Sprint 2
    permission_checker: object | None = None  # PermissionChecker — wired in Sprint 4
    hook_executor: object | None = None       # HookExecutor — wired in Sprint 2
    # Pillars shadow seam (hooks/1.0, observe-only): a ShadowSeam, a live
    # ShadowSlot (pillars/live.py; run_loop resolves it to a seam or None once
    # per turn, on the turn's own copy), or None. None is the default
    # everywhere and the ONLY state a daemon with no pillar program configured
    # ever sees.
    shadow_seam: object | None = None
    adapter: object | None = None             # ModelAdapter — wired in Sprint 3
    telemetry: object | None = None           # ToolCallTelemetry — wired in Sprint 3
    cwd: Path = field(default_factory=Path.cwd)
    # The configured workspace root the daemon chose for turns with no workspace of their own
    # (context/workspace.default_work_folder), or None. When a run's folder IS this root, a relative write
    # resolves there for the gate exactly as the tool resolves it, as in a workspace session (#345 kept
    # relative writes unknown only because the process's folder was an accident). It names the folder, not
    # "cwd is the root": a copy of this context with another cwd (a bot's workspace) must not inherit it.
    chosen_work_root: Path | None = None
    max_turns: int = SHIPPED_MAX_TURNS
    max_tool_iterations: int = SHIPPED_MAX_TOOL_ITERATIONS
    # SPRINT-coding-mode v2 (scope item 1): per-RUN thinking override,
    # forwarded on every model call this context makes. None = provider
    # default (the global suppress_thinking config, normally True for
    # gemma); False = this run's calls think, WITHOUT flipping the global
    # default. The F1 envelope records the effective flag per call
    # (subsystem_runs.thinking), which is how tests assert it.
    suppress_thinking: bool | None = None
    # M5: hard ceiling on a single tool's execution. A hung tool (browser,
    # LSP, MCP, TTS — anything without its own deadline) otherwise freezes the
    # turn AND the session. Generous default so legitimate slow tools survive;
    # a tool can raise its own bar via the ``execution_timeout_seconds`` class
    # attribute on BaseTool.
    tool_timeout_seconds: float = 300.0
    # Cloud providers (adapter.tier == "off") typically chew through
    # iterations faster — Claude plans multi-step sequences that Gemma
    # would never attempt. When set, this limit applies whenever the
    # active adapter is at TIER_OFF; otherwise we fall back to the
    # local limit above.
    max_tool_iterations_cloud: int | None = None
    permission_prompt: PermissionPrompt | None = None
    # The surface says a person is at the keyboard: interactive `oara` on a real terminal, and nothing else
    # (cli/terminal_approval.py). The loop takes the origin only from _run_origin. Said outright because that chat's session id
    # ("cli-<hex>") names no person, and an id must not be able to claim one. A copy of this context for another
    # run (a bot) clears it.
    owner_present: bool = False
    ask_user_prompt: AskUserPrompt | None = None
    tool_metadata: dict[str, object] | None = None
    # Delegation chain (blackboard protocol §10, experimental, off by
    # default): who this run's agent IS and who granted it the turn. Set by
    # the surface that builds the context (the daemon reads
    # blackboard.delegation_chain; a subagent spawner names the parent).
    # None = the feature is off or the surface has no identity to give —
    # the telemetry rows then carry NULL, exactly as before. The loop
    # publishes them to RUN_ACTING / RUN_DELEGATED around the run so every
    # tool_calls row records who acted and who granted it.
    acting_agent: str | None = None
    delegated_by: str | None = None
    # Sprint 10: Model Router + Divergence Detector
    model_router: object | None = None
    divergence_detector: object | None = None
    # Sprint 20: LSP post-result hooks (modify tool result after execution)
    post_result_hooks: list[object] | None = None
    # Opt-in run-scoped orchestration guards (read-before-edit hint,
    # repeated-error hint, and bounded subagent handoff compaction). None when off.
    orchestration_pipeline: object | None = None
    # Tool Calling Middle Layer sprint
    tool_loader: object | None = None     # DynamicToolLoader for deferred loading
    compactor: object | None = None       # ContextCompactor (compaction.enabled)
    # SPRINT-provider-fallback: where a turn goes when the provider fails TERMINALLY (auth /
    # billing — never a 429, which is already retried a layer down). None disables it, which is
    # also the Phase 4 opt-out coding mode relies on to keep its pinned-provider guarantee.
    fallback: object | None = None        # FallbackTarget
    # Per-model output caps (providers/output_caps.OutputCaps). Each request
    # asks for the cap of the model serving it, the fallback's included; None
    # sends ``max_tokens`` for every model, as before (tests, harnesses).
    output_caps: object | None = None
    # Registry name of the local box serving this context after routing
    # (`/4090` → "4090"); None for the primary and for cloud overrides. The
    # window lookup passes it so the compactor budgets THAT box's reported
    # n_ctx, not the primary's.
    backend: str | None = None
    # The picker key (`qwen`, `4090`, `local`) and provider name of the route
    # serving this run, as the routing stage decided them — what a worker the
    # run spawns inherits (tasks/worker_route.py). None when the route has no
    # key: a task rule, smart routing, or a mid-run model fallback.
    route_key: str | None = None
    route_provider: str | None = None
    # H1: per-result cap (tokens) applied to EACH tool result before injection,
    # via ToolResultTruncator's per-tool strategies. 0 disables (back-compat for
    # tests/benchmarks). Runs before the cross-result turn budget below, and
    # unlike that budget it also caps error results.
    tool_result_max: int = 0
    tool_results_turn_budget: int = 8000  # max tokens across ALL results per turn
    microcompact_after_turns: int = 3     # compact tool results older than N turns
    # Rewriting history invalidates the provider's cached prompt prefix. That
    # trade is worth it on a small local window and a clear loss on a cloud
    # one (see _microcompact_old_results), so cloud tiers skip it by default.
    # Set True to force the old behavior everywhere.
    microcompact_on_cloud: bool = False
    # anatomy.include_in_hosted_prompt. Off: a request to a hosted model gets
    # the machine-and-network section replaced by a pointer to the anatomy
    # tool (prompt_assembler.infrastructure_for_route). Local routes always
    # carry it.
    infrastructure_in_hosted_prompt: bool = False
    microcompact_keep_chars: int = 200    # chars to keep per compacted result
    microcompact_keep_chars_no_lcm: int = 500  # chars if LCM hasn't ingested
    lcm_engine: object | None = None      # LCMEngine for microcompaction checks
    # Agent profile (selector survey → wired): a zero-arg callable returning
    # the ACTIVE AgentProfile (or None = unfiltered). A RESOLVER rather than a
    # profile so /profile and Beacon switches reach the NEXT run through this
    # long-lived context — per-session values must be per-call parameters.
    profile_resolver: object | None = None
    # What the connecting client itself sent as instructions on the OpenAI-compatible route (web/openai_api.py),
    # kept apart from system_prompt so a run held to a profile, which is not sent the owner's prompt, still gets it.
    client_instructions: str = ""
    # Item W (2026-09-01): per-session working directory. A RESOLVER, like
    # profile_resolver — this context is shared by every session, so the
    # workspace is looked up per run, never stored here. Returns a Path (or
    # None = follow ``cwd`` and the gate's configured roots). When set, for
    # that run: relative paths resolve there, the tool execution context's
    # cwd is it, the SecurityGate's write boundary is it (the gate follows
    # the session), bash's lock and write floor use it, and the "# Project
    # Instructions" section is the one discovered from it.
    workspace_resolver: object | None = None
    # The exact "# Project Instructions" text the boot prompt carries (from
    # prompt_assembler.project_files_section for the daemon's own cwd), so a
    # session workspace can swap its own section in by exact substring. None
    # when the boot prompt has no such section.
    boot_project_prompt: str | None = None
    # (config, cwd) -> the section text for a workspace. Set by the daemon to
    # prompt_assembler.project_files_section bound to its config.
    project_prompt_builder: object | None = None
    # File memory (MEMORY.md + USER.md), re-read once per run. The boot prompt
    # carries the "# Memory" section as it was at startup, and the memory tool
    # and PUT /api/memory/current write the files at once, so without this the
    # model saw the boot copy until a restart. boot_memory_prompt is the exact
    # section text the boot prompt carries (None = it had none);
    # memory_prompt_builder is a zero-arg callable returning the current
    # section (prompt_assembler.memory_section). None = no refresh.
    boot_memory_prompt: str | None = None
    memory_prompt_builder: Callable[[], str | None] | None = None
    # Item 4: per-turn file checkpoints (prometheus.checkpoints.FileCheckpointStore).
    # Used only when the run has a session workspace — that is the write
    # domain the bwrap floor bounds, so it is the domain a checkpoint can
    # honestly claim to restore. None = no checkpoints.
    checkpoint_store: object | None = None
    # Phase 3.5: session_id used by the router's per-session override lookup.
    # Telegram: str(chat_id). Slack: str(channel_id). CLI: "cli". Web: "web".
    # Reserved: None and "system" never match any override (eval/benchmark/
    # cron/SENTINEL-adjacent paths use these so user commands never leak in).
    session_id: str | None = None
    # SPRINT-2 WS1: live ChatSession handle. When wired, run_loop drains the
    # ``queued_steers`` list before each model call and appends them to the
    # system prompt as a "[STEER FROM USER, mid-turn]: ..." addendum. None
    # when run from contexts that don't have a persistent session
    # (benchmarks, evals, cron). See engine/session.py module docstring.
    session_state: object | None = None
    # SPRINT-2 WS2: file-mutation verifier. When wired, the loop calls
    # ``pre_tool_use`` / ``post_tool_use`` around every tool dispatch and
    # ``post_turn`` when a turn ends without further tool calls. A summary of
    # claimed-vs-actual filesystem changes is appended as an injected turn
    # (``provenance="file_mutation_verifier"``) so the agent sees it on its
    # next turn. See prometheus/hooks/file_mutation_verifier.py.
    #
    # UNIQUE AMONG THE FIELDS HERE: this one is mutable STATE, not config, and
    # the daemon shares ONE instance across every surface. It is safe on this
    # shared context only because ``run_loop`` scopes every call to a per-turn
    # key. Anything else stateful added here needs the same treatment.
    file_mutation_verifier: object | None = None
    # Repair-pair flywheel: failed-call stash awaiting a matching success
    # within this loop run (keyed by tool name; "_malformed" for provider-
    # dropped empty envelopes). Lazily initialized; see learning/pair_capture.
    pair_pending: dict | None = None
    # Gym dual-scoring seam (series-2). Optional, None in production — the
    # ONLY caller is the gym runner, which scores the model's RAW emission
    # separately from the call that ACTUALLY EXECUTED (post adapter
    # repair/unwrap). messages keep the raw ToolUseBlock; the repaired input
    # is local to _execute_tool_call, so this callback is the one place both
    # are correlated by tool_use_id. Signature:
    #   observer(tool_use_id: str, raw: {"name","input"}, executed: {"name","input"})
    # Fires once per call that reaches execution, after all input mutations.
    # Inert by default → no live model-facing behavior change (Hard Rule 5).
    tool_call_observer: object | None = None
    # PASSIVE RECALL (MEMORY-3 follow-up): optional MemoryRecall. When wired,
    # run_loop matches the latest user message against memory.db facts and
    # appends a "# Recalled memory" section to THIS run's request-only system
    # prompt (the steer/nudge channel) — never to messages/history, or the
    # extractor would re-ingest its own output next cycle. None (benchmarks,
    # evals, coding mode, gym) = no recall, byte-identical prompts.
    memory_recall: object | None = None
    # SUNRISE: PeriodicNudge — a self-reflection prompt every N completed
    # assistant rounds within a run. Lives HERE, not on AgentLoop, because
    # ``AgentLoop.run_async`` is not the only entry point: the web bridge
    # (web/ws_server.py:_run_agent) drives ``run_loop`` directly with a
    # pre-built context, so anything the AgentLoop wrapper does around the
    # loop is invisible to every web / Beacon / Bridge turn. See the module
    # docstring of tests/test_run_async_web_parity.py.
    nudge: object | None = None
    # Wrap-up nudge threshold for unattended bot runs. When set to a positive
    # integer N, run_loop appends a request-only system-prompt addendum on every
    # remaining round once remaining rounds or tool iterations drop to <= N, with
    # updated counts each round, instructing the model to stop gathering new data
    # and immediately save its deliverable. None = disabled (default everywhere).
    wrap_up_nudge_remaining: int | None = None

    #: Fields a run rewrites. Sealed instances refuse them; :meth:`for_run`
    #: is how a run gets a copy it may write. ``pair_pending`` is here for a
    #: different reason than the rest — it is not rewritten, it ACCUMULATES,
    #: and its own field comment already says "within this loop run".
    PER_RUN_FIELDS: ClassVar[frozenset[str]] = frozenset({
        "provider", "adapter", "model", "backend", "system_prompt",
        "pair_pending", "route_key", "route_provider",
    })

    #: Not a dataclass field, deliberately: ``dataclasses.replace`` copies
    #: fields only, so a copy of a sealed context comes back UNSEALED — which
    #: is exactly what a run needs, with nothing to remember to clear.
    _sealed: ClassVar[bool] = False

    def __setattr__(self, name: str, value: object) -> None:
        if name in LoopContext.PER_RUN_FIELDS and getattr(self, "_sealed", False):
            raise SharedLoopContextMutation(
                f"{name!r} was written on a SEALED LoopContext. This object is "
                f"shared by every session on this daemon, so the write would "
                f"reach turns it was never meant for — the router race, the "
                f"identity-line leak and the tier bump were all this. Take a "
                f"per-run copy with LoopContext.for_run() and write to that; "
                f"run_loop() already does, so a mutation reaching this line "
                f"comes from somewhere that bypassed it."
            )
        object.__setattr__(self, name, value)

    def seal(self) -> "LoopContext":
        """Mark this instance as shared: per-run writes now raise.

        Called by the daemon on the one context every web session shares.
        Returns self so it can be chained onto construction.
        """
        object.__setattr__(self, "_sealed", True)
        return self

    @property
    def sealed(self) -> bool:
        return bool(getattr(self, "_sealed", False))

    def for_run(self) -> "LoopContext":
        """A copy this turn may write to, leaving the shared instance alone.

        Shallow by design. The service bundle — registry, gate, hooks,
        telemetry, router, the file-mutation verifier — must stay the SAME
        objects: they carry state the daemon means to share, and the verifier
        in particular is already turn-scoped by key rather than by instance.
        Only the binding of the per-run FIELDS is private to the run.

        ``pair_pending`` is the one exception to "shallow": the run gets its
        own dict. A stash that outlives its run is how a rejected call in one
        session pairs with a matching success in ANOTHER — a repair pair that
        never happened, filed as training data. It is COPIED rather than
        emptied so a caller that seeds a stash still has it honoured; in
        production nothing seeds one, and because every write during a run
        lands on this copy, the shared instance's dict stays empty for the
        life of the daemon either way.

        ``adapter`` stays shared here on purpose — swapping it costs a copy
        on every turn for a mutation almost no turn makes. The one place that
        writes THROUGH it (the tier bump in ``_do_diagnose_and_recover``)
        copies it there instead, so the cost falls on the rare path.
        """
        return replace(self, pair_pending=dict(self.pair_pending or {}))


def _effective_max_tool_iterations(context: LoopContext) -> int:
    """Resolve the iteration limit for the currently-active provider.

    Cloud providers (adapter.tier == "off") use
    ``max_tool_iterations_cloud`` when configured; everything else —
    tier=light, tier=full, or no adapter — uses the local
    ``max_tool_iterations``. If ``max_tool_iterations_cloud`` is None,
    both paths share the local limit (fully backward-compatible).

    The resolver runs at each guard check rather than at context
    construction because the active provider/adapter can swap mid-loop
    via model fallback (see ``_try_model_fallback``).
    """
    if context.max_tool_iterations_cloud is None:
        return context.max_tool_iterations
    adapter = context.adapter
    if adapter is not None and getattr(adapter, "tier", None) == "off":
        return context.max_tool_iterations_cloud
    return context.max_tool_iterations


# Item W: the per-run (cwd, workspace_roots) pair. A ContextVar rather than
# a LoopContext field because the context is shared by every session and
# must not carry per-run state; a ContextVar is copied into each task
# asyncio.gather spawns for parallel tools, so a tool call always sees the
# run that dispatched it. None = the daemon's cwd and the gate's own roots.
_RUN_PATHS: contextvars.ContextVar = contextvars.ContextVar("prometheus_run_paths", default=None)


def _cwd_is_chosen_root(context: "LoopContext", run_cwd: Path) -> bool:
    """Whether *run_cwd* is the workspace root the daemon chose as the agent's folder (not the process's own)."""
    root = getattr(context, "chosen_work_root", None)
    return root is not None and Path(run_cwd) == Path(root)


def _run_paths(context: "LoopContext") -> tuple[Path, tuple[Path, ...] | None]:
    """(cwd, workspace_roots) for the run in progress, else the daemon's."""
    current = _RUN_PATHS.get()
    if current is None:
        return context.cwd, None
    return current


# WP-X.21 T14: which (model, provider name) SERVED the round in progress, when
# that is not the context's own — i.e. the provider fallback served it. None
# otherwise. Telemetry reads it and nothing else does: the next round still
# asks the primary, and no decision is taken on it. Without it, every row a
# degraded round wrote named the model that FAILED, and a local fallback's
# successful call was flagged golden under the cloud provider's name — student
# output filed as a teacher example. A ContextVar for _RUN_PATHS's reason: the
# read-only tool calls run under gather, in tasks that copy the context.
_ROUND_SERVING: contextvars.ContextVar = contextvars.ContextVar("prometheus_round_serving", default=None)

# The session the run's rows are recorded under (WP-X.21 T3): the recorded id
# (the turn's conversation, or a record-only run's own id), None on an
# ephemeral turn. For _log_iteration, whose 14 call sites have no session in
# scope; a ContextVar for _RUN_PATHS's reason. The variable itself lives in
# engine/tool_context.py so the approval queue can read it too (it stamps each
# pending request with the session that raised it); this is that same object.
from prometheus.engine.tool_context import RUN_SESSION as _RUN_SESSION  # noqa: E402
from prometheus.engine.tool_context import TURN_TRUST as _TURN_TRUST_VAR  # noqa: E402


def _run_origin(context: LoopContext) -> str:
    """Whether a person is present for this run: ``"user"`` or ``"system"``, for the loop's own two readers.

    ``owner_present`` never counts in a bot's or an unattended run, whatever context it was handed. Tools are not told
    about it: the message tool still reads the session id alone, so from a terminal chat a Discord or webhook message
    goes only to the URL the owner configured. (Telegram and Slack take a recipient at any origin.)
    """
    from prometheus.engine.tool_context import is_bot_run_context, is_unattended_run
    from prometheus.permissions.checker import ORIGIN_USER, origin_from_session_id

    if context.owner_present is True and not (is_bot_run_context() or is_unattended_run()):
        return ORIGIN_USER
    return origin_from_session_id(context.session_id)


def _turn_trust() -> tuple[bool, str | None]:
    return _TURN_TRUST_VAR.get()


# The turn the run is recording into telemetry v2 (WP-X.54 T-3): a _TurnRecord,
# or None when the run has no telemetry. Beside _RUN_SESSION for the same
# reason: _log_iteration and the tool-call writers stamp turn_id and
# round_index and have no turn in scope. The read-only calls run under gather in
# tasks that COPY the context, which is why the record is one mutable object
# rather than values rebound per round.
_RUN_TURN: contextvars.ContextVar = contextvars.ContextVar("prometheus_run_turn", default=None)
_RUN_ORCH_KEY: contextvars.ContextVar[str | None] = contextvars.ContextVar("prometheus_run_orch_key", default=None)

# The tool names the round in progress OFFERED the model (its payload, or the
# prompt-listed tools at tier full), a frozenset; None outside a run. Set per
# round, before the round's calls are dispatched, so a call's lucky-guess
# check reads what was sent instead of recomputing it (audit 2026-10-16: 25 of
# 28 recorded lucky guesses were tools the round HAD offered). A ContextVar
# for _ROUND_SERVING's reason.
_ROUND_OFFERED: contextvars.ContextVar = contextvars.ContextVar("prometheus_round_offered", default=None)


def _offered_names(active_tools: list[dict], payload_tools: list[dict], tools_enabled: bool) -> frozenset[str]:
    """The tool names one round offers: its payload's, else (tier full: the
    tools ride the system prompt) the run's formatted list; none on a
    no-tools round."""
    if not tools_enabled:
        return frozenset()
    source = payload_tools or active_tools or []
    return frozenset(
        str(s.get("name") or (s.get("function") or {}).get("name") or "") for s in source
    ) - {""}


class _CatalogState:
    """A local run's catalog (context/tool_stubs.py): the tools it offered as
    skeletons, and the schema refusals each has had this turn."""

    __slots__ = ("undescribed", "refusals")

    def __init__(self, undescribed: frozenset[str]) -> None:
        self.undescribed = undescribed
        self.refusals: dict[str, int] = {}


class _ServingTier:
    """What resolve_deferred() reads off an adapter: its tier ("off" = a cloud API)."""

    __slots__ = ("tier",)

    def __init__(self, tier: str | None) -> None:
        self.tier = tier


def _profiled_or_all(schemas: list[dict], profile: object) -> list[dict]:
    """*schemas* cut to *profile*. A profile that matches none of them is a mistyped one and is ignored
    (every schema), except a HELD profile (a held device's run), which has no fallback that widens it."""
    from prometheus.config.profiles import filter_tools_by_profile

    filtered = filter_tools_by_profile(schemas, profile)  # type: ignore[arg-type]
    return filtered if filtered or getattr(profile, "held", False) else schemas


def _run_hold(resolver: Callable[..., object], *session_ids: str | None) -> object | None:
    """The profile the operator HOLDS this run to (``AgentProfile.held``), or None.

    Asked under the run's own session and under the id it is recorded as: ``POST /api/chat`` passes its
    conversation as ``record_session_id`` only, and a held device's turn there must be held as surely as one
    on the WebSocket. The recorded id is RECORD-ONLY everywhere else; here it can only take tools away, never
    add any or change the permission origin. A resolver that takes no session (written before per-session
    binding) has no holds.
    """
    seen: set[str] = set()
    for sid in session_ids:
        if not sid or sid in seen:
            continue
        seen.add(sid)
        try:
            profile = resolver(sid)
        except TypeError:
            return None
        except Exception:
            log.warning("profile resolver failed while checking %s for a hold", sid, exc_info=True)
            continue
        if getattr(profile, "held", False):
            return profile
    return None


def _catalog_for(context: "LoopContext", tier: str | None, active_profile: object
                 ) -> tuple[list[dict], frozenset[str]] | None:
    """The tools a run offers a model of *tier*, by the run-start rules (the
    deferral tri-state, local_catalog, the profile), and the names sent as
    stubs. None without a tri-state loader. For a mid-turn switch of the
    serving model (a fallback): the catalog describes the model actually
    called, as routing does at run start (#462)."""
    loader = context.tool_loader
    if loader is None or not hasattr(loader, "resolve_deferred"):
        return None
    deferred, _ = loader.resolve_deferred(_ServingTier(tier))

    def _profiled(schemas: list[dict]) -> list[dict]:
        if active_profile is None:
            return schemas
        return _profiled_or_all(schemas, active_profile)

    if deferred and getattr(loader, "catalog_mode", "names") == "stubs":
        from prometheus.context.tool_stubs import catalog

        return catalog(_profiled(loader.schemas_for_run(False)))
    return _profiled(loader.schemas_for_run(deferred)), frozenset()


@dataclass(frozen=True)
class RunAdvertisement:
    """What a run is offered, decided once at run start by :func:`resolve_run_advertisement`."""

    #: The schemas the run sends (under local_catalog "stubs", the full ones and the skeletons together).
    schemas: list[dict]
    #: The deferral tri-state, resolved for this run's adapter, and why.
    deferred: bool
    source: str
    #: The profile the run is limited to, advertised AND called (``RUN_PROFILE``); None for no limit. A
    #: non-held profile that matches none of the advertised tools is ignored (None), a held one never is.
    profile: object | None
    #: The profile the operator HOLDS this run to (a held device, a voice origin), or None.
    held: object | None
    #: The tool names sent as skeletons (local_catalog "stubs" on a deferred run); None when none were.
    undescribed: frozenset[str] | None
    catalog_mode: str


def _unattended_dropped_mcp_tool_names(context: "LoopContext") -> set[str]:
    """Return MCP tool names excluded by ``unattended_safe_tools`` for bot/unattended runs."""
    registry = getattr(context, "tool_registry", None)
    if registry is None or not hasattr(registry, "list_tools"):
        return set()
    try:
        all_tools = list(registry.list_tools())
    except Exception:  # noqa: BLE001
        return set()
    if not all_tools:
        return set()
    meta = getattr(context, "tool_metadata", None)
    raw_servers = meta.get("mcp_server_configs") if isinstance(meta, dict) else None
    server_configs: dict[str, dict[str, object]] = (
        raw_servers if isinstance(raw_servers, dict) else {}
    )
    from prometheus.mcp.unattended import filter_unattended_mcp_tools

    kept = filter_unattended_mcp_tools(all_tools, server_configs, unattended=True)
    kept_names = {getattr(t, "name", "") for t in kept}
    return {
        str(getattr(t, "name", ""))
        for t in all_tools
        if getattr(t, "name", "") not in kept_names
    }


def resolve_run_advertisement(
    context: "LoopContext",
    *,
    tools_enabled: bool,
    effective_session_id: str | None,
    record_session_id: str | None = None,
    quiet: bool = False,
) -> RunAdvertisement:
    """The tools a run is offered and the profile it is limited to, by the run-start rules.

    A HELD run's profile is worked out first and is in effect (``RUN_PROFILE``) while the schemas are built: a
    tool whose description depends on who is asking (``vault_search``'s library catalog leaves out sensitive
    libraries on a held run) describes itself to the held run. It is reset before this returns.
    """
    hold = (_run_hold(context.profile_resolver, effective_session_id, record_session_id)
            if context.profile_resolver is not None else None)
    if hold is None:
        return _resolve_run_advertisement(
            context, tools_enabled=tools_enabled, effective_session_id=effective_session_id,
            record_session_id=record_session_id, quiet=quiet, hold=None)
    from prometheus.config.profiles import RUN_PROFILE

    token = RUN_PROFILE.set(hold)  # type: ignore[arg-type]
    try:
        return _resolve_run_advertisement(
            context, tools_enabled=tools_enabled, effective_session_id=effective_session_id,
            record_session_id=record_session_id, quiet=quiet, hold=hold)
    finally:
        RUN_PROFILE.reset(token)


def _resolve_run_advertisement(
    context: "LoopContext",
    *,
    tools_enabled: bool,
    effective_session_id: str | None,
    record_session_id: str | None,
    quiet: bool,
    hold: object | None,
) -> RunAdvertisement:
    """:func:`resolve_run_advertisement`, with the run's hold already worked out.

    Moved verbatim out of ``_run_loop``, which calls it once per run (after routing, before the round loop) and
    applies its two side effects itself: ``RUN_PROFILE`` and the stub catalog's state. Pure otherwise, so
    ``GET /api/sessions/{id}/toolsets`` (tools/toolsets.py) asks the very same question for a chat's next run.
    ``quiet`` turns the empty-filter ERROR into a debug line, for a reader that is not starting a run.
    """
    tool_schema: list[dict] = []
    deferred_tools_active = False
    deferred_source = "tools disabled"
    if tools_enabled:
        if context.tool_loader is not None and hasattr(context.tool_loader, "resolve_deferred"):
            deferred_tools_active, deferred_source = (
                context.tool_loader.resolve_deferred(context.adapter)
            )
            tool_schema = context.tool_loader.schemas_for_run(deferred_tools_active)
        elif context.tool_loader is not None and hasattr(context.tool_loader, "active_schemas"):
            # Duck-typed loaders (tests, plugins) without the tri-state API.
            deferred_source = "legacy loader (no tri-state support)"
            tool_schema = context.tool_loader.active_schemas()
        elif context.tool_registry is not None and hasattr(context.tool_registry, "to_api_schema"):
            deferred_source = "no tool loader (registry direct)"
            tool_schema = context.tool_registry.to_api_schema()

    # Agent profile filter (selector survey → wired). Applied HERE — after
    # source resolution so it treats all three sources identically, before
    # the freeze so the run stays prefix-stable, and before the telemetry row
    # so "advertised" states what the model actually saw. Resolved per run:
    # a /profile or Beacon switch affects the next run, not a restart.
    active_profile = None
    # A HELD run first (a device the operator holds to a profile): its profile limits what the run is offered
    # AND what it may call, with no fallback that widens it, whether or not tools are advertised this run.
    _hold = hold
    if _hold is not None:
        active_profile = _hold
        if tool_schema:
            tool_schema = _profiled_or_all(tool_schema, _hold)
    elif tools_enabled and tool_schema and context.profile_resolver is not None:
        try:
            # Pass the run's session so a session-bound profile wins over the global
            # one. BOTH ARITIES are supported deliberately: a resolver written before
            # per-session binding takes no argument, and letting that raise would be
            # caught below and silently advertise the UNFILTERED catalog — a profile
            # mechanism disabled by a signature mismatch, which is precisely how the
            # 2026-08-11 survey found this whole feature was a label. Narrow TypeError
            # only, so a real error inside the resolver still surfaces.
            #
            # effective_session_id, NOT context.session_id (#458): on the web path
            # the context is shared and its id is the routing namespace ("web"),
            # not this turn's conversation. Resolving a session-bound profile
            # under "web" looks up the wrong binding — the same substitution the
            # telemetry row had. DESCRIPTIVE READERS ONLY (see the
            # effective_session_id definition in _run_loop): never feed this to
            # origin_from_session_id.
            try:
                active_profile = context.profile_resolver(effective_session_id)
            except TypeError:
                active_profile = context.profile_resolver()
        except Exception:
            log.warning("profile resolver failed — advertising unfiltered", exc_info=True)
        if active_profile is not None:
            from prometheus.config.profiles import filter_tools_by_profile

            filtered = filter_tools_by_profile(tool_schema, active_profile)
            if filtered:
                tool_schema = filtered
            else:
                # A profile that filters the catalog to NOTHING is a config
                # error wearing a quiet face — advertising zero tools is the
                # vault_search failure shape (the model concludes the
                # capability does not exist). Fail loud, run unfiltered.
                (log.debug if quiet else log.error)(
                    "profile %r filtered all %d advertised tools — "
                    "advertising unfiltered instead; fix the profile's tool "
                    "names", active_profile.name, len(tool_schema),
                )
                active_profile = None
        # What the run advertises and what it may CALL now follow the same profile: before this, the
        # call path read the full registry, so a tool the profile left out ran when the model named
        # it. Returned (and set by run_loop) after the empty-filter fallback above, so a profile that
        # matches no tool limits neither.

    # Enforce unattended_safe_tools on EVERY bot or unattended run path (fail closed).
    from prometheus.engine.tool_context import is_bot_run_context as _adv_is_bot
    from prometheus.engine.tool_context import is_unattended_run as _adv_is_unattended
    from prometheus.memory.session_kind import is_bot_session as _adv_is_bot_session

    _enforce_unattended_mcp = (
        _adv_is_bot()
        or _adv_is_unattended()
        or _adv_is_bot_session(effective_session_id)
        or _adv_is_bot_session(record_session_id)
    )
    _dropped_mcp = _unattended_dropped_mcp_tool_names(context) if _enforce_unattended_mcp else set()
    if _dropped_mcp and tool_schema:
        tool_schema = [s for s in tool_schema if s.get("name") not in _dropped_mcp]

    # A deferred local run offers EVERY tool (audit 2026-10-16, fix 3): the
    # most-used in full, the rest as skeletons, sorted, frozen for the run
    # (context/tool_stubs.py). tools.deferred_loading.local_catalog "names"
    # keeps the old catalog.
    _catalog_mode = getattr(context.tool_loader, "catalog_mode", "names")
    _undescribed: frozenset[str] | None = None
    if tools_enabled and deferred_tools_active and _catalog_mode == "stubs":
        from prometheus.context.tool_stubs import catalog as _catalog

        _every = context.tool_loader.schemas_for_run(False)  # type: ignore[union-attr]
        if active_profile is not None:
            _every = _profiled_or_all(_every, active_profile)
        if _dropped_mcp:
            _every = [s for s in _every if s.get("name") not in _dropped_mcp]
        tool_schema, _undescribed = _catalog(_every)

    return RunAdvertisement(
        schemas=tool_schema, deferred=deferred_tools_active, source=deferred_source,
        profile=active_profile, held=_hold, undescribed=_undescribed, catalog_mode=_catalog_mode,
    )


# The run's _CatalogState, or None when every offered tool was described in
# full. One mutable object per run, for _RUN_TURN's reason.
_RUN_CATALOG: contextvars.ContextVar = contextvars.ContextVar("prometheus_run_catalog", default=None)


class _StopReason:
    """``turns.forced_stop_reason``: why the LOOP ended a turn, not the model.

    NULL means the model chose to stop. The hook contract's ``turn_end``
    payload carries an ``_IterationReason`` value as its ``reason``
    (docs/contracts/hooks.md 4.3), so the stops that have one use it; the rest
    are named for the exit they mark (audit Q4's table).
    """
    CIRCUIT_BREAKER = _IterationReason.CIRCUIT_BREAKER_TRIP
    ITERATION_LIMIT = _IterationReason.MAX_ITERATIONS_HIT
    REPEAT_DETECTOR = _IterationReason.UNPRODUCTIVE_REPEAT
    DIVERGENCE_HALT = _IterationReason.DIVERGENCE_HALT
    EMPTY_RESPONSE = _IterationReason.EMPTY_RESPONSE
    DEGENERATE_OUTPUT = _IterationReason.DEGENERATE_OUTPUT
    CONTEXT_PREFLIGHT = "context_preflight_refusal"
    CONTEXT_OVERFLOW = "context_overflow"
    BOUNDARY_ESCAPE = "boundary_escape"
    FORCED_TOOL_NOT_HONORED = "forced_tool_not_honored"
    OUTPUT_LIMIT = "output_limit"
    NO_FINAL_MESSAGE = "no_final_message"
    PROVIDER_ERROR = "provider_error"
    MAX_TURNS = "max_turns_exhausted"
    CANCELLED = "cancelled"
    ERROR = "error"


def _response_kind(message: ConversationMessage) -> str:
    """``responses.response_kind`` of the message the loop acts on."""
    calls = bool(message.tool_uses)
    text = bool((message.text or "").strip())
    if calls:
        return "mixed" if text else "tool_call"
    return "prose" if text else "empty"


def _fold_repair_kinds(repair_log) -> str | None:  # noqa: ANN001
    """One ``repair_kind`` value for a call's whole ``repair_log``.

    A call can take several repairs (a fuzzy name, then a type coerce), and
    the column is one value (T-2 left the fold to T-3). Each distinct kind
    once, in the order applied, comma-joined: ``fuzzy_name,type_coerce``. The
    common single repair is the bare kind. NULL when nothing was repaired.
    """
    if not repair_log:
        return None
    from prometheus.adapter.validator import repair_kind

    return ",".join(dict.fromkeys(repair_kind(entry) for entry in repair_log))


class _TurnRecord:
    """One turn's telemetry v2 rows: ``turns``, its ``responses``, ``tool_sets``.

    One per ``run_loop`` call (ruling 3; one per coding episode, ruling 5).
    Every write goes through the T-1 queued writer, so nothing here waits on
    SQLite (ruling 6), and nothing here raises into the turn: a refused write
    is the writer's WARNING plus ``silent_failures`` row. ``writer`` None
    records state only, for the ``tool_calls`` columns.

    The turn is two upserts on ``turn_id``: ``start`` at the ``turn_start``
    seam and ``end`` from ``run_loop``'s ``finally``. The id is minted before
    anything that can raise, so a turn that fails before its start write
    still gets its row from ``end``, which repeats the identity columns.

    Prose (spec 4.1a, option b): only a turn's FIRST and LAST prose-only
    responses keep their text. The first is written as it arrives. A later
    one is held until the next response supersedes it (then written without
    text) or the turn ends (then written with it), so rows still land in
    round order and nothing is rewritten. On an ephemeral turn no text is kept.
    """

    def __init__(
        self,
        *,
        turn_id: str,
        session_id: str | None,
        surface: str | None,
        mode: str,
        coding_run_id: str | None,
        ephemeral: bool,
        writer,  # noqa: ANN001 — TelemetryV2Writer, or None
    ) -> None:
        self.turn_id = turn_id
        # turns/responses.session_id is NOT NULL. "" is a turn with no session
        # of its own to record under, or an ephemeral one, whose id the rows
        # must not carry (the tool_calls rule).
        self.session_id = session_id or ""
        self.surface = surface
        self.mode = mode
        self.coding_run_id = coding_run_id
        self.ephemeral = ephemeral
        self._writer = writer
        self.started_at = time.time()
        #: The round in progress, for the tool_calls rows written during it.
        self.round_index = 0
        self.rounds = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.models_used: list[str] = []
        self.tools_used: list[str] = []
        self.not_run_calls = 0
        self.first_prose_round: int | None = None
        self.terminal_kind: str | None = None
        self.forced_stop_reason: str | None = None
        self._fail_streak: dict[str, int] = {}
        self._prose_kept = False
        self._held: dict | None = None
        self._ended = False
        self._sets_written: set[str] = set()

    # -- writes ----------------------------------------------------------

    def _identity(self) -> dict:
        return {
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "coding_run_id": self.coding_run_id,
            "surface": self.surface,
            "mode": self.mode,
            "started_at": self.started_at,
        }

    def _write(self, verb: str, table: str, row: dict, **kw) -> None:
        if self._writer is None:
            return
        try:
            getattr(self._writer, verb)(table, row, **kw)
        except Exception:
            # The writer raises only on a programming error (a bad column
            # name); telemetry must still never be what ends a turn.
            log.warning("telemetry v2: %s into %s failed", verb, table, exc_info=True)

    def start(self, tool_set: dict | None) -> None:
        """The ``turn_start`` seam: the tools offered, then the turn's first half."""
        if tool_set is not None:
            self.tool_set(tool_set)
        self._write("upsert", "turns", self._identity(), key="turn_id")

    def tool_set(self, tool_set: dict) -> None:
        """A ``tool_sets`` row, once per distinct set this turn offers."""
        if tool_set["tool_set_hash"] in self._sets_written:
            return
        self._sets_written.add(tool_set["tool_set_hash"])
        self._write("insert", "tool_sets", tool_set, stamp="created_at", or_ignore=True)

    def response(
        self,
        *,
        round_index: int,
        kind: str,
        tool_call_count: int,
        prose: str,
        model: str | None,
        provider: str | None,
        adapter_tier: str | None,
        ctx_window: int | None,
        tool_set_hash: str | None,
        forced_tool_choice: str | None,
        loop_round_id: str | None,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """One model response: a ``responses`` row, and the turn's running totals."""
        self.rounds += 1
        self.prompt_tokens += prompt_tokens or 0
        self.completion_tokens += completion_tokens or 0
        if model and model not in self.models_used:
            self.models_used.append(model)
        self.terminal_kind = kind
        row = {
            "ts": time.time(),
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "round_index": round_index,
            "loop_round_id": loop_round_id,
            "provider": provider,
            "adapter_tier": adapter_tier,
            "ctx_window": ctx_window,
            "tool_set_hash": tool_set_hash,
            "response_kind": kind,
            "tool_call_count": tool_call_count,
            "prose_chars": len(prose),
            "prose": None,
            "mode": self.mode,
            "surface": self.surface,
            "forced_tool_choice": forced_tool_choice,
        }
        self._release_held(keep_prose=False)
        if kind != "prose":
            self._write("insert", "responses", row)
            return
        if self.first_prose_round is None:
            self.first_prose_round = round_index
        if not self._prose_kept:
            # The first prose response: written now, with its text.
            self._prose_kept = True
            self._write("insert", "responses", {**row, "prose": None if self.ephemeral else prose})
            return
        self._held = {**row, "prose": None if self.ephemeral else prose}

    def _release_held(self, *, keep_prose: bool) -> None:
        held, self._held = self._held, None
        if held is not None:
            self._write("insert", "responses", held if keep_prose else {**held, "prose": None})

    def stop(self, reason: str) -> None:
        """Mark why the loop ended this turn. The first reason set is the one kept."""
        if self.forced_stop_reason is None:
            self.forced_stop_reason = reason

    def not_run(self, count: int) -> None:
        """Calls the model made that the loop never ran (ruling 2)."""
        self.not_run_calls += count

    def ran(self, names) -> None:  # noqa: ANN001
        for name in names:
            if name not in self.tools_used:
                self.tools_used.append(name)

    def call_fields(
        self,
        tool_name: str,
        *,
        success: bool,
        repair_log=(),  # noqa: ANN001
        raw_call: dict | None = None,
        result_summary: str | None = None,
    ) -> dict:
        """The v2 ``tool_calls`` columns for one executed-or-refused call.

        ``retry_index`` is how many calls to the same tool failed in a row
        just before this one, in this turn: 0 for a first attempt or one after
        a success. The repair fields only when the adapter changed the call;
        content columns never on an ephemeral turn.
        """
        retry_index = self._fail_streak.get(tool_name, 0)
        if success:
            self._fail_streak.pop(tool_name, None)
        else:
            self._fail_streak[tool_name] = retry_index + 1
        fields: dict = {
            "turn_id": self.turn_id,
            "round_index": self.round_index,
            "retry_index": retry_index,
        }
        if repair_log:
            fields["repair_kind"] = _fold_repair_kinds(repair_log)
            if raw_call is not None and not self.ephemeral:
                import json as _json
                try:
                    fields["raw_before_repair"] = _json.dumps(raw_call, default=str)
                except Exception:
                    pass
        if result_summary is not None and not self.ephemeral:
            fields["result_summary"] = result_summary
        return fields

    def end(self, exc: BaseException | None = None) -> None:
        """The ``turn_end`` seam, from ``run_loop``'s ``finally``. Once."""
        if self._ended:
            return
        self._ended = True
        if exc is not None:
            if isinstance(exc, (GeneratorExit, asyncio.CancelledError)):
                # A consumer that stops reading after the final answer has not
                # cut anything short (a prose-only response always ends the
                # turn); one that stops earlier has — the Stop button.
                if self.terminal_kind != "prose":
                    self.stop(_StopReason.CANCELLED)
            else:
                self.stop(_StopReason.ERROR)
        self._release_held(keep_prose=True)
        import json as _json
        ended_at = time.time()
        self._write("upsert", "turns", {
            **self._identity(),
            "ended_at": ended_at,
            "rounds": self.rounds,
            "total_prompt_tokens": self.prompt_tokens,
            "total_completion_tokens": self.completion_tokens,
            "models_used": _json.dumps(self.models_used),
            "tools_used": _json.dumps(self.tools_used),
            "not_run_calls": self.not_run_calls,
            "first_prose_round": self.first_prose_round,
            "terminal_kind": self.terminal_kind,
            "forced_stop_reason": self.forced_stop_reason,
        }, key="turn_id")
        self._stamp_outcome(ended_at)

    def _stamp_outcome(self, ended_at: float) -> None:
        """T-4: the daemon's outcome, when the loop (not the model) ended the turn.

        ``forced_stop`` or ``error_terminal`` from this turn's own stop reason
        (telemetry/outcomes.py has the split), at ``ended_at``, queued after the
        end upsert so it lands on the row. A model that chose to stop leaves
        the outcome to the user's next message. Never raises, like ``record()``:
        a telemetry failure is a WARNING, never the end of a turn.
        """
        if self._writer is None:
            return
        try:
            from prometheus.telemetry import outcomes

            outcome = outcomes.turn_end_outcome(self.forced_stop_reason, self.terminal_kind)
            if outcome is not None:
                outcomes.stamp_turn_end(self._writer, self.turn_id, outcome, ended_at)
        except Exception:
            log.warning("telemetry v2: turn-end outcome for %s failed", self.turn_id,
                        exc_info=True)


def _serving_model(context: "LoopContext") -> str:
    """The model to RECORD for the round in progress: the fallback's, if it served."""
    serving = _ROUND_SERVING.get()
    return serving[0] if serving is not None else context.model


def _route_is_local(context: "LoopContext") -> bool:
    """Does this run's model serve from the owner's own hardware (``providers/locality.py``)?

    The same question, asked the same way, as the one that shapes the system prompt for its route (hosted or
    not) at the start of the run. What only local routes get (engine/newest_first.py, the drift line) keys on it,
    so a cloud route is sent what it was sent before. Unknown is not local.
    """
    from prometheus.telemetry.cost import billing_host_of

    try:
        return not is_hosted_provider(
            context.route_provider or _provider_name_for_telemetry(context.provider),
            billing_host_of(context.provider),
        )
    except Exception:  # noqa: BLE001 - a question, never a reason to fail the round
        return False


def _serving_provider_name(context: "LoopContext") -> str:
    """The provider name to RECORD (it decides ``is_golden``) for the round in progress."""
    serving = _ROUND_SERVING.get()
    return serving[1] if serving is not None else _provider_name_for_telemetry(context.provider)


def _serving_route(context: "LoopContext") -> dict[str, str | None]:
    """The route serving this run, as a spawned worker should inherit it.

    The SESSION's route — what its conversation chose — not a single round's
    degrade: a worker is the conversation's helper, and the fallback is a
    one-round substitute the user never picked.
    """
    return {
        "key": context.route_key,
        "provider": context.route_provider
        or _provider_name_for_telemetry(context.provider) or None,
        "model": context.model,
        "backend": context.backend,
    }


def _context_window_for(context: "LoopContext") -> Callable[..., int] | None:
    """``(model, backend) -> window`` from this run's compactor, or None."""
    compactor = context.compactor
    if compactor is None or not hasattr(compactor, "limit_for"):
        return None

    def window_for(model: str, backend: str | None = None) -> int:
        return int(compactor.limit_for(model, backend=backend))  # type: ignore[attr-defined]

    return window_for


def _refresh_memory_section(
    prompt: str, boot: str | None, builder: Callable[[], str | None],
) -> str:
    """*prompt* with its "# Memory" section as MEMORY.md + USER.md read NOW.

    Exact substring, like the item W project swap: *boot* is the section the
    boot prompt was built with, so it is found verbatim or not at all. Files
    that have not changed give a byte-identical prompt, so a provider's cached
    prefix (Anthropic cache_control, llama.cpp's KV reuse) survives every run
    that wrote no memory. A write misses the cache once, on the next run: the
    price of the model seeing it.

    - The boot section is present: replaced by the current one, or dropped with
      its separator if the files are now empty.
    - There was none at boot and this is an assembled prompt (it carries the
      dynamic boundary): the current section goes first in the dynamic part,
      so memory that was empty at boot (a fresh install) appears without a
      restart. Not appended at the end: the OpenAI-compatible route appends a
      client's own system text there, and memory must not read as the client's.
    - Otherwise the prompt is a caller's own (``/benchmark`` on Telegram,
      Slack and Discord sends a fixed one-liner through the daemon's loop),
      which never carried memory: left alone.

    Fail-open: if the read raises, the run keeps the prompt it had.
    """
    try:
        current = builder() or ""
    except Exception:
        log.warning("memory_prompt_builder failed; this run keeps the boot memory section",
                    exc_info=True)
        return prompt
    if boot:
        if boot not in prompt:
            return prompt
        if current:
            return prompt.replace(boot, current, 1)
        with_sep = f"\n\n{boot}"
        return prompt.replace(with_sep if with_sep in prompt else boot, "", 1)
    dynamic_start = f"{SYSTEM_PROMPT_DYNAMIC_BOUNDARY}\n\n"
    if current and current not in prompt and dynamic_start in prompt:
        return prompt.replace(dynamic_start, f"{dynamic_start}{current}\n\n", 1)
    return prompt


async def run_loop(
    context: LoopContext,
    messages: list[ConversationMessage],
    *,
    mode: str = "agent",
    session_id: str | None = None,
    tool_choice: object | None = None,
    record_session_id: str | None = None,
    record_summary: dict | None = None,
    surface: str | None = None,
    coding_run_id: str | None = None,
) -> AsyncIterator[tuple[StreamEvent, UsageSnapshot | None]]:
    """Run the conversation loop until the model stops requesting tools.

    Yields (StreamEvent, UsageSnapshot | None) tuples. The loop exits when
    the assistant returns a response with no tool_uses, or after max_turns.

    Thin wrapper around :func:`_run_loop` whose only job is the
    file-mutation verifier's turn scope. ONE verifier instance is shared by
    every surface (telegram, CLI, cron, web/Beacon), so its state is keyed by
    a token minted here — one per invocation, because one ``run_loop`` call
    IS one turn. The ``finally`` is the point of the wrapper: ``_run_loop``
    has five ``return`` sites plus max_turns exhaustion plus cancellation
    (the Stop button closes the generator mid-iteration), and a turn that
    exits any of those ways without dropping its record would leak snapshots
    into the shared instance.

    It also resolves the turn's EPHEMERAL flag, for the same reason and with
    the same scope: one ``run_loop`` call is one turn on one session. This is
    deliberately NOT a ``LoopContext`` field. ``run_daemon`` builds the web
    ``LoopContext`` ONCE at startup and every Beacon/Bridge session shares that
    single instance — which is exactly why ``mode`` and ``session_id`` are
    per-call arguments here rather than context fields (see
    ``ws_server._run_agent``). A per-chat privacy flag parked on the shared
    context would leak across concurrent sessions: one ephemeral chat would
    silently suppress persistence for every other web session, or worse, an
    ordinary chat would inherit ``False`` and persist a turn the user had
    flagged. Resolving it HERE means both loop construction sites get it by
    construction, with nothing to remember to pass and nothing to cross-talk.

    And it scopes the turn's TELEMETRY V2 record (WP-X.54 T-3), for the same
    reason again: one ``turns`` row per call, its id minted here before
    anything can raise, its end written from the ``finally`` whatever the
    exit. ``surface`` names the front door the turn came through (beacon /
    telegram / slack / discord / rest / cli / coding_mode); the loop cannot
    infer it, so each surface passes it. ``coding_run_id`` is the coding run
    an episode belongs to (ruling 5). Both are DESCRIPTIVE: recorded, never
    read for behaviour.
    """
    # THE PER-RUN COPY. Everything below — and everything `_run_loop` does —
    # works on a context private to this turn, so the router swap, the
    # provider fallback, the identity-line rewrite and the pair stash cannot
    # reach the instance the daemon shares with every other session. One
    # `run_loop` call is one turn, and both loop construction sites go
    # through it, which is the same reason `mode`, `session_id` and
    # `ephemeral` are resolved here rather than parked on the context.
    #
    # Deliberately BEFORE the verifier lookup below: `fmv` and everything
    # after it must read the copy, or a later refactor that moves a read
    # above this line silently reintroduces the shared read.
    context = context.for_run()
    # PAUSE EVERYTHING (engine/pause.py): no turn starts while the agent is paused, whatever front door it came
    # through (the doors refuse first, with a reason; this is the backstop, and in a child process the only
    # check). Raised at the first ``__anext__``, right after the copy and before anything is recorded.
    _pause.check()
    # A duck-typed verifier without ``new_turn_key`` predates turn scoping;
    # it keeps its single accumulator and we never pass it a key it can't
    # accept. Capability is resolved ONCE here so the call sites below don't
    # each have to guess (and can't fall back silently mid-turn).
    fmv = getattr(context, "file_mutation_verifier", None)
    turn_key: str | None = None
    if fmv is not None and hasattr(fmv, "new_turn_key"):
        turn_key = fmv.new_turn_key(session_id or context.session_id)
    # The EFFECTIVE session id, same idiom as the verifier key above and the
    # router's override lookup below: the per-call argument wins, because on
    # the web path ``context.session_id`` belongs to the shared context and is
    # not this turn's session.
    ephemeral = is_session_ephemeral(session_id or context.session_id)
    # The same effective id, NAMED — because two telemetry writers used to read
    # ``context.session_id`` raw and recorded the literal "web" for every web
    # turn, which is the routing namespace daemon.py pins on the shared web
    # context, not this turn's conversation. tool_calls.session_id exists to
    # join back to lcm_messages; keyed on "web" that join matches nothing.
    #
    # DESCRIPTIVE READERS ONLY. Do NOT feed this to origin_from_session_id:
    # "web" is a load-bearing member of _USER_SESSION_LITERALS while "web:" is
    # NOT in _USER_SESSION_PREFIXES, so the real id classifies as SYSTEM where
    # the literal classifies as USER — and that classification decides whether
    # a human is treated as present to sanction the next tool call. Enforced by
    # tests/test_session_id_descriptive_only.py, not by this comment.
    effective_session_id = session_id or context.session_id
    # RECORD-ONLY (WP-X.21 T4). A caller whose run has no session of its own —
    # POST /api/chat, a subagent — names the one its telemetry rows are filed
    # under, so a per-session reader can find the run. It reaches the telemetry
    # writers and NOTHING else: not the permission origin (context.session_id,
    # untouched, so such a run stays 'system'), not the router's override
    # lookup, not the profile/workspace resolvers, checkpoints or the
    # compactor — making a run behave as that session is a separate decision.
    # A run with a session of its own records under it. An id flagged
    # ephemeral is dropped: the run itself is not ephemeral and still writes
    # its content columns, which must not sit beside that id.
    recorded_session_id = effective_session_id
    if not recorded_session_id and record_session_id and not is_session_ephemeral(record_session_id):
        recorded_session_id = record_session_id
    # FL-4: the divergence detector's task scope, minted here for exactly the
    # reasons the verifier's turn_key is (one shared instance, one run_loop
    # call = one task) — and HERE rather than in ``AgentLoop.run_async``,
    # because run_async is only one of five callers. Wiring it there would
    # have left web/Beacon, the gym runner, the coding session and both CLI
    # paths untracked: CROSS-CUTTING §2, the two-loop defect, rebuilt.
    # ``start_task`` is what ``current_task_id`` was always missing — without
    # it every checkpoint and every evaluation returned at its first guard.
    #
    # WP-X.54 T-3: the same id is the TURN id, so it is now minted on every
    # run, not only when the detector is on (audit Q2). An ephemeral turn's id
    # carries no session: it is stamped on tool_calls rows that are
    # deliberately session-less there.
    from prometheus.coordinator.divergence import DivergenceDetector

    turn_id = DivergenceDetector.new_task_id(None if ephemeral else effective_session_id)
    div = getattr(context, "divergence_detector", None)
    div_task_id: str | None = None
    if div is not None and getattr(div, "enabled", False):
        try:
            div_task_id = turn_id
            div.start_task(div_task_id, _goal_message_from(messages))
        except Exception:
            # Fail-open: divergence is observational. It must never be able
            # to break a turn.
            log.debug("DivergenceDetector.start_task raised", exc_info=True)
            div_task_id = None
    # Item W: the per-run (cwd, roots) pair lives in a ContextVar; _run_loop
    # sets it once it has resolved the session's workspace. Reset here on
    # every exit path, or the previous run's paths would outlive it in this
    # task (a stale workspace applied to the next turn is the exact
    # cross-talk this must never allow).
    _paths_token = _RUN_PATHS.set(None)
    _serving_token = _ROUND_SERVING.set(None)
    _offered_token = _ROUND_OFFERED.set(None)
    _catalog_token = _RUN_CATALOG.set(None)
    # The profile this run is held to; _run_loop sets it once the profile is resolved (None until then,
    # and for a nested subagent run, whose registry the spawner already cut to its parent's profile).
    from prometheus.config.profiles import RUN_PROFILE as _RUN_PROFILE
    _profile_token = _RUN_PROFILE.set(None)
    from prometheus.memory.session_kind import is_bot_session as _is_bot_sid

    # B-2: preserve a bot session id on RUN_SESSION even during ephemeral turns
    # so every tool and SecurityGate remains bot-confined throughout the turn.
    _bot_sid = (
        session_id if _is_bot_sid(session_id)
        else (recorded_session_id if _is_bot_sid(recorded_session_id) else None)
    )
    _session_token = _RUN_SESSION.set(
        _bot_sid if (ephemeral and _bot_sid) else (None if ephemeral else recorded_session_id)
    )
    # Delegation chain (blackboard protocol §10): publish who acts and who
    # granted, ONLY when the context carries them (the surface sets them
    # only when blackboard.delegation_chain.enabled is true). None otherwise
    # — the telemetry rows carry NULL exactly as before. Reset in the same
    # finally as RUN_SESSION, on every exit path.
    from prometheus.engine.tool_context import RUN_ACTING as _RUN_ACTING, RUN_DELEGATED as _RUN_DELEGATED
    _acting_token = _RUN_ACTING.set(context.acting_agent)
    _delegated_token = _RUN_DELEGATED.set(context.delegated_by)
    # Gateway trust: a turn a group member asked for teaches nothing (training pairs read it; tools get it below).
    from prometheus.engine.tool_context import TURN_TRUST as _TURN_TRUST, turn_trust_of as _turn_trust_of
    _turn_trust_token = _TURN_TRUST.set(_turn_trust_of(messages))
    # Telemetry v2 (WP-X.54 T-3). No telemetry, no record and no writer: with
    # telemetry off nothing reaches the v2 tables.
    turn_record: _TurnRecord | None = None
    if context.telemetry is not None:
        _v2_writer = None
        _capture = getattr(context.telemetry, "v2_capture_writer", None)
        if callable(_capture):
            try:
                _v2_writer = _capture()
            except Exception:
                log.warning("telemetry v2 writer unavailable; recording nothing", exc_info=True)
        turn_record = _TurnRecord(
            turn_id=turn_id,
            session_id=None if ephemeral else recorded_session_id,
            surface=surface,
            mode=mode,
            coding_run_id=coding_run_id,
            ephemeral=ephemeral,
            writer=_v2_writer,
        )
    _turn_token = _RUN_TURN.set(turn_record)
    _orch_outer = getattr(context, "orchestration_pipeline", None)
    _orch_run_key: str | None = None
    if _orch_outer is not None and getattr(_orch_outer, "enabled", False) and hasattr(_orch_outer, "new_run_key"):
        _orch_run_key = _orch_outer.new_run_key()
    _orch_key_token = _RUN_ORCH_KEY.set(_orch_run_key)
    # Pillars shadow seam, live switch (pillars/live.py): a ShadowSlot is
    # resolved HERE, once, to the seam that is current as the turn starts, and
    # that seam (or None) replaces the slot on this run's own copy. Every seam
    # read below sees a plain seam or None, so a turn finishes as it started
    # whatever the owner switches meanwhile, and a slot holding nothing is
    # exactly shadow_seam=None. Duck-typed: nothing is imported for it.
    _shadow_lease = None
    _shadow_slot = getattr(context, "shadow_seam", None)
    if _shadow_slot is not None and callable(getattr(_shadow_slot, "lease", None)):
        try:
            _shadow_lease = _shadow_slot.lease()
            context.shadow_seam = _shadow_lease.seam
        except Exception:  # noqa: BLE001 - a shadow bug must never touch the turn
            log.warning("pillars.shadow: could not lease the seam; this turn runs without it", exc_info=True)
            _shadow_lease = None
            context.shadow_seam = None
    # Pillars shadow seam: per-turn fact accumulator (ContextVar). Off => one
    # falsy check, no import, nothing else on the hot path.
    _shadow_seam_outer = getattr(context, "shadow_seam", None)
    _shadow_calls_token = None
    if _shadow_seam_outer is not None:
        try:
            from prometheus.pillars import shadow as _shadow

            _start_msg = messages[0] if messages else None
            _shadow_trigger = str(getattr(_start_msg, "provenance", "user") or "user")
            _shadow_goal_empty = (
                False if ephemeral else (not bool(_human_message_from(messages).strip()))
            )
            _shadow_calls_token = _shadow.begin_turn(
                True, trigger=_shadow_trigger, goal_empty=_shadow_goal_empty
            )
        except Exception:  # noqa: BLE001 - a shadow bug must never touch the turn
            log.debug("pillars.shadow: could not open per-turn state", exc_info=True)
            _shadow_calls_token = None
    # the gate reads the run's messages to warn when an upload it asks about came from content the agent read
    from prometheus.permissions.exfiltration import RUN_MESSAGES as _RUN_MESSAGES_VAR
    _messages_token = _RUN_MESSAGES_VAR.set(messages)
    _turn_exit: BaseException | None = None
    try:
        async for item in _run_loop(
            context,
            messages,
            mode=mode,
            session_id=session_id,
            tool_choice=tool_choice,
            fmv_turn_key=turn_key,
            ephemeral=ephemeral,
            div_task_id=div_task_id,
            effective_session_id=effective_session_id,
            recorded_session_id=recorded_session_id,
            record_session_id=record_session_id,
            record_summary=record_summary,
            turn_record=turn_record,
        ):
            yield item
    except BaseException as exc:
        # Kept only to say how the turn ended (the turn_end write below).
        _turn_exit = exc
        raise
    finally:
        if turn_record is not None:
            # The turn_end seam: one upsert, whatever the exit (audit Q4: every
            # exit but SIGKILL or a restart reaches this). Queued, never awaited.
            try:
                turn_record.end(_turn_exit)
            except Exception:
                log.warning("telemetry v2: turn end not recorded", exc_info=True)
        _RUN_TURN.reset(_turn_token)
        _RUN_ORCH_KEY.reset(_orch_key_token)
        if _orch_run_key is not None and _orch_outer is not None:
            try:
                _orch_outer.end_run(_orch_run_key)
            except Exception:  # noqa: BLE001 - teardown cleanup must not mask exit
                log.debug("orchestration end_run failed", exc_info=True)
        if _shadow_calls_token is not None:
            from prometheus.pillars import shadow as _shadow_reset

            _shadow_reset.reset_turn(_shadow_calls_token)
        if _shadow_lease is not None:
            try:
                _shadow_lease.release()
            except Exception:  # noqa: BLE001 - a shadow bug must never touch the turn
                log.warning("pillars.shadow: could not release the seam lease", exc_info=True)
        _RUN_MESSAGES_VAR.reset(_messages_token)
        _RUN_PATHS.reset(_paths_token)
        _ROUND_SERVING.reset(_serving_token)
        _ROUND_OFFERED.reset(_offered_token)
        _RUN_CATALOG.reset(_catalog_token)
        _RUN_PROFILE.reset(_profile_token)
        _RUN_SESSION.reset(_session_token)
        _RUN_ACTING.reset(_acting_token)
        _RUN_DELEGATED.reset(_delegated_token)
        _TURN_TRUST.reset(_turn_trust_token)
        if turn_key is not None:
            try:
                fmv.discard_turn(turn_key=turn_key)
            except Exception:
                log.debug(
                    "FileMutationVerifier.discard_turn raised", exc_info=True,
                )
        if div_task_id is not None:
            # Same reason the verifier drains in a ``finally``: _run_loop has
            # five return sites plus max_turns exhaustion plus cancellation,
            # and a task that exits any of those without dropping its record
            # leaks state into the shared detector.
            try:
                div.end_task(div_task_id)
            except Exception:
                log.debug("DivergenceDetector.end_task raised", exc_info=True)


def _goal_message_from(messages: list[ConversationMessage]) -> str:
    """The task goal: the most recent user text in the turn's history.

    Same reverse-scan idiom ``AgentLoop.run_async`` uses to recover
    ``user_message`` from a supplied history. Empty string when there is no
    user turn (a cron/eval kickoff with a system prompt only), which
    ``GoalTracker.set_goal`` handles — it yields an empty objective set and
    an alignment score that never accuses.
    """
    for msg in reversed(messages):
        if getattr(msg, "role", None) == "user":
            return msg.text or ""
    return ""


def _human_message_from(messages: list[ConversationMessage]) -> str:
    """The most recent text a PERSON sent — for labels a person will read.

    ``_goal_message_from`` takes any user-role message, which includes the
    turns the loop injects on the user side (the file-mutation verifier's
    report, a task result). A checkpoint labelled "[FILE MUTATION VERIFIER]
    Files touched this turn…" was the live shape on 2026-09-01: it named the
    previous turn's machinery instead of the message the checkpoint sits
    before. Provenance "user" is the human; absence of the field is legacy
    and counts as human.
    """
    for msg in reversed(messages):
        if getattr(msg, "role", None) != "user":
            continue
        if getattr(msg, "provenance", "user") != "user":
            continue
        return msg.text or ""
    return ""


async def _on_stream_error(
    stream: AsyncIterator, on_error: Callable[[], None],
) -> AsyncIterator:
    """Pass ``stream`` through unchanged; call ``on_error`` before an
    ``Exception`` raised BY the stream propagates (telemetry v2's
    provider-error row, WP-X.54 T-3).

    Only the stream's own failures: an exception raised in the consumer's
    loop body never enters here, and cancellation and generator close are
    BaseExceptions, so a Stop is never recorded as a provider error.
    ``on_error`` failing changes nothing about what propagates.
    """
    try:
        async for event in stream:
            yield event
    except _pause.Paused:
        raise  # a pause is not the provider's failure
    except Exception:
        try:
            on_error()
        except Exception:
            log.debug("telemetry v2: provider-error row not recorded", exc_info=True)
        raise


@dataclass(frozen=True)
class _ContextOverflowEvent:
    """The provider refused the round's prompt as over its window (#704)."""

    info: dict


async def _smaller_reply_if_refused(
    start: Callable[[], AsyncIterator], ask_for_less: Callable[[], bool],
) -> AsyncIterator:
    """Stream a round; when the server refuses its request (400), try once with less reply room.

    A server can refuse a prompt and ``max_tokens`` that together pass its window
    (vLLM 0.11 does). ``fit_to_window`` allows for an estimate that reads low, but
    a prompt can still be denser than it allows, and asking for the higher cap
    must not lose a turn that the old one served. *ask_for_less* answers whether
    this round asked for more than that, and makes the next request ask for less.
    """
    emitted = False
    try:
        async for event in start():
            emitted = True
            yield event
        return
    except Exception as exc:
        from prometheus.api.turn_errors import classify_turn_error

        if emitted or classify_turn_error(exc).get("status") != 400 or not ask_for_less():
            raise
        log.warning("the server refused a request with the higher output cap; asking for less")
    async for event in start():
        yield event


async def _overflow_guard(stream: AsyncIterator) -> AsyncIterator:
    """Pass a round's stream through; turn an over-window refusal into an event.

    Inside ``_on_stream_error`` on purpose: the provider-error row and stop
    reason are for failures the turn cannot answer, and this one it can — the
    loop ends the turn with the #356-style explanation instead of raising. Any
    other failure propagates unchanged.
    """
    try:
        async for event in stream:
            yield event
    except Exception as exc:
        from prometheus.api.turn_errors import KIND_CONTEXT_OVERFLOW, classify_turn_error

        info = classify_turn_error(exc)
        if info.get("kind") != KIND_CONTEXT_OVERFLOW:
            raise
        yield _ContextOverflowEvent(info=info)


async def _note_on_window(context: LoopContext, *, session_id: str, sent: Callable[[], int], read: int) -> str:
    """What the person should know about the window of their own server that just answered; "" for nothing.

    The window is said once per chat; an answer LM Studio gave without reading the whole chat always says so. Without
    a compactor nothing here knows the window or the size of what was sent.
    """
    from prometheus.providers.loaded_window import left_out_text, read_too_little, small_window_text, would_fit

    compactor: Any = context.compactor
    after_reply = getattr(compactor, "server_after_reply", None)
    if not callable(after_reply):
        return ""
    try:
        size, usual = sent(), compactor.usual_share(session_id)
        cut = read_too_little(_provider_name_for_telemetry(context.provider), read, size, usual)
        server = await after_reply(context.model, context.backend, again=cut)
        if server is None:
            return ""
        cut = cut and not would_fit(server.n_ctx, size, usual)
        if not cut and size:
            compactor.note_share(session_id, read / size)
        left_out = left_out_text(read, int(size * max(1.0, usual))) if cut else ""
        note = small_window_text(server.provider, server.n_ctx)
        if note and compactor.first_time_said(session_id, server.name, server.n_ctx):
            return f"{note} {left_out}".strip()
        return left_out
    except Exception:  # noqa: BLE001 - a note is never worth a turn
        log.debug("the server's window could not be looked at", exc_info=True)
        return ""


def _too_long_for_a_small_window(context: LoopContext, window: object, needed: object) -> str:
    """The end of a turn that cannot fit because the server was given too little room; "" when the chat is what's long.

    /reset does not help there: Prometheus's own instructions fill most of such a window.
    """
    from prometheus.providers.backends import ENGINE_NAMES
    from prometheus.providers.loaded_window import small_window_text

    provider = _provider_name_for_telemetry(context.provider)
    if provider not in ENGINE_NAMES or not isinstance(window, int):
        return ""
    text = small_window_text(provider, window)
    if not text:
        return ""
    size = f" (about {needed:,} tokens)" if isinstance(needed, int) else ""
    return (f"This chat is too long{size} for the room the model has, so nothing was answered. {text} "
            "Until then, /reset may make room for a short chat.")


def _context_overflow_text(model: str, info: dict) -> str:
    needed, window = info.get("tokens_needed"), info.get("window")
    size = ""
    if isinstance(needed, int) and isinstance(window, int):
        size = (f" — ~{needed:,} tokens against its {window:,}-token window "
                f"(over by ~{needed - window:,})")
    return (
        f"This conversation is too long for {model}{size}, and the backend refused it. "
        f"Nothing more was sent. Older turns need compacting: /reset clears this "
        f"session's context, or continue in a new session. Retrying unchanged will "
        f"fail the same way."
    )


async def _run_loop(
    context: LoopContext,
    messages: list[ConversationMessage],
    *,
    mode: str = "agent",
    session_id: str | None = None,
    tool_choice: object | None = None,
    fmv_turn_key: str | None = None,
    ephemeral: bool = False,
    div_task_id: str | None = None,
    effective_session_id: str | None = None,
    recorded_session_id: str | None = None,
    record_session_id: str | None = None,
    record_summary: dict | None = None,
    turn_record: "_TurnRecord | None" = None,
) -> AsyncIterator[tuple[StreamEvent, UsageSnapshot | None]]:
    """The loop body. See :func:`run_loop` — call that, not this.

    ``ephemeral`` is resolved by :func:`run_loop` for the turn's session and
    threaded down to the tool-execution path, where it nulls the content
    columns on ``telemetry.tool_calls`` and skips repair-pair capture.

    ``div_task_id`` scopes every divergence call below to THIS task; None
    when the detector is absent or disabled.

    ``recorded_session_id`` is the id the TELEMETRY rows are filed under: the
    turn's own session, or the record-only one :func:`run_loop` resolved for
    a run with none. Behaviour — resolvers, checkpoints, the compactor — keeps
    reading ``effective_session_id``. ``record_session_id`` is the caller's record-only id as passed (an
    ephemeral one included), read for one thing: whether the run is HELD to a profile. ``record_summary`` adds keys to this
    run's tool_advertisement row (a subagent names its parent there).

    ``turn_record`` is the turn's telemetry v2 record (None without
    telemetry). Every exit below that the LOOP chooses calls its ``stop``
    with the reason before returning or raising; a plain return is the model
    choosing to stop.
    """
    rec_sid = recorded_session_id or effective_session_id
    # Scopes every verifier call below to THIS turn. Empty for a duck-typed
    # verifier that predates turn scoping (see run_loop).
    _fmv_kw: dict[str, str] = {} if fmv_turn_key is None else {"turn_key": fmv_turn_key}
    # Sprint B / Piece 2 + force-search: resolve the per-call tool directive. `tool_choice`
    # (auto|none|required|{"tool":X}) is the lever; `mode` is sugar (agent->auto, chat->none).
    # An explicit tool_choice wins, else `mode` resolves; unknown/None -> auto, so an
    # unrecognized value can never silently drop tools (the byte-identical default). "none"
    # empties the schema AND sets suppress_tools (provider drops the grammar); auto/required/
    # {tool} offer the full schema and let the provider's grammar SELECTION do the constraining.
    from prometheus.api.tool_choice import NONE as _TC_NONE, resolve_mode_to_tool_choice
    effective_tool_choice = tool_choice if tool_choice is not None else resolve_mode_to_tool_choice(mode)
    tools_enabled = effective_tool_choice != _TC_NONE
    # FIRST-ROUND FORCING (post-IGNITION follow-up 1): a forced directive
    # (required / {tool:X}) binds ONLY the first substantive model call of the
    # turn, then relaxes to auto — so a forced turn makes its forced call, sees
    # the result, and can conclude in prose instead of burning rounds to the
    # iteration cap (the live proof's every-round-forcing finding). "none" and
    # "auto" are turn-wide as before (byte-identical dormant path). An
    # empty-response retry round does NOT consume the force — the force is
    # spent by the first round that yields text or a tool call.
    _force_directive = (
        effective_tool_choice
        if effective_tool_choice == "required" or isinstance(effective_tool_choice, dict)
        else None
    )
    _force_spent = False

    # T6, model routing (hook contract, Appendix A) — a default hook in its own
    # stage module, called from exactly where its code sat: after the tool-choice
    # directive, before the tool advertisement, which must describe the routed
    # model (#462). A plain call: no await, no payload, no registry lookup.
    route_turn(context, messages, session_id=session_id)

    # Tool advertisement (feat/deferred-tools-tier-aware). Resolved ONCE here,
    # before the round loop, and tool_schema is never reassigned below — the
    # advertised catalog is frozen for the run. Changing it mid-run is the
    # #120 prefix-mutation bug class (it invalidates the provider's cached
    # prompt prefix from the tools block onward, i.e. everything).
    #
    # DELIBERATELY AFTER the ModelRouter block (#462). The deferral decision and
    # the profile filter both read ``context.adapter`` and ``context.model``,
    # and the routing stage REASSIGNS both when a session routes to a named
    # backend. Resolving the advertisement BEFORE routing described a model that
    # was not the one about to be called: a session whose override sent it to
    # the local GGUF inherited the cloud model's "deferral disabled" decision
    # and shipped all 55 schemas into a 32,768-token window — a 34,020-token
    # request that 400'd before any inference, on a two-message turn with no
    # history to compact. The 40 withheld schemas were the whole overflow.
    # Routing first, then advertising, means the catalog describes the model
    # actually called. Still before the round loop, so the freeze holds.
    #
    # This call site previously used active_schemas() with no arguments, which
    # could not see the adapter — so tier-aware ("auto") resolution was
    # structurally impossible and every registered tool shipped every round
    # (measured: 49 schemas, ~9.6k tokens, 60.7% of round 0 on the EMBERFALL
    # baseline, of which 3 tools were used).
    # The decision itself is resolve_run_advertisement (beside _catalog_for): ONE function, so what a run is
    # offered and what GET /api/sessions/{id}/toolsets reports (tools/toolsets.py) cannot drift apart. Its two
    # per-run side effects stay here: the profile the call path enforces, and the stub catalog's state.
    _adv = resolve_run_advertisement(
        context, tools_enabled=tools_enabled,
        effective_session_id=effective_session_id, record_session_id=record_session_id,
    )
    tool_schema: list[dict] = _adv.schemas
    deferred_tools_active = _adv.deferred
    deferred_source = _adv.source
    active_profile = _adv.profile
    _hold = _adv.held
    if active_profile is not None:
        # What the run advertises and what it may CALL follow the same profile (see resolve_run_advertisement).
        from prometheus.config.profiles import RUN_PROFILE

        RUN_PROFILE.set(active_profile)  # type: ignore[arg-type]
    _catalog_mode = _adv.catalog_mode
    if _adv.undescribed is not None:
        _RUN_CATALOG.set(_CatalogState(_adv.undescribed))

    # A/B measurability: one row per run stating what was advertised and why,
    # so deferred-vs-full comparisons come straight out of the DB instead of
    # being reconstructed from token counts.
    if context.telemetry is not None and tools_enabled:
        try:
            _registered_total = (
                len(context.tool_registry.list_tools())
                if context.tool_registry is not None
                and hasattr(context.tool_registry, "list_tools")
                else None
            )
            context.telemetry.record_run(
                subsystem="agent_loop",
                operation="tool_advertisement",
                outcome="success",
                # effective_session_id, NOT context.session_id (#458). The row
                # describes THIS turn, which runs under effective_session_id; on
                # the web path context.session_id is the shared routing
                # namespace ("web"), not this conversation. A row filed under
                # the wrong key is indistinguishable from one never written —
                # querying subsystem_runs for the failed turn returned the
                # failure and no advertisement row, reading as "never recorded"
                # when it had been, one key over. Every other telemetry writer
                # in this function uses effective_session_id; this was the one
                # that did not. DESCRIPTIVE READER ONLY (see the definition
                # above): never feed effective_session_id to origin_from_session_id.
                session_id=rec_sid,
                model=getattr(context, "model", None),
                summary={
                    # First, so the standard keys below always win.
                    **(record_summary or {}),
                    "deferred_active": deferred_tools_active,
                    "source": deferred_source,
                    "advertised": len(tool_schema),
                    # How many of those went as stubs (local_catalog "stubs"); 0 = all full.
                    "stubs": len(_RUN_CATALOG.get().undescribed) if _RUN_CATALOG.get() is not None else 0,
                    "catalog": _catalog_mode if deferred_tools_active else "full",
                    "registered_total": _registered_total,
                    "profile": getattr(active_profile, "name", None),
                },
            )
        except Exception:
            log.debug("tool_advertisement telemetry write failed", exc_info=True)


    # Sprint 3: format tools + system prompt for the target model
    active_system_prompt = context.system_prompt
    if _hold is not None and not getattr(_hold, "bot_owned", False):
        # A run the operator HOLDS to a profile is not the owner's: it gets the profile's own bootstrap files (and the
        # connecting client's instructions, on the OpenAI-compatible route), never the owner's prompt. That prompt is built once
        # at boot for the owner: persona, instructions, the machine and network summary, memory, project files.
        from prometheus.context.prompt_assembler import held_system_prompt
        from prometheus.context.system_prompt import CLIENT_SYSTEM_HEADER

        active_system_prompt = held_system_prompt(
            _hold,  # type: ignore[arg-type]
            f"{CLIENT_SYSTEM_HEADER}\n{context.client_instructions.strip()}" if context.client_instructions.strip() else "",
        )

    # Item W: resolve this session's workspace once per run (frozen for the
    # run like the tool catalog; a /workspace change lands on the NEXT run).
    session_workspace: Path | None = None
    if context.workspace_resolver is not None and effective_session_id:
        try:
            _ws = context.workspace_resolver(effective_session_id)
            if _ws:
                session_workspace = Path(str(_ws)).expanduser().resolve()
        except Exception:
            log.warning("workspace_resolver failed for session=%s; using the daemon cwd",
                        effective_session_id, exc_info=True)
    run_cwd: Path = session_workspace or context.cwd
    run_workspace_roots: tuple[Path, ...] | None = (session_workspace,) if session_workspace else None
    _RUN_PATHS.set((run_cwd, run_workspace_roots))
    if session_workspace is not None and _hold is None:
        # The Environment section's "- Working directory:" line was written at
        # boot with the DAEMON's cwd (under launchd: "/"). Item W moves the
        # run's cwd to the session workspace; the line must follow, or the
        # prompt states a working directory the tools do not run in — the same
        # stale-statement defect the "- Model:" rewrite exists to close.
        active_system_prompt = rewrite_working_directory(active_system_prompt, session_workspace)
    if session_workspace is not None and context.project_prompt_builder is not None and _hold is None:
        # Swap the boot-time project section for the workspace's own. Exact
        # substring: both texts come from the same builder, so no parsing.
        try:
            session_section = context.project_prompt_builder(str(session_workspace))
        except Exception:
            log.warning("project_prompt_builder failed for %s", session_workspace, exc_info=True)
            session_section = None
        header = f"# Workspace\n\nThis conversation's working directory is `{session_workspace}`."
        replacement = "\n\n".join(x for x in (header, session_section) if x)
        swapped = bool(context.boot_project_prompt) and context.boot_project_prompt in active_system_prompt
        if swapped:
            active_system_prompt = active_system_prompt.replace(context.boot_project_prompt, replacement, 1)
        else:
            active_system_prompt = f"{active_system_prompt}\n\n{replacement}"
        # Observable, not inferred: which directory's instructions this run
        # carries, and whether they REPLACED the boot section or were appended.
        log.info(
            "Session workspace for %s: cwd=%s, project instructions %s (%d chars, %s the boot section)",
            effective_session_id, session_workspace,
            "loaded" if session_section else "none found",
            len(session_section or ""), "replacing" if swapped else "appended after",
        )
    from prometheus.engine.tool_context import (
        active_bot_memory_scope as _active_bot_memory_scope,
        bot_can_read_main_memory as _bot_can_read_main_memory,
        is_bot_run_context as _is_bot_run_context,
    )
    from prometheus.memory.session_kind import (
        bot_id_from_session as _bot_id_from_session,
        is_bot_session as _is_bot_session,
    )

    _in_bot_run = (
        _is_bot_run_context()
        or _is_bot_session(session_id)
        or _is_bot_session(effective_session_id)
    )
    _malformed_bot_session = (
        (_is_bot_session(session_id) and _bot_id_from_session(session_id) is None)
        or (_is_bot_session(effective_session_id) and _bot_id_from_session(effective_session_id) is None)
    )
    if _in_bot_run:
        # B-2 / B-3: in a bot run, the system prompt's memory section is ALWAYS
        # the bot's own namespace (or empty for an unscoped/malformed/unreadable bot) —
        # NEVER the owner's MEMORY.md / USER.md, even when memory_prompt_builder is None
        # or the bot's own memory file is corrupt/unreadable (never fail open to boot memory).
        def _bot_memory_builder() -> str:
            if (_hold is not None and not getattr(_hold, "bot_owned", False)) or _malformed_bot_session:
                return ""
            scope = _active_bot_memory_scope()
            if scope is None:
                return ""
            try:
                from prometheus.context.prompt_assembler import memory_section
                from prometheus.memory.hermes_memory_tool import format_memory_files_for_prompt

                body = format_memory_files_for_prompt(
                    scope.memory_md,
                    scope.user_md,
                    confined_dir=scope.memory_dir,
                )
                return memory_section(body) or ""
            except Exception:
                log.warning(
                    "bot memory_prompt_builder failed for bot %r — failing closed with empty memory section",
                    scope.bot_id,
                    exc_info=True,
                )
                return ""

        _bot_mem = _bot_memory_builder()
        if context.boot_memory_prompt and context.boot_memory_prompt in active_system_prompt:
            active_system_prompt = _refresh_memory_section(
                active_system_prompt, context.boot_memory_prompt, lambda: _bot_mem,
            )
        else:
            # Defense-in-depth when boot_memory_prompt was not supplied: strip any inline
            # owner ``# Memory`` block before optionally inserting the bot's own section.
            import re as _re

            active_system_prompt = _re.sub(
                r"(?:\n\n)?# Memory\n.*?(?=\n\n# |\n\n"
                + _re.escape(SYSTEM_PROMPT_DYNAMIC_BOUNDARY)
                + r"|\Z)",
                "",
                active_system_prompt,
                count=1,
                flags=_re.DOTALL,
            )
            if _bot_mem:
                active_system_prompt = _refresh_memory_section(
                    active_system_prompt, None, lambda: _bot_mem,
                )
    elif context.memory_prompt_builder is not None and _hold is None:
        active_system_prompt = _refresh_memory_section(
            active_system_prompt, context.boot_memory_prompt, context.memory_prompt_builder,
        )
    # A hosted model gets this machine's layout only on demand (the anatomy
    # tool) unless the owner asked otherwise, and paths without the account
    # name (~/…). A local route is sent the prompt unchanged.
    from prometheus.telemetry.cost import billing_host_of

    # Kept as it is here: a run that moves to another model (the model
    # fallback, below) shapes it again for that model's route.
    unshaped_system_prompt = active_system_prompt
    active_system_prompt = prompt_for_route(
        active_system_prompt,
        hosted=is_hosted_provider(
            context.route_provider or _provider_name_for_telemetry(context.provider),
            billing_host_of(context.provider)),
        include_infrastructure=context.infrastructure_in_hosted_prompt,
    )
    # The base prompt for THIS run — workspace-swapped when the session has
    # one. The adapter's format_request (below, and again on model fallback
    # and malformed-call retries) must start from this, not from
    # context.system_prompt, or the swap is silently undone before the first
    # request: that was the production shape on 2026-09-01 — the log said
    # "replacing the boot section", the model saw the boot section.
    run_system_prompt = active_system_prompt

    # Item 4: checkpoint the workspace BEFORE any tool of this turn runs.
    # Blocking I/O (walk + hash) off the event loop. A refusal or failure is
    # logged at ERROR and the turn proceeds — the checkpoint list then shows
    # the gap, which is the honest state; a turn must never fail because its
    # undo could not be written.
    if session_workspace is not None and context.checkpoint_store is not None:
        _label = _human_message_from(messages)[:80]
        try:
            _cp = await asyncio.to_thread(
                context.checkpoint_store.create, effective_session_id or "", session_workspace, _label,
            )
            log.info("Checkpoint %s for %s: %d files, %d bytes, %d skipped (%s)",
                     _cp.id, effective_session_id, _cp.files, _cp.bytes, _cp.skipped, session_workspace)
        except Exception as exc:
            log.error("Checkpoint NOT written for %s at %s: %s — this turn's writes have no undo",
                      effective_session_id, session_workspace, exc)
    active_tools = tool_schema
    if context.adapter is not None and hasattr(context.adapter, "format_request"):
        active_system_prompt, active_tools = context.adapter.format_request(
            run_system_prompt, tool_schema
        )

    # PASSIVE RECALL (MEMORY-3 follow-up): surface stored facts relevant to
    # the latest user message as a request-only system-prompt section for
    # this run. Same never-persisted channel as steers and the empty-retry
    # nudge — recalled facts committed to durable history would be
    # re-extracted on the next memory cycle (a feedback loop). Fail-open:
    # a recall error must never block the turn.
    _recall_allowed = (not _in_bot_run) or (not _malformed_bot_session and _bot_can_read_main_memory())
    if context.memory_recall is not None and _hold is None and _recall_allowed:
        _latest_user_text = next(
            (m.text for m in reversed(messages) if m.role == "user" and m.text),
            None,
        )
        if _latest_user_text:
            try:
                _arecall = getattr(context.memory_recall, "arecall", None)
                _recall_block = (await _arecall(_latest_user_text) if callable(_arecall)
                                 else context.memory_recall.recall(_latest_user_text))
            except Exception:
                _recall_block = ""
                log.warning(
                    "MemoryRecall raised — continuing without recall",
                    exc_info=True,
                )
            if _recall_block:
                active_system_prompt = (
                    f"{active_system_prompt}\n\n{_recall_block}"
                )

    circuit_breaker = _CircuitBreaker(max_identical=3, max_any=5)
    # Per-turn repeat guard. The circuit breaker above trips at max_identical
    # consecutive errors, but only AFTER each one runs to its full timeout — so
    # a doomed command (an unbounded ``find`` that always hits the 300s tool
    # timeout) burns minutes per strike and the turn looks frozen. This map
    # counts how many times each exact (name, input) signature has failed this
    # turn; once it reaches _REPEAT_FAIL_LIMIT the call is refused WITHOUT
    # executing, so further identical retries cost ~0s. A success clears it.
    failed_call_signatures: dict[str, int] = {}
    _REPEAT_FAIL_LIMIT = 2
    # LONGHAUL-1 progress-aware repeat detector. Complements the guard above
    # rather than replacing it: that one counts FAILURES and clears on success,
    # so a call that keeps SUCCEEDING with identical output slips past it and
    # burns the flat iteration cap instead. Per-turn, same as everything else
    # here -- see the reset-scope note on tool_iteration.
    repeat_detector = _ProgressRepeatDetector()
    # LONGHAUL-2: consecutive divergence evaluations whose repetition floor
    # fired. The halt requires _DIVERGENCE_HALT_AFTER in a ROW — live
    # calibration showed healthy turns blip the floor for exactly one
    # evaluation; only the stuck shape sustains it.
    consecutive_divergence_repetition = 0
    # SAY WHEN IT DRIFTS: consecutive evaluations that said "diverged", for any reason (the repetition floor or
    # not), and whether this turn has already said so. Local routes only; it stops nothing.
    consecutive_diverged = 0
    drift_noticed = False
    tool_iteration = 0
    # Empty-response guard: at most one model-call retry per run_loop on a
    # genuinely empty assistant reply (no text, no tool calls) before surfacing.
    # The retry's nudge rides ONLY the per-call request (per_call_system_prompt,
    # the /steer channel) — never appended to messages, so it can't leak into
    # session history.
    empty_retried = False
    pending_empty_nudge = False
    empty_was_cut = False  # the output limit ended that empty reply
    # Calls the output limit cut, which never ran. What nothing makes good by the
    # end of the turn is told to the person: the model was told, and may still
    # say it is done (engine/cut_calls.py).
    from prometheus.engine.cut_calls import CutCalls, call_target

    cut_calls = CutCalls()

    # What the person should know about their server's window (_note_on_window).
    window_note = ""

    def _ending(text: str) -> ConversationMessage:
        """The message that ends the turn for another reason: it says what was cut, too."""
        # Not twice: a turn can end because of that very window.
        said = not window_note or window_note.split(". ")[0] in text
        return _make_assistant_msg(text + ("" if said else f"\n\n⚠ {window_note}") + cut_calls.notice())

    # The server refused a request that asked for the higher cap: the rest of the
    # run asks for what it always asked for (_smaller_reply_if_refused).
    reply_room_refused = False
    # What this run knows of the chat's pictures: who refused them, and which the person was told about.
    pictures = Pictures()
    # Degenerate-output guard (#772): a dropped round is retried ONCE; a second
    # consecutive drop ends the turn. Reset by a clean round, so one recovery
    # does not use up the guard for the rest of a long turn. The retry's nudge
    # rides the request only, like the empty retry's — and changing the system
    # prompt also means the retry cannot be served from the same prompt-cache
    # entry, one of the two suspects in the incident this guard exists for.
    degenerate_retried = False
    pending_degenerate_nudge = False
    # Over-window refusal: compacted and retried ONCE per round, on what the
    # refusal said (the real token count, the real window). Reset by a round
    # the provider accepts, like the degenerate guard.
    overflow_retried = False

    # SUNRISE PeriodicNudge — completed assistant rounds THIS run, and the
    # nudge text (if any) owed to the next model call. Counted in the loop
    # rather than in AgentLoop.run_async's `async for` so the web bridge's
    # direct run_loop call gets it too.
    nudge_turns = 0
    pending_periodic_nudge: str | None = None

    # SPRINT-loop-envelope (F1): the loop's model calls run inside the shared
    # LLMCallEnvelope like every other _call_model path — silent-failure
    # capture + a per-round usage row (tokens, round, session, model,
    # effective thinking flag) in subsystem_runs. Observation only: the
    # request and every stream event pass through unchanged (lazy import
    # matches this file's convention for cross-package deps).
    from prometheus.learning.llm_envelope import LLMCallEnvelope
    loop_envelope = LLMCallEnvelope("agent_loop", telemetry=context.telemetry)

    # Telemetry v2 (WP-X.54 T-3), the turn_start seam. The catalog is frozen
    # for the run (above), so the tools offered are hashed once, stored once
    # per distinct set, and every response carries only the hash.
    _v2_tool_set: dict | None = None
    if turn_record is not None and tools_enabled and tool_schema:
        from prometheus.telemetry.writer import tool_set_row
        _v2_tool_set = tool_set_row(
            str(s.get("name") or (s.get("function") or {}).get("name") or "")
            for s in tool_schema
        )
    if turn_record is not None:
        turn_record.start(_v2_tool_set)
    # The set the round in progress offered (telemetry v2): the turn's, unless
    # a round sent something else (a no-tools or forced round, a fallback).
    _v2_round_set: list[dict | None] = [_v2_tool_set]

    def _v2_response(kind: str, message: ConversationMessage | None) -> None:
        """One ``responses`` row for the round in progress (telemetry v2).

        Called at the after_model_response seam and, for the rounds the
        guards retry or end before it, in their own branch (audit, the seams
        table). ``kind`` comes from :func:`_response_kind` of the message
        the loop acts on, or is ``error`` when there is none.
        """
        if turn_record is None:
            return
        _deg = degrade_notice_this_turn[0] if degrade_notice_this_turn else None
        _run_id = loop_envelope.last_run_id
        _choice = round_tool_choice
        turn_record.response(
            round_index=turn,
            kind=kind,
            tool_call_count=len(message.tool_uses) if message is not None else 0,
            prose=(message.text or "") if message is not None else "",
            # The SERVING model and provider: the fallback's when it served.
            model=(_deg.model or context.model) if _deg is not None else context.model,
            provider=(
                (_deg.provider_name or None) if _deg is not None
                else _provider_name_for_telemetry(context.provider)
            ),
            adapter_tier=getattr(context.adapter, "tier", None) if context.adapter is not None else None,
            ctx_window=_window_now or None,
            tool_set_hash=_v2_round_set[0]["tool_set_hash"] if _v2_round_set[0] else None,
            forced_tool_choice=(
                str(_choice.get("tool")) if isinstance(_choice, dict)
                else (_choice if _choice == "required" else None)
            ),
            loop_round_id=_run_id if isinstance(_run_id, str) else None,
            prompt_tokens=usage.input_tokens,
            completion_tokens=usage.output_tokens,
        )

    def _record_degeneration(found: Degeneration | None, outcome: str) -> None:
        """One evidence row per guard event (#772, #773 section 4).

        ``outcome``: ``retried`` (dropped, retrying), ``retry_ok`` (the retry
        was clean) or ``turn_ended`` (dropped twice). Written synchronously
        to ``subsystem_runs`` so a background wake can check it at once and it
        survives a restart; read back by ``degeneration_summary`` (/health).
        Never raises — the turn's outcome does not depend on its record.
        """
        _deg = degrade_notice_this_turn[0] if degrade_notice_this_turn else None
        _served = served_model_this_turn or (_deg.model if _deg is not None else None)
        # Evidence must name SOMETHING: "" (the golden-trace helper's unknown)
        # would make the per-provider readback useless, so fall back to the class.
        _provider = (
            (_deg.provider_name or None) if _deg is not None
            else _provider_name_for_telemetry(context.provider)
        ) or type(context.provider).__name__
        _cached = getattr(usage, "cached_input_tokens", None)
        _threshold = None
        _threshold_source = None
        _comp = context.compactor
        if _comp is not None and _window_now:
            try:
                # #773 gives the compactor one resolver for the threshold AND
                # its source (global pct / model pct / model tokens); before it,
                # the module function is the same arithmetic the compactor uses.
                _resolve = getattr(_comp, "threshold_for", None)
                if callable(_resolve):
                    _threshold, _threshold_source = _resolve(context.model)
                else:
                    from prometheus.context.compactor import compaction_threshold
                    _threshold = compaction_threshold(
                        _window_now, _comp._reserve_tokens, _comp._threshold_pct)
                    _threshold_source = "global_pct"
            except Exception:
                _threshold, _threshold_source = None, None
        summary = {
            "outcome": outcome,
            "test": found.test if found is not None else None,
            "where": found.where if found is not None else None,
            "detail": found.detail if found is not None else None,
            "served_model": _served,
            "provider": _provider,
            "ctx_window": _window_now or None,
            "compaction_threshold": _threshold,
            "compaction_threshold_source": _threshold_source,
            "turn_id": getattr(turn_record, "turn_id", None),
            "loop_round_id": loop_envelope.last_run_id
            if isinstance(loop_envelope.last_run_id, str) else None,
        }
        log.warning(
            "degenerate output (#772): %s — session=%s round=%d model=%s served=%s "
            "provider=%s input_tokens=%s cached=%s ctx_window=%s test=%s where=%s",
            outcome, effective_session_id, turn, context.model, _served, _provider,
            usage.input_tokens if usage is not None else None, _cached,
            _window_now or None, summary["test"], summary["where"],
        )
        if context.telemetry is None:
            return
        try:
            context.telemetry.record_run(
                subsystem="agent_loop",
                operation="degenerate_output",
                outcome={"retried": "partial", "retry_ok": "success"}.get(outcome, "failed"),
                session_id=rec_sid,
                model=context.model,
                round_index=turn,
                input_tokens=usage.input_tokens if usage is not None else None,
                cached_input_tokens=_cached,
                summary=summary,
            )
        except Exception:
            log.debug("degenerate-output telemetry write failed", exc_info=True)

    # Pillars shadow seam (observe-only). Resolved once per run: with the seam
    # off this is a single getattr and two constants that are never read.
    _shadow_seam = getattr(context, "shadow_seam", None)
    _sh_table_id = "auto"
    _sh_tool_names: tuple[str, ...] = ()
    if _shadow_seam is not None and tools_enabled and tool_schema:
        if _v2_tool_set is not None:
            _sh_table_id = str(_v2_tool_set.get("tool_set_hash") or "auto")
        _sh_tool_names = tuple(
            str(s.get("name") or (s.get("function") or {}).get("name") or "")
            for s in tool_schema
        )

    # PILLARS HELP MODE (pillars.shadow.apply, pillars/help.py): only on a turn a
    # person started, whose message the pillar may read, in a run that has the
    # skill tool. A bot's routine, webhook or hand-off is unattended: its prompt
    # is stored as a user message, but nobody typed it. Anything else (apply
    # empty, watch) leaves _help_anchor None: no future, no wait, no change.
    _help_anchor: Any = None
    _help_pending: dict[str, Any] = {}
    _help_text = ""
    _help_rows: list[int] = []
    _help_marked = [False]
    _sh_skill_reg: Any = None
    if (
        _shadow_seam is not None
        and callable(getattr(_shadow_seam, "applies", None))
        and not ephemeral
        and "skill" in _sh_tool_names
        and bool(getattr(_shadow_seam, "sends_content", lambda: False)())
        and _shadow_seam.applies("skill_surface")
    ):
        try:
            from prometheus.engine.tool_context import is_unattended_run as _help_unattended
            from prometheus.pillars import help as _help_mod

            _help_anchor = None if _help_unattended() else _help_mod.turn_anchor(messages)
        except Exception:  # noqa: BLE001 - a help bug must never touch the turn
            log.warning("pillars.help: could not read the turn's message", exc_info=True)
            _help_anchor = None

    # NEWEST MESSAGE FIRST (engine/newest_first.py). What this turn answers and what waits for a later turn.
    # Read once, here; applied in _build_request on local routes only, to the request's copy, never to
    # ``messages``. A failure leaves the turn exactly as it was.
    _nf_view: Any = None
    try:
        _nf_view = _newest_first.turn_for_run(messages)
    except Exception:  # noqa: BLE001 - never the reason a turn fails
        log.warning("newest_first: could not read the turn's messages", exc_info=True)
        _nf_view = None

    # PILLARS SHADOW SEAM (turn_start skill_surface): consult the pillar once per
    # turn across the skill catalog and RECORD what it picks. In watch mode it
    # never injects or alters the prompt; help mode is the block after these two.
    if _shadow_seam is not None and getattr(_shadow_seam, "observes", lambda _p: False)("skill_surface"):
        try:
            from prometheus.pillars import shadow as _shadow
            from prometheus.skills.loader import load_skill_registry as _load_skill_reg

            _sh_allow_content = bool(getattr(_shadow_seam, "sends_content", lambda: False)())
            _sh_suppress = bool(ephemeral) or not _sh_allow_content
            _sh_skill_reg = _load_skill_reg(context.cwd)
            _sh_skills = [
                (s.name, s.description)
                for s in _sh_skill_reg.list_skills()
                if not (_sh_suppress and getattr(s, "source", "") == "auto")
            ]
            if _sh_skills:
                _sh_skill_req = _shadow.skill_surface_request(
                    table_id=f"skills:{len(_sh_skills)}",
                    goal=_human_message_from(messages) if not _sh_suppress else "",
                    skills=_sh_skills,
                    ephemeral=ephemeral,
                    allow_content=_sh_allow_content,
                )
                _sh_skill_meta = {
                    "event": "turn_start",
                    "hook": "shadow/skill_surface",
                    "decision_point": _shadow.POINT_SKILL_SURFACE,
                    "session_id": None if ephemeral else recorded_session_id,
                    "turn_id": turn_record.turn_id if turn_record is not None else None,
                    "round_index": 0,
                }
                if _help_anchor is not None and not _sh_suppress and _shadow_seam.applies("skill_surface"):
                    import concurrent.futures as _cf

                    _sh_skill_reply: Any = _cf.Future()
                    if _shadow_seam.enqueue(_sh_skill_req, _sh_skill_meta, _sh_skill_reply):
                        _help_pending["skill_surface"] = _sh_skill_reply
                else:
                    _shadow_seam.enqueue(_sh_skill_req, _sh_skill_meta)
        except Exception:  # noqa: BLE001 - a shadow bug must never touch the turn
            log.warning("pillars.shadow: could not enqueue skill_surface consult", exc_info=True)

    # PILLARS SHADOW SEAM (observe-only, turn_start tool_surface): consult the
    # pillar once per turn across registered non-core/deferred tools (built-in
    # + MCP) and RECORD what it picks. Never alters tool schemas or turns.
    if (
        _shadow_seam is not None
        and tools_enabled
        and getattr(_shadow_seam, "observes", lambda _p: False)("tool_surface")
    ):
        try:
            from prometheus.config.profiles import (
                current_run_profile as _sh_run_profile,
                profile_permits as _sh_profile_permits,
            )
            from prometheus.context.tool_stubs import FULL_SCHEMA_TOOLS as _SH_CORE_TOOLS
            from prometheus.pillars import shadow as _shadow

            _sh_reg = context.tool_registry
            if _sh_reg is not None and hasattr(_sh_reg, "list_tools"):
                _sh_prof = _sh_run_profile()
                _sh_skip = set(_SH_CORE_TOOLS) | {"skill", "tool_search"}
                _sh_deferred_tools = sorted(
                    (
                        (str(t.name), str(getattr(t, "description", "") or ""))
                        for t in _sh_reg.list_tools()
                        if getattr(t, "name", None)
                        and str(t.name) not in _sh_skip
                        and _sh_profile_permits(_sh_prof, str(t.name))
                    ),
                    key=lambda item: item[0],
                )
                if _sh_deferred_tools:
                    _sh_allow_content = bool(getattr(_shadow_seam, "sends_content", lambda: False)())
                    _sh_tool_req = _shadow.tool_surface_request(
                        table_id=f"tools:{len(_sh_deferred_tools)}",
                        goal=_human_message_from(messages) if (_sh_allow_content and not ephemeral) else "",
                        tools=_sh_deferred_tools,
                        ephemeral=ephemeral,
                        allow_content=_sh_allow_content,
                    )
                    _sh_tool_meta = {
                        "event": "turn_start",
                        "hook": "shadow/tool_surface",
                        "decision_point": _shadow.POINT_TOOL_SURFACE,
                        "session_id": None if ephemeral else recorded_session_id,
                        "turn_id": turn_record.turn_id if turn_record is not None else None,
                        "round_index": 0,
                    }
                    # Record-only in every mode: help mode never shows a tool pick. With a
                    # skill pick pending, the turn also reads it: a tool that already fits
                    # holds the skill suggestion back (pillars/help.py).
                    if "skill_surface" in _help_pending:
                        import concurrent.futures as _cf

                        _sh_tool_reply: Any = _cf.Future()
                        if _shadow_seam.enqueue(_sh_tool_req, _sh_tool_meta, _sh_tool_reply):
                            _help_pending["tool_surface"] = _sh_tool_reply
                    else:
                        _shadow_seam.enqueue(_sh_tool_req, _sh_tool_meta)
        except Exception:  # noqa: BLE001 - a shadow bug must never touch the turn
            log.warning("pillars.shadow: could not enqueue tool_surface consult", exc_info=True)

    # PILLARS HELP MODE: wait a short fixed time (help.HELP_WAIT_S) for the
    # skill pick. Late, abstaining, below skill_min_confidence, or a skill this
    # run may not use: no suggestion, and the turn goes on as in watch mode.
    # A suggestion is daemon-written text added to the turn's own message in
    # the request copy only (``_build_request``); never history, never the tools.
    if _help_pending:
        try:
            from prometheus.pillars import help as _help_mod

            _help_picks = await _help_mod.wait_for_picks(_help_pending, _help_mod.HELP_WAIT_S)
            _help_sugs = _help_mod.suggestions(
                _help_picks,
                advertised=_sh_tool_names,
                skill_registry=_sh_skill_reg,
                min_confidence=_help_mod.min_confidence_of(_shadow_seam),
                tool_pick_expected="tool_surface" in _help_pending,
            )
            _help_text = _help_mod.render(_help_sugs)
            _help_rows = [_s.row_id for _s in _help_sugs if _s.row_id is not None]
        except Exception:  # noqa: BLE001 - a help bug must never touch the turn
            log.warning("pillars.help: no suggestion this turn", exc_info=True)
            _help_text = ""
            _help_rows = []

    for turn in range(context.max_turns):
        if turn > 0:
            # A pause between rounds ends the turn here (in this process the pause also cancels it; a child
            # process, a worker or a coding run, has only this and the file).
            from prometheus.engine import pause as _pause_mod

            _pause_mod.check()
        if turn_record is not None:
            turn_record.round_index = turn
        # MicroCompaction: compact old tool results (free, no LLM calls)
        if turn > 0 and context.microcompact_after_turns > 0:
            _microcompact_old_results(
                context, messages, turn,
                # The row names THIS turn's conversation — the per-call id,
                # not the shared web context's "web" namespace — and none at
                # all on an ephemeral turn, like every other row it writes.
                # A run with no session of its own (a subagent, POST
                # /api/chat) files it under its record id, as its calls are.
                session_id=None if ephemeral else rec_sid,
            )

        final_message: ConversationMessage | None = None
        usage = UsageSnapshot()
        dropped_malformed = 0
        # Blocks that final-text hygiene stripped to nothing, and a truncated
        # sample of what they held. A SEPARATE counter from dropped_malformed
        # deliberately: both mean "we deleted what the model said" and both
        # take the same breaker-bounded retry below, but they are different
        # failures and need different corrections. dropped_malformed means
        # "you sent a call with no name"; this means "your envelope did not
        # parse". Sharing one integer would relabel a parse disagreement as a
        # provider drop and hand the model the wrong instruction.
        stripped_to_empty = 0
        stripped_samples: list[str] = []
        # The calls whose arguments could not be read this round
        # (ApiMessageCompleteEvent.unreadable_tool_calls), the stop that ended
        # the reply, and the max_tokens its request carried (set by
        # _build_request; a list because that closure rebinds it). Never run.
        unreadable_calls: frozenset[str] = frozenset()
        cut_targets: dict[str, str] = {}  # unreadable call id -> the file it was for
        round_stop_reason: str | None = None
        round_max_tokens: list[int] = [context.max_tokens]
        round_streamed = False  # some of this round's text went out as deltas
        served_model_this_turn: str | None = None
        # Per-TURN, like served_model above. A list rather than a plain name because the
        # on_degrade callback below is a closure, and rebinding through it would need nonlocal.
        degrade_notice_this_turn: list[str] = []

        # SPRINT-2 WS1: drain queued steers as a system-prompt addendum
        # for THIS model call only. Steers arrive from the gateway's
        # /steer command path and accumulate while the loop is mid-turn
        # awaiting a tool result. Combined here so the model sees them
        # on its very next iteration — no role-alternation violation,
        # no fresh user turn.
        per_call_system_prompt = active_system_prompt
        _drain_steers = getattr(context.session_state, "drain_steers", None)
        if callable(_drain_steers):
            try:
                steer_text = _drain_steers()
            except Exception:
                steer_text = None
                log.debug(
                    "run_loop: drain_steers raised, treating as no-op",
                    exc_info=True,
                )
            if steer_text:
                per_call_system_prompt = (
                    f"{active_system_prompt}\n\n"
                    f"[STEER FROM USER, mid-turn]: {steer_text}"
                )

        # Empty-response retry nudge — request-only, same per-call channel as
        # steers. Set when the previous iteration returned an empty reply; rides
        # THIS call's system prompt only, never messages/history.
        if pending_empty_nudge:
            per_call_system_prompt = (
                f"{per_call_system_prompt}\n\n"
                + (_CUT_EMPTY_NUDGE if empty_was_cut else
                   "[RETRY: your previous response was empty — no text and no tool "
                   "call. Respond now with a message or a tool call.]")
            )
            pending_empty_nudge = False
        if pending_degenerate_nudge:
            per_call_system_prompt = (
                f"{per_call_system_prompt}\n\n"
                "[RETRY: your previous response was unreadable and was discarded. "
                "Respond again, normally.]"
            )
            pending_degenerate_nudge = False

        # SUNRISE PeriodicNudge — the same request-only channel as steers,
        # the empty-retry nudge and passive recall. It rides THIS call's
        # system prompt and is never appended to ``messages``; see
        # _maybe_periodic_nudge for why the old user-message channel was
        # wrong on all three of the wire, the history and the UI.
        if pending_periodic_nudge:
            per_call_system_prompt = (
                f"{per_call_system_prompt}\n\n{pending_periodic_nudge}"
            )
            pending_periodic_nudge = None

        # Wrap-up nudge for unattended runs: inject via the request-only
        # system-prompt channel on every remaining round once remaining turns or
        # tool iterations reach context.wrap_up_nudge_remaining (never on turn 0,
        # never written to saved conversation history).
        wrap_up_threshold = context.wrap_up_nudge_remaining
        if (
            wrap_up_threshold is not None
            and wrap_up_threshold > 0
            and turn > 0
        ):
            turns_remaining = max(0, context.max_turns - turn)
            effective_iter_limit = _effective_max_tool_iterations(context)
            iters_remaining = max(0, effective_iter_limit - tool_iteration)
            budget_remaining = min(turns_remaining, iters_remaining)
            if budget_remaining <= wrap_up_threshold:
                if iters_remaining <= 0:
                    wrap_up_notice = (
                        f"[WRAP-UP NOTICE: You have {turns_remaining} turn(s) and 0 tool calls "
                        f"remaining before this unattended run hits its turn cap. "
                        f"Do NOT call any more tools — immediately write your final summary "
                        f"using the information you already gathered.]"
                    )
                else:
                    wrap_up_notice = (
                        f"[WRAP-UP NOTICE: You have {budget_remaining} turn(s) remaining "
                        f"before this unattended run hits its turn cap "
                        f"(rounds left: {turns_remaining}, tool calls left: {iters_remaining}). "
                        f"Stop gathering new data now — immediately write/save your final "
                        f"deliverable (e.g. with write_file) and return your final response.]"
                    )
                per_call_system_prompt = f"{per_call_system_prompt}\n\n{wrap_up_notice}"

        # H2: tier-full models lack native tool calling — their tools live in
        # the (formatter-augmented) system prompt and the GBNF grammar set on
        # the provider constrains output to valid tool-call JSON (or prose).
        # Sending tools in the payload would make llama.cpp drop the grammar
        # (see LlamaCppProvider._build_request_payload), so we withhold them at
        # tier full ONLY when the provider actually has a grammar wired (or is a
        # non-LlamaCpp mock without a `has_grammar` attribute). For a session
        # override to a local LlamaCppProvider whose grammar was never wired,
        # keep native `tools` so the request never goes out with neither tools
        # nor grammar (Bug B1).
        _payload_tools = active_tools
        if (
            context.adapter is not None
            and getattr(context.adapter, "tier", None) == "full"
            and (
                not hasattr(context.provider, "has_grammar")
                or bool(context.provider.has_grammar)
            )
        ):
            _payload_tools = []

        # FIRST-ROUND FORCING: this round's directive — the force until it is
        # spent, then auto (never touches "none"/"auto" turns).
        round_tool_choice = effective_tool_choice
        if _force_directive is not None and _force_spent:
            round_tool_choice = "auto"

        # PILLARS SHADOW SEAM (observe-only, hooks/1.0 §6.3): consult the
        # pillar where the directive is `auto` and RECORD what it says. The
        # answer is never read back: `round_tool_choice` is never touched.
        if (
            _shadow_seam is not None
            and round_tool_choice == "auto"
            and getattr(_shadow_seam, "observes", lambda _p: True)("tool_choice")
        ):
            from prometheus.pillars import shadow as _shadow

            _sh_state = _shadow.turn_state()
            if _sh_state is not None:
                try:
                    _sh_req = _shadow.tool_choice_request(
                        table_id=_sh_table_id,
                        tool_names=_sh_tool_names,
                        round_index=turn,
                        calls=_sh_state["calls"],
                        trigger=_sh_state["trigger"],
                        goal_empty=_sh_state["goal_empty"],
                    )
                    _shadow_seam.enqueue(_sh_req, {
                        "event": "before_model_call",
                        "hook": "shadow/tool_choice",
                        "session_id": None if ephemeral else recorded_session_id,
                        "turn_id": turn_record.turn_id if turn_record is not None else None,
                        "round_index": turn,
                    })
                except Exception:  # noqa: BLE001 - a shadow bug must never touch the turn
                    log.warning("pillars.shadow: could not enqueue a consult", exc_info=True)

        # LOCAL {tool:X}/required ENFORCEMENT VIA GRAMMAR (follow-up 2): the live
        # llama-server build silently ignores OpenAI-shape function-forcing on the
        # native tools path (IGNITION finding: forced web_search -> 11x read_file).
        # For the FORCED round only, when the current provider can enforce the
        # directive deterministically via GBNF (LlamaCppProvider with a wired
        # grammar source), withhold native tools so the provider's grammar path
        # fires — the grammar CANNOT be ignored by the server. The relaxed rounds
        # return to the native tools path. Cloud providers (no grammar) keep the
        # native param, which they honor (live-proven on anthropic).
        if (
            round_tool_choice is not None
            and round_tool_choice != "auto"
            and _payload_tools
            and hasattr(context.provider, "can_force_via_grammar")
            and context.provider.can_force_via_grammar(round_tool_choice)
        ):
            _payload_tools = []

        # What this round offers, recorded from what it sends: the round's
        # calls are checked against it (the lucky-guess marker), and its
        # responses row names its set (a new tool_sets row only when it is not
        # the turn's).
        _offered = _offered_names(active_tools, _payload_tools, tools_enabled)
        _ROUND_OFFERED.set(_offered)
        if turn_record is not None:
            from prometheus.telemetry.writer import tool_set_row
            _round_set = tool_set_row(_offered) if _offered else None
            if _round_set is not None and (_v2_tool_set is None
                                           or _round_set["tool_set_hash"] != _v2_tool_set["tool_set_hash"]):
                turn_record.tool_set(_round_set)
            _v2_round_set[0] = _round_set

        # Visible-stream hygiene: local tiers emit tool calls as inline
        # <tool_call> markup, and the raw token stream goes to every gateway —
        # without this filter the grammar tags render verbatim in chat bubbles
        # (Beacon web/desktop, Telegram). Streaming-only: the dispatch path
        # parses the COMPLETE turn text (final_message / raw_model_output),
        # which stays unfiltered. Tier off (cloud) streams no markup → no
        # filter, so quoted tags in cloud prose are never eaten.
        _markup_filter = None
        if (
            context.adapter is not None
            and getattr(context.adapter, "tier", None) != "off"
        ):
            from prometheus.adapter.formatter import ToolCallMarkupFilter
            _markup_filter = ToolCallMarkupFilter()

        # SPRINT-CONTEXT-COMPACTOR: when wired (compaction.enabled), replace
        # the oldest span with its cached summary in the RENDER VIEW only —
        # ``messages``, the session, and lcm.db are never mutated. The
        # compactor fails loud internally (telemetry + signal event) and
        # falls back to the pre-existing behavior: send unmodified.
        render_source = messages
        if context.compactor is not None:
            try:
                render_source = await context.compactor.apply(
                    messages,
                    # THIS TURN's conversation, not the routing namespace.
                    # ``context.session_id`` is the literal "web" for every
                    # web/Beacon/REST/WS turn (ONE LoopContext is shared by
                    # all of them), so passing it collapsed every one of those
                    # conversations into a single anchor slot and a single
                    # cache partition. The anchor is what lets a growing
                    # conversation keep substituting the span it already paid
                    # for; clobbered every time another session took a turn,
                    # each turn re-summarised a longer prefix from scratch.
                    # Descriptive use only — never fed to
                    # origin_from_session_id (see the note in ``run_loop``).
                    session_id=effective_session_id or "",
                    system_prompt=per_call_system_prompt,
                    tools_chars=len(str(_payload_tools)) if _payload_tools else 0,
                    # The model serving THIS turn — a per-session override
                    # (/claude, /qwen, …) routes elsewhere while the compactor
                    # instance is shared process-wide. Without this the budget
                    # stays frozen at the LOCAL model's window, so a cloud
                    # session with a far larger context was compacted as if it
                    # were the local GGUF.
                    model=context.model,
                    # #773: the projected-overflow rule — this request's output
                    # room is part of whether the next round fits. The cap
                    # _build_request sends, or on a server whose cap was raised
                    # for its window the lower one it falls back to.
                    max_tokens=_planned_output(context, context.model),
                )
            except Exception:
                log.exception(
                    "ContextCompactor.apply raised — sending uncompacted")
                render_source = messages

        # One round, degrading to context.fallback on a terminal provider failure. The envelope
        # still observes and re-raises; this is the recovery its docstring says the loop owns.
        def _build_request(_model: str) -> ApiMessageRequest:
            # Rebuilt per attempt: the model name is part of the payload, so reusing the failed
            # request would ask the local backend to serve the cloud model's name. The output
            # cap follows the model the same way, and the one sent is kept for the round.
            round_max_tokens[0] = _output_cap(context, _model)
            _planned = _planned_output(context, _model)
            if reply_room_refused:
                round_max_tokens[0] = min(round_max_tokens[0], _planned)
            elif round_max_tokens[0] > _planned:
                from prometheus.providers.output_caps import fit_to_window

                _ratio_for = getattr(context.compactor, "calibration_for", None)
                round_max_tokens[0] = fit_to_window(
                    round_max_tokens[0], floor=_planned,
                    window=_serving_window(context, _model)[0], prompt_estimate=_estimate_raw(),
                    ratio=_ratio_for(effective_session_id or "", _model) if callable(_ratio_for) else 1.0,
                )
            # Context-assembly: fence any untrusted injected turns (task
            # output, watched-file contents, cron data) with the derived
            # banner before the provider serializes them. The session/LCM
            # copies stay clean — this projection is per-call only.
            # NEWEST MESSAGE FIRST, local routes only: this request's order (what waits for a later turn left
            # out, a message that arrived mid-turn read after the rows below it), and after the rows of each turn the
            # person stopped, one line saying so at the top of their next message (a copy). A cloud route takes
            # render_source as it was.
            _nf_local = _nf_view is not None and _route_is_local(context)
            _nf_source = _newest_first.request_view(render_source, _nf_view) if _nf_local else render_source
            if _nf_local:
                _nf_source = _newest_first.with_stop_marks(_nf_source, _nf_view.stops)
            _rendered = render_messages_for_model(_nf_source)
            if _help_text:
                # Help mode: the suggestion rides on a copy of the turn's own
                # message, every round of this turn; a row is applied once shown.
                from prometheus.pillars import help as _help_mod

                _rendered, _help_shown = _help_mod.with_tail(_rendered, _help_anchor, _help_text)
                if _help_shown and not _help_marked[0]:
                    _help_marked[0] = True
                    for _rid in _help_rows:
                        _shadow_seam.mark_applied(_rid)
            _rendered = pictures.for_model(_rendered, _serving_provider(context, _model))
            return ApiMessageRequest(
                model=_model,
                messages=_rendered,
                system_prompt=per_call_system_prompt,
                max_tokens=round_max_tokens[0],
                tools=_payload_tools,
                suppress_thinking=context.suppress_thinking,
                suppress_tools=not tools_enabled,
                tool_choice=round_tool_choice,
                # The window this round was budgeted for: Ollama loads exactly it.
                context_window=_budgeted_window(context, _model),
            )

        def _window_for(_model: str) -> tuple[int, bool]:
            return _serving_window(context, _model)

        def _estimate_raw() -> int:
            """The bare chars/4 estimate of this round's request, for calibration."""
            if context.compactor is None:
                return 0
            return context.compactor.estimate_total(
                per_call_system_prompt,
                render_source,
                len(str(_payload_tools)) if _payload_tools else 0,
            )

        def _estimate_tokens() -> int:
            # In the server's tokens as far as this session has measured them:
            # the pre-flight and the fallback compare it with a window, which is
            # the server's count, and the bare estimate reads 7-32% low.
            if context.compactor is None:
                return 0
            _calibration_for = getattr(context.compactor, "calibration_for", None)
            ratio = (
                _calibration_for(effective_session_id or "", context.model)
                if callable(_calibration_for) else 1.0
            )
            return int(_estimate_raw() * ratio)

        def _on_degrade(_decision) -> None:
            degrade_notice_this_turn.append(_decision)
            log.warning(
                "provider fallback: %s -> %s (%s) session=%r",
                context.model, _decision.model, _decision.message, context.session_id,
            )
            # The serving model is the fallback from here on, so the prompt's identity line has
            # to follow — shared with the router rather than copied, and keyed on whether the
            # SERVING model is the local backend (not on why it changed).
            #
            # ⚠ THIS WROTE `context.system_prompt` AND THE REQUEST NEVER READ IT.
            # `active_system_prompt` is bound from the context ONCE, above the turn
            # loop, and the request carries `per_call_system_prompt` derived from
            # that — so a write to the context here changed nothing about the turn
            # it fires on. It "worked" only by mutating the SHARED context and
            # landing on somebody else's later turn, and the test that covered it
            # read back the same leaked field, so both agreed and both were wrong.
            # Measured on the wire: the fallback provider received
            # "- Model: qwen3.8-max (provider: qwen)" — the model that just failed.
            #
            # `stream_round_with_fallback` calls this BEFORE `build_request(target.model)`,
            # so rebinding the two names the request actually reads fixes the turn in
            # hand. `nonlocal` rather than the one-element-list idiom used for
            # `degrade_notice_this_turn` above: there the value is appended to, here
            # it is genuinely rebound, and hiding a rebind inside a list is how this
            # kind of thing goes unnoticed in the first place.
            nonlocal active_system_prompt, per_call_system_prompt
            rewritten = rewrite_model_identity(
                active_system_prompt,
                model_name=_decision.model or "unknown",
                provider_name=_decision.provider_name or "unknown",
                serving_is_local_backend=bool(
                    getattr(context.fallback, "is_local_backend", False)
                ),
            )
            # Later turns in this run re-derive from `active_system_prompt`; the
            # request about to be built reads `per_call_system_prompt`, which was
            # derived from the pre-swap value earlier in THIS turn. Both, or the
            # fix lands one turn late — which is the bug, one iteration smaller.
            per_call_system_prompt = rewrite_model_identity(
                per_call_system_prompt,
                model_name=_decision.model or "unknown",
                provider_name=_decision.provider_name or "unknown",
                serving_is_local_backend=bool(
                    getattr(context.fallback, "is_local_backend", False)
                ),
            )
            active_system_prompt = rewritten
            # A hosted fallback must not receive what a local primary carried
            # (the same rule as the run's own route, above).
            _fallback_hosted = is_hosted_provider(
                _decision.provider_name,
                billing_host_of(getattr(context.fallback, "provider", None)))
            active_system_prompt = prompt_for_route(
                active_system_prompt, hosted=_fallback_hosted,
                include_infrastructure=context.infrastructure_in_hosted_prompt)
            per_call_system_prompt = prompt_for_route(
                per_call_system_prompt, hosted=_fallback_hosted,
                include_infrastructure=context.infrastructure_in_hosted_prompt)
            # The fallback round's tools follow the model that serves it (fix 3):
            # a local fallback gets the local catalog (stubs), a cloud one every
            # full schema. Only this round: the next round asks the primary again.
            nonlocal _payload_tools
            _target_local = bool(getattr(context.fallback, "is_local_backend", False))
            _swap = _catalog_for(context, "light" if _target_local else "off", active_profile) \
                if tools_enabled and _payload_tools else None
            if _swap is not None and _swap[0] != _payload_tools:
                _payload_tools = _swap[0]
                _cat_now = _RUN_CATALOG.get()
                if _swap[1]:
                    _RUN_CATALOG.set(_CatalogState(_swap[1] | (_cat_now.undescribed if _cat_now else frozenset())))
                _sent = _offered_names(_payload_tools, _payload_tools, tools_enabled)
                _ROUND_OFFERED.set(_sent)
                if turn_record is not None and _sent:
                    from prometheus.telemetry.writer import tool_set_row as _tsr
                    _fb_set = _tsr(_sent)
                    turn_record.tool_set(_fb_set)
                    _v2_round_set[0] = _fb_set
                log.info("provider fallback: round tools rebuilt for %s (%d tools, %d as stubs)",
                         "a local model" if _target_local else "a cloud model", len(_payload_tools), len(_swap[1]))

        _degrade_announced = False

        # #356 — DON'T SEND A PROMPT THAT CANNOT BE SERVED. n_ctx is a hard
        # ceiling on the backend's command line; nothing upstream checked
        # against it, so the daemon kept assembling prompts the local server
        # could not tokenize and discovered the limit from the far side: a
        # generic provider 400, the turn lost, `discarded=26` frames dropped,
        # and the user told nothing actionable (one live loss was 31 tokens
        # over 32768 — 0.09%, the failure mode of an UNCHECKED limit rather
        # than a genuinely oversized conversation).
        #
        # The number is MEASURED, not configured twice: llama.cpp publishes
        # n_ctx at /props, the daemon detects it at boot, and limit_for()
        # resolves it. Gated on `measured` so a cloud session (no published
        # window, configured floor) is never refused on a guess — refusing a
        # turn that would have served is the same defect wearing the other
        # face. The compactor has ALREADY run by this point, so this fires
        # only when compaction could not get under the ceiling: the honest
        # move is to end the turn and SAY which limit was hit, not to spend
        # the request discovering it.
        _window_now, _window_measured = _window_for(context.model)
        if _window_measured and _window_now > 0:
            _needed_now = _estimate_tokens()
            if _needed_now > _window_now:
                _overshoot = _needed_now - _window_now
                log.error(
                    "context pre-flight (#356): refusing to send — %d estimated "
                    "tokens exceeds the %s window of %d (over by %d) after "
                    "compaction. Ending the turn with an explanation instead of "
                    "a provider 400. session=%s model=%s",
                    _needed_now, "measured", _window_now, _overshoot,
                    effective_session_id, context.model,
                )
                if context.telemetry is not None:
                    try:
                        context.telemetry.record_run(
                            subsystem="agent_loop",
                            operation="context_preflight_refusal",
                            outcome="failed",
                            session_id=rec_sid,
                            model=context.model,
                            summary={
                                "estimated_tokens": _needed_now,
                                "window": _window_now,
                                "overshoot": _overshoot,
                                "window_is_measured": True,
                            },
                        )
                    except Exception:
                        log.debug("context pre-flight telemetry write failed",
                                  exc_info=True)
                error_msg = _ending(
                    _too_long_for_a_small_window(context, _window_now, _needed_now)
                    or f"This conversation is too long for the local model — "
                    f"~{_needed_now:,} estimated tokens against its "
                    f"{_window_now:,}-token window (over by ~{_overshoot:,}), "
                    f"and automatic compaction could not get under the limit. "
                    f"Nothing was sent to the backend. Older turns need "
                    f"compacting: /reset clears this session's context, or "
                    f"continue in a new session. Retrying unchanged will fail "
                    f"the same way."
                )
                messages.append(error_msg)
                if turn_record is not None:
                    turn_record.stop(_StopReason.CONTEXT_PREFLIGHT)
                yield AssistantTurnComplete(message=error_msg, usage=usage, stop_reason=_StopReason.CONTEXT_PREFLIGHT), usage
                return

        def _v2_provider_error() -> None:
            # A round the provider failed: no message, so no seam (audit).
            _v2_response("error", None)
            if turn_record is not None:
                turn_record.stop(_StopReason.PROVIDER_ERROR)

        def _start_round() -> AsyncIterator:
            return stream_round_with_fallback(
                envelope=loop_envelope,
                provider=context.provider,
                model=context.model,
                build_request=_build_request,
                target=context.fallback,
                enabled=context.fallback is not None,
                window_for=_window_for,
                estimate_tokens=_estimate_tokens,
                on_degrade=_on_degrade,
                operation="loop_round",
                round_index=turn,
                session_id=rec_sid,
                pictures=pictures,
            )

        def _ask_for_less() -> bool:
            nonlocal reply_room_refused
            if reply_room_refused or round_max_tokens[0] <= _planned_output(context, context.model):
                return False
            reply_room_refused = True
            return True

        overflow_info: dict | None = None
        async for event in _on_stream_error(_overflow_guard(
            _smaller_reply_if_refused(_start_round, _ask_for_less)), _v2_provider_error):
            if isinstance(event, _ContextOverflowEvent):
                # The last event of the round: the guard yields it and ends.
                overflow_info = event.info
                continue
            if degrade_notice_this_turn and not _degrade_announced:
                # First event after the swap. on_degrade fires before the fallback streams, so
                # by now the decision is recorded and the announcement precedes its output.
                _degrade_announced = True
                _d = degrade_notice_this_turn[0]
                yield ProviderDegraded(
                    requested_model=context.model,
                    served_model=_d.model or "unknown",
                    provider_name=_d.provider_name or "unknown",
                    reason=_d.message,
                ), None
            if _unseen := pictures.notice():
                yield PicturesUnseen(notice=_unseen), None

            if isinstance(event, ApiTextDeltaEvent):
                if _markup_filter is not None:
                    visible = _markup_filter.feed(event.text)
                    if visible:
                        round_streamed = True
                        yield AssistantTextDelta(text=visible), None
                else:
                    round_streamed = True
                    yield AssistantTextDelta(text=event.text), None
                continue

            if isinstance(event, ApiMessageCompleteEvent):
                final_message = event.message
                usage = event.usage
                # malformed_empty guard: count of tool-call entries the
                # provider dropped at parse time (empty function name).
                # getattr for providers predating the field.
                dropped_malformed = getattr(event, "dropped_malformed", 0)
                unreadable_calls = frozenset(getattr(event, "unreadable_tool_calls", ()))
                cut_targets = dict(getattr(event, "unreadable_targets", None) or {})
                round_stop_reason = event.stop_reason
                # Per-TURN, never stored on the shared LoopContext: concurrent
                # turns would cross-talk (the per-message `mode` precedent).
                # Threaded as a parameter exactly like raw_model_output.
                served_model_this_turn = getattr(event, "served_model", None)

        if _markup_filter is not None:
            # Release any withheld tag-lookalike text now that the stream ended.
            _tail = _markup_filter.flush()
            if _tail:
                round_streamed = True
                yield AssistantTextDelta(text=_tail), None

        if overflow_info is not None and not overflow_retried and not degrade_notice_this_turn:
            # The refusal carries what the estimate got wrong: the real token
            # count of this prompt, and the real window (an unlisted cloud model
            # is budgeted at cloud_default_limit). Teach both to the compactor
            # and run the round again: compaction now sees a prompt over the
            # line and shrinks it, so the turn is not lost. Once: a second
            # refusal ends the turn below. Not after a degraded round: the
            # numbers would be another model's.
            _needed = overflow_info.get("tokens_needed")
            _stated = overflow_info.get("window")
            _learn = getattr(context.compactor, "learn_window", None)
            _teach = getattr(context.compactor, "observe_prompt_tokens", None)
            _learned = False
            if callable(_learn) and callable(_teach):
                try:
                    if isinstance(_stated, int) and _stated > 0:
                        _learn(context.model, _stated)
                        _learned = True
                    if isinstance(_needed, int) and _needed > 0:
                        _teach(
                            session_id=effective_session_id or "",
                            model=context.model,
                            estimated=_estimate_raw(),
                            reported=_needed,
                        )
                        _learned = True
                except Exception:
                    log.debug("context overflow: compactor not taught", exc_info=True)
                    _learned = False
            if _learned:
                overflow_retried = True
                _v2_response("error", None)
                log.warning(
                    "context overflow: the backend refused the prompt as over its window "
                    "(needed=%s window=%s). Compacting with those numbers and retrying "
                    "the round once. session=%s model=%s",
                    _needed, _stated, effective_session_id, context.model,
                )
                if context.telemetry is not None:
                    try:
                        context.telemetry.record_run(
                            subsystem="agent_loop",
                            operation="context_overflow_retry",
                            outcome="partial",
                            session_id=rec_sid,
                            model=context.model,
                            summary={
                                "tokens_needed": _needed,
                                "window": _stated,
                                "provider": overflow_info.get("provider"),
                            },
                        )
                    except Exception:
                        log.debug("context overflow telemetry write failed", exc_info=True)
                continue

        if overflow_info is not None:
            # #704: the backend refused the prompt as over its window. That ends
            # the TURN with the reason and the way out — the same answer the
            # #356 pre-flight gives when the estimate catches it first. Reached
            # with no compactor, after a degraded round, or when the one
            # compacted retry above was refused too.
            _v2_response("error", None)
            if turn_record is not None:
                turn_record.stop(_StopReason.CONTEXT_OVERFLOW)
            log.error(
                "context overflow (#704): the backend refused the prompt as over its "
                "window (needed=%s window=%s). Ending the turn with an explanation. "
                "session=%s model=%s",
                overflow_info.get("tokens_needed"), overflow_info.get("window"),
                effective_session_id, context.model,
            )
            if context.telemetry is not None:
                try:
                    context.telemetry.record_run(
                        subsystem="agent_loop",
                        operation="context_overflow_refusal",
                        outcome="failed",
                        session_id=rec_sid,
                        model=context.model,
                        summary={
                            "tokens_needed": overflow_info.get("tokens_needed"),
                            "window": overflow_info.get("window"),
                            "provider": overflow_info.get("provider"),
                        },
                    )
                except Exception:
                    log.debug("context overflow telemetry write failed", exc_info=True)
            overflow_msg = _ending(
                (_too_long_for_a_small_window(
                    context, overflow_info.get("window"), overflow_info.get("tokens_needed"))
                 if not degrade_notice_this_turn else "")
                or _context_overflow_text(context.model, overflow_info))
            messages.append(overflow_msg)
            yield AssistantTurnComplete(
                message=overflow_msg, usage=usage,
                stop_reason=_StopReason.CONTEXT_OVERFLOW), usage
            return

        if final_message is None:
            _v2_response("error", None)
            if turn_record is not None:
                turn_record.stop(_StopReason.NO_FINAL_MESSAGE)
            raise RuntimeError("Model stream finished without a final message")

        # Calibration: tell the compactor what the server counted for the prompt
        # it estimated, so the next round's estimate is in the server's tokens.
        # Not after a degraded round: another model (another tokenizer) served it.
        _observe = getattr(context.compactor, "observe_prompt_tokens", None)
        if callable(_observe) and not degrade_notice_this_turn and usage is not None:
            try:
                _observe(
                    session_id=effective_session_id or "",
                    model=context.model,
                    estimated=_estimate_raw(),
                    reported=usage.input_tokens,
                )
            except Exception:
                log.debug("compactor calibration: observation not recorded", exc_info=True)
        # The provider accepted this round's prompt: a later refusal gets its own retry.
        overflow_retried = False
        # LM Studio says its window only once the first message has loaded a
        # model, and says nothing when it leaves out part of a chat. Kept until
        # the turn's last message, where the person reads it.
        if not degrade_notice_this_turn and usage is not None:
            window_note = await _note_on_window(
                context, session_id=effective_session_id or "", sent=_estimate_raw, read=usage.input_tokens,
            ) or window_note

        # Who served THIS round, for every row it writes from here on (T14):
        # the fallback when the round degraded, else the context's own. Set
        # every round, so a degraded round cannot leak into the next.
        _ROUND_SERVING.set(
            (degrade_notice_this_turn[0].model or context.model,
             degrade_notice_this_turn[0].provider_name or "")
            if degrade_notice_this_turn else None
        )

        # DEGENERATE-OUTPUT GUARD (#772). Before ANYTHING keeps or acts on this
        # round: tool-call extraction below rebuilds final_message without its
        # thinking, the round is then appended to history (and saved), and its
        # tool calls dispatched. On 2026-10-13 qwen3.8-max returned token salad
        # at ~241k tokens of context — once with 28 control bytes in the text,
        # once as 6,416 tokens of "0 00 000" in the THINKING with the visible
        # text a single word — and both were saved as ordinary replies, one
        # read back by the next turn. A degenerate round is dropped and retried
        # once; twice in a row ends the turn, saying why. Either way it is
        # recorded with the context size, model and provider it happened at.
        _thinking = "".join(
            b.thinking for b in final_message.content if isinstance(b, ThinkingBlock)
        )
        _degenerate = detect_degeneration(final_message.text or "", _thinking)
        if _degenerate is not None:
            _deg_outcome = "turn_ended" if degenerate_retried else "retried"
            _record_degeneration(_degenerate, _deg_outcome)
            # Its own responses row, WITHOUT the prose: the garbage is not kept.
            _v2_response("error", None)
            _log_iteration(
                context, _IterationReason.DEGENERATE_OUTPUT, turn, tool_iteration,
                f"{_degenerate.test} in {_degenerate.where}",
            )
            # What was streamed of it is not part of the turn.
            yield RoundDiscarded(reason=_degenerate.test), None
            if not degenerate_retried:
                degenerate_retried = True
                pending_degenerate_nudge = True  # rides the retry REQUEST only
                continue
            error_msg = _ending(_degenerate_output_text(
                context.model,
                _provider_name_for_telemetry(context.provider),
                usage.input_tokens if usage is not None else 0,
            ))
            messages.append(error_msg)
            # Streamed too: the web bridge shows deltas, not the final message.
            yield AssistantTextDelta(text=error_msg.text), None
            if turn_record is not None:
                turn_record.stop(_StopReason.DEGENERATE_OUTPUT)
            yield AssistantTurnComplete(
                message=error_msg, usage=usage,
                stop_reason=_StopReason.DEGENERATE_OUTPUT), usage
            return
        if degenerate_retried:
            _record_degeneration(None, "retry_ok")
            degenerate_retried = False

        # Golden Trace Capture sprint: capture the model's raw output BEFORE
        # the adapter's extract_tool_calls path rewrites final_message. This
        # string is what we'd want to train a local model to emit for the
        # current tool-calling task.
        raw_model_output_this_turn = final_message.text or ""

        # Did the output limit end this reply? (usage is None on some fakes.)
        _reply_cut = cut_at_output_limit(
            round_stop_reason, usage.output_tokens if usage is not None else 0, round_max_tokens[0])

        # Sprint 3: try to extract tool calls from text when none came back structured
        if (
            not final_message.tool_uses
            and final_message.text
            and context.adapter is not None
        ):
            _call_text = final_message.text
            _find_unfinished = getattr(context.adapter, "find_unfinished_call", None)
            _unfinished = (
                _find_unfinished(_call_text, context.tool_registry)
                if _reply_cut and callable(_find_unfinished) else None
            )
            if _unfinished is not None:
                _call_text = _call_text[:_unfinished[0]]
            extracted = list(context.adapter.extract_tool_calls(
                _call_text, context.tool_registry
            ) or [])
            if _unfinished is not None:
                # The call the limit cut, answered below like a structured one:
                # not run, and the model is told why.
                _cut_call = ToolUseBlock(name=_unfinished[1], input={})
                extracted.append(_cut_call)
                _cut_target = call_target(final_message.text[_unfinished[0]:])
                if _cut_target:
                    cut_targets[_cut_call.id] = _cut_target
                unreadable_calls = unreadable_calls | {_cut_call.id}
            if extracted:
                from prometheus.engine.messages import TextBlock
                # Keep residual prose around the markup (stream already showed it);
                # strip the tags so gateways that read result.text never see them.
                from prometheus.adapter.formatter import strip_tool_call_markup
                residual = strip_tool_call_markup(_call_text).strip()
                content_blocks: list = list(extracted)
                if residual:
                    content_blocks.insert(0, TextBlock(text=residual))
                final_message = ConversationMessage(
                    role="assistant",
                    content=content_blocks,
                )

        # Final-text hygiene (local tiers only): gateways that deliver
        # result.text / AssistantTurnComplete.message.text (Telegram, Slack,
        # Discord, CLI) never saw the stream filter. Dual-emit paths
        # (structured tool_calls + leftover <tool_call> in content) and
        # extract-miss leftovers would otherwise leak raw grammar tags into
        # the chat bubble. raw_model_output_this_turn above stays unfiltered
        # for golden-trace capture. Tier off (cloud) leaves prose alone so
        # quoted tags in explanations are not eaten.
        if (
            _markup_filter is not None
            and final_message is not None
            and final_message.text
            and "<tool_call" in final_message.text
        ):
            from prometheus.adapter.formatter import strip_tool_call_markup
            from prometheus.engine.messages import TextBlock
            cleaned_blocks: list = []
            changed = False
            for block in final_message.content:
                if isinstance(block, TextBlock):
                    cleaned = strip_tool_call_markup(block.text)
                    if cleaned != block.text:
                        changed = True
                    if cleaned:
                        cleaned_blocks.append(TextBlock(text=cleaned))
                    else:
                        # ⚠ A BLOCK THAT STRIPS TO NOTHING IS A DROP, AND IT
                        # IS COUNTED. This line used to be the bare comment
                        # "empty after strip → drop the block" — no counter,
                        # no log, no telemetry — and it is where four turns
                        # of Will's went on 2026-08-17.
                        #
                        # Reaching here means the model DID emit a tool call
                        # and two components disagreed about it: the
                        # enforcer's extractor could not parse the envelope
                        # (or we would have replaced the message above), and
                        # the stripper could, so the stripper deleted it.
                        # The more permissive component wins by running
                        # second, and cleaning is destructive, so the
                        # evidence was gone before anything could count it.
                        # #77's family — there the grammar parser rejected
                        # what the admit-checker accepted.
                        stripped_to_empty += 1
                        if len(stripped_samples) < 3:
                            stripped_samples.append(block.text[:400])
                        log.warning(
                            "tool-call markup stripped to nothing — the "
                            "extractor could not parse an envelope the "
                            "stripper could delete. This is a PARSE "
                            "DISAGREEMENT, not an empty model response. "
                            "pre-strip text (truncated): %r",
                            block.text[:400],
                        )
                else:
                    cleaned_blocks.append(block)
            if changed:
                final_message = ConversationMessage(
                    role="assistant",
                    content=cleaned_blocks,
                )

        # ── Parse-disagreement guard ──
        # The model DID produce output; we deleted it. Handled BEFORE the
        # empty-response guard because it is not an empty response, and
        # reporting it as one is what sent Will "please rephrase and try
        # again" for four consecutive turns while the model was emitting tool
        # calls the whole time.
        #
        # RULING (asked for explicitly): this RETRIES with the text preserved
        # rather than surfacing a failure. The model produced output, so a
        # failure turn discards work and blames the operator for a
        # disagreement between two of our own components. It takes the same
        # breaker-bounded shape the dropped_malformed path already uses — the
        # retry carries structured feedback INCLUDING what the model actually
        # emitted, so it is an informed retry, not a blind one, and the
        # circuit breaker bounds it exactly as it bounds the malformed case.
        # A blind retry would risk the 66-minute-turn class; a fed-back retry
        # is the shape this loop already proved.
        if (
            stripped_to_empty
            and not (final_message.text or "").strip()
            and not final_message.tool_uses
        ):
            # Retried or ended before the seam: its own responses row.
            _v2_response(_response_kind(final_message), final_message)
            trip_reason = circuit_breaker.record_error(
                "_strip_disagreement",
                "tool-call envelope stripped to nothing (extractor missed)",
            )
            if trip_reason is None:
                _log_iteration(
                    context,
                    _IterationReason.STRIPPED_TO_EMPTY,
                    turn,
                    tool_iteration,
                    f"stripped={stripped_to_empty}",
                )
                messages.append(
                    ConversationMessage.from_injected(
                        _strip_disagreement_feedback(context, stripped_samples),
                        provenance="orchestrator",
                        is_trusted=True,
                    )
                )
                continue
            _log_iteration(
                context, _IterationReason.CIRCUIT_BREAKER_TRIP, turn, tool_iteration,
                f"strip_disagreement: {trip_reason}",
            )
            error_msg = _ending(
                "I emitted a tool call that could not be parsed, and the "
                "cleanup step removed it. This is a parsing fault on my side, "
                "not a problem with your message — no need to rephrase. The "
                "raw output is in the daemon log (search: PARSE DISAGREEMENT)."
            )
            messages.append(error_msg)
            if turn_record is not None:
                turn_record.stop(_StopReason.CIRCUIT_BREAKER)
            yield AssistantTurnComplete(message=error_msg, usage=usage, stop_reason=_StopReason.CIRCUIT_BREAKER), usage
            return

        # ── Empty-response guard ──
        # A genuinely empty assistant turn — no text, no tool calls, and NOT the
        # malformed-tool-call case handled below (dropped_malformed). Committing
        # it poisons the history: llama.cpp then 400s "Assistant message must
        # contain either 'content' or 'tool_calls'" on every subsequent turn, and
        # the session is stuck until its in-memory state is cleared. Never let it
        # into the message list. Retry the model call ONCE with a nudge; if it's
        # still empty, surface a valid error turn instead. (A tool-only assistant
        # with empty text is valid — guarded by ``not final_message.tool_uses``.)
        if (
            not (final_message.text or "").strip()
            and not final_message.tool_uses
            and not dropped_malformed
        ):
            # Retried or ended before the seam: its own responses row.
            _v2_response(_response_kind(final_message), final_message)
            if not empty_retried:
                empty_retried = True
                empty_was_cut = _reply_cut
                # Own servers only: many clouds think without sending it, and
                # that alone empties a cut reply.
                if (_reply_cut and not _thinking.strip() and tools_enabled and tool_schema
                        and not degrade_notice_this_turn and _is_own_server(context.provider)):
                    cut_calls.empty_reply(round_max_tokens[0])
                pending_empty_nudge = True  # rides the retry REQUEST only (above)
                _log_iteration(
                    context, _IterationReason.EMPTY_RESPONSE, turn, tool_iteration
                )
                continue
            _log_iteration(
                context, _IterationReason.EMPTY_RESPONSE, turn, tool_iteration
            )
            if _reply_cut:
                cut_calls.forget_empty_reply()  # the text below says it
            error_msg = _ending(
                "The model returned an empty response twice — unable to complete "
                "this turn. "
                + (f"The last reply was cut off at the output limit ({round_max_tokens[0]} tokens) "
                   f"before any text or tool call arrived, so nothing was run. Ask for it in smaller parts."
                   if _reply_cut else "Please rephrase and try again.")
            )
            messages.append(error_msg)
            if turn_record is not None:
                turn_record.stop(_StopReason.EMPTY_RESPONSE)
            yield AssistantTurnComplete(message=error_msg, usage=usage, stop_reason=_StopReason.EMPTY_RESPONSE), usage
            return

        # FIRST-ROUND FORCING: this round produced substance (text or a tool
        # call — the empty guard above already `continue`d otherwise), so the
        # force is spent; subsequent rounds relax to auto.
        if _force_directive is not None and not _force_spent:
            _force_spent = True
            # Fail-loud contract guard: a forced {tool:X} round that came back
            # with a call to a DIFFERENT tool means the provider path did not
            # enforce (e.g. a server that ignores function-forcing, with no
            # grammar available to override it). Never let a call to Y
            # masquerade as the forced X.
            if isinstance(round_tool_choice, dict) and final_message.tool_uses:
                _forced_name = round_tool_choice.get("tool")
                _wrong = sorted({t.name for t in final_message.tool_uses if t.name != _forced_name})
                if _wrong:
                    # Ended before the seam: its own responses row; none of
                    # its calls run.
                    _v2_response(_response_kind(final_message), final_message)
                    if turn_record is not None:
                        turn_record.not_run(len(final_message.tool_uses))
                        turn_record.stop(_StopReason.FORCED_TOOL_NOT_HONORED)
                    raise RuntimeError(
                        f"forced tool_choice {{'tool': {_forced_name!r}}} was not honored — "
                        f"the model called {_wrong} instead. The provider path could not "
                        "enforce the directive; refusing to proceed silently."
                    )

        # Telemetry v2: the after_model_response seam — the message the loop
        # will act on, before the commit below adds the degrade notice to it.
        _v2_response(_response_kind(final_message), final_message)

        # #65 — TOTAL no-empty-assistant-turn invariant at the commit point.
        # The empty-response guard above retries/surfaces a NON-malformed empty
        # turn, but excludes the malformed case (`and not dropped_malformed`),
        # so a malformed-empty reply — no text, no SURVIVING tool calls,
        # dropped_malformed>0 — fell through here and entered history as a
        # content-less assistant message the provider 400s on (verified live:
        # "Assistant message must contain either 'content' or 'tool_calls'").
        # Commit ONLY a non-empty turn; an empty one (malformed or not) never
        # reaches the wire. The malformed branch below still fires — it gates on
        # `not final_message.tool_uses`, committing its structured feedback and
        # driving recovery. A turn with surviving tool calls or residual prose
        # is NOT empty and commits normally, so the non-empty malformed case is
        # untouched.
        turn_is_empty = (
            not final_message.tool_uses
            and not (final_message.text or "").strip()
        )
        _cut_stop: str | None = None
        if not turn_is_empty:
            if degrade_notice_this_turn:
                # Local import: this function binds TextBlock locally in two other branches, so
                # a module-level name would be an unbound local here whenever those did not run.
                from prometheus.engine.messages import TextBlock

                # The notice reaches the live stream as a delta from the fallback wrapper; this
                # puts the SAME text into the message that becomes history, so a re-read shows
                # why the answer came from a different model. Without it the degrade is loud
                # once and silent forever after, which is the failure this sprint exists to
                # prevent.
                #
                # Injected HERE and nowhere earlier, deliberately. `raw_model_output_this_turn`
                # is captured above as "what we would want to train a local model to emit", and
                # `extract_tool_calls` parses the same text. Prepending before either would
                # teach a local model to emit our outage banner and hand the tool parser a
                # prefix the model never wrote.
                final_message = final_message.model_copy(
                    update={
                        "content": [
                            TextBlock(text=f"⚠ {degrade_notice_this_turn[0].message}\n\n"),
                            *final_message.content,
                        ]
                    }
                )
            # A turn that ends on a cut reply, or with a cut call never made good,
            # says so: nothing else shows it to the person. Here for the reasons
            # the degrade notice is, and streamed too when the reply was (a
            # surface that got no delta shows the whole final message). Only the
            # server's own word counts for a reply without a call: a token count
            # can include thinking the cap leaves out.
            _cut_notice = ""
            if not final_message.tool_uses:
                _cut_notice = cut_calls.notice(
                    reply_limit=round_max_tokens[0] if round_stop_reason in OUTPUT_LIMIT_STOPS else None,
                    tools_offered=bool(tools_enabled and tool_schema),
                )
                if window_note:
                    _cut_notice += f"\n\n⚠ {window_note}"
            if _cut_notice:
                from prometheus.engine.messages import TextBlock

                final_message = final_message.model_copy(
                    update={"content": [*final_message.content, TextBlock(text=_cut_notice)]})
                if round_streamed:
                    yield AssistantTextDelta(text=_cut_notice), None
                if round_stop_reason in OUTPUT_LIMIT_STOPS or cut_calls.unanswered:
                    _cut_stop = _StopReason.OUTPUT_LIMIT
            messages.append(final_message)
            # What the server said it ran, else the fallback that took the round, else the
            # model the round asked for. A degrade with no name is unknown, never the primary.
            _deg = degrade_notice_this_turn[0] if degrade_notice_this_turn else None
            answered_by = served_model_this_turn or (
                _deg.model if _deg is not None else context.model) or None
            if _deg is None and not final_message.tool_uses:
                # The turn's answer is complete: a server of the owner's that
                # was never asked about thinking is asked now, in the
                # background (daemon only), while its model is still loaded.
                from prometheus.providers import thinking_check

                thinking_check.after_reply(context.provider, context.model, served_model_this_turn)
            yield AssistantTurnComplete(
                message=final_message, usage=usage, stop_reason=_cut_stop, served_model=answered_by), usage
            # SUNRISE PeriodicNudge: one completed assistant round. Ask the
            # nudge whether this round is a multiple of its interval and, if
            # so, owe the text to the NEXT model call (below). A run that
            # ends here never spends it — there is nothing left to reflect on.
            nudge_turns += 1
            pending_periodic_nudge = _maybe_periodic_nudge(context, nudge_turns)

        if not final_message.tool_uses:
            # malformed_empty guard: the provider dropped every tool call in
            # this turn as structurally empty and the model produced no prose
            # either. Silently ending the turn here is the old dead-turn
            # outcome (D1 collapse arcs) — instead, feed structured guidance
            # back and retry, bounded by the same circuit breaker that guards
            # tool-error loops.
            if dropped_malformed and not final_message.text.strip():
                trip_reason = circuit_breaker.record_error(
                    "_malformed", "empty tool-call envelope (dropped at provider)"
                )
                if trip_reason is None:
                    _log_iteration(
                        context,
                        _IterationReason.MALFORMED_DROPPED,
                        turn,
                        tool_iteration,
                        f"dropped={dropped_malformed}",
                    )
                    # Repair-pair flywheel: if the model recovers with a
                    # working call after this feedback, pair it against the
                    # empty envelope it just emitted.
                    _stash_pending_pair(
                        context,
                        "_malformed",
                        rejected_name="",
                        rejected_input={},
                        error="empty tool-call envelope (dropped at provider)",
                        source="malformed_recovery",
                    )
                    messages.append(
                        ConversationMessage.from_injected(
                            _malformed_retry_feedback(context, dropped_malformed),
                            provenance="orchestrator",
                            is_trusted=True,
                        )
                    )
                    continue
                _log_iteration(
                    context,
                    _IterationReason.CIRCUIT_BREAKER_TRIP,
                    turn,
                    tool_iteration,
                    trip_reason,
                )
                error_msg = _ending(
                    f"Circuit breaker tripped: {trip_reason}. "
                    f"The model cannot produce valid tool calls for this request."
                )
                messages.append(error_msg)
                if turn_record is not None:
                    turn_record.stop(_StopReason.CIRCUIT_BREAKER)
                yield AssistantTurnComplete(message=error_msg, usage=usage, stop_reason=_StopReason.CIRCUIT_BREAKER), usage
                return

            # SPRINT-2 WS2: turn ended without further tool calls — drain
            # THIS turn's mutations from the shared verifier and append the
            # summary as an injected turn so the model sees it on its next
            # turn. Same channel as PeriodicNudge. None when no mutations
            # were tracked.
            #
            # NOT from_user_text: that tagged the summary provenance="user",
            # is_trusted=True, i.e. indistinguishable from something the
            # human typed. It reached LCM that way, so the REST history
            # replayed it as role:"user" (a chat bubble nobody wrote) and the
            # MemoryExtractor — which mines user-provenance rows — banked
            # "[FILE MUTATION VERIFIER] ..." as user facts. is_trusted stays
            # True: this is machinery-authored, not third-party data, so it
            # keeps its current banner-free rendering to the model.
            fmv = getattr(context, "file_mutation_verifier", None)
            escapes: list[str] = []
            if fmv is not None:
                # THE TEETH (outcome layer). Read the paths that ACTUALLY
                # changed on disk BEFORE post_turn drains the record, and ask
                # the gate about each one. This is the only check in the
                # system that survives tool substitution: it watches the
                # filesystem, not the toolset, so `bash -c "echo x > path"`
                # is seen exactly as `write_file` would be.
                #
                # It is DETECTION, not containment. `_Snapshot` holds no
                # content, so nothing here can undo a write — which is why the
                # response is to end the turn and say so plainly, and why the
                # message must never read as though the write was stopped.
                try:
                    escapes = _boundary_escapes(context, fmv, _fmv_kw)
                except Exception:
                    log.debug("boundary escape check raised", exc_info=True)
                try:
                    summary = fmv.post_turn(**_fmv_kw)
                except Exception:
                    summary = None
                    log.debug(
                        "FileMutationVerifier.post_turn raised — "
                        "skipping summary append", exc_info=True,
                    )
                if summary:
                    messages.append(ConversationMessage.from_injected(
                        summary,
                        provenance="file_mutation_verifier",
                        is_trusted=True,
                    ))
            if escapes:
                log.error(
                    "BOUNDARY ESCAPE: %d file(s) changed outside the permitted "
                    "area this turn: %s", len(escapes), ", ".join(escapes),
                )
                error_msg = _ending(_boundary_escape_text(escapes))
                messages.append(error_msg)
                if turn_record is not None:
                    turn_record.stop(_StopReason.BOUNDARY_ESCAPE)
                yield AssistantTurnComplete(message=error_msg, usage=usage, stop_reason=_StopReason.BOUNDARY_ESCAPE), usage
                return
            if _cut_stop is not None and turn_record is not None:
                turn_record.stop(_cut_stop)
            return

        tool_calls = final_message.tool_uses
        tool_iteration += len(tool_calls)

        # --- Guard: max_tool_iterations ---
        effective_iter_limit = _effective_max_tool_iterations(context)
        if tool_iteration > effective_iter_limit:
            _log_iteration(context, _IterationReason.MAX_ITERATIONS_HIT, turn, tool_iteration)
            # final_message (carrying these tool_use blocks) is already in
            # history. Answer every one of them BEFORE the exit text or the
            # next message on this session is a hard 400 (see
            # _unanswered_tool_results).
            messages.append(_unanswered_tool_results(tool_calls))
            error_msg = _ending(
                f"Tool iteration limit reached ({tool_iteration}/{effective_iter_limit}). "
                f"Stopping to prevent runaway loops."
            )
            messages.append(error_msg)
            if turn_record is not None:
                turn_record.not_run(len(tool_calls))
                turn_record.stop(_StopReason.ITERATION_LIMIT)
            yield AssistantTurnComplete(message=error_msg, usage=usage, stop_reason=_StopReason.ITERATION_LIMIT), usage
            return

        # SPRINT-2 WS2: snapshot every path the upcoming tool batch may
        # touch BEFORE dispatch. Best-effort; verifier swallows its own
        # exceptions so loop progress is unaffected.
        fmv = getattr(context, "file_mutation_verifier", None)
        if fmv is not None:
            for _tc in tool_calls:
                try:
                    # The run's cwd — the session workspace when there is one —
                    # is where the tools resolve relative paths, so the
                    # verifier stats there too, not in the daemon's cwd.
                    fmv.pre_tool_use(_tc.name, _tc.input or {}, _tc.id,
                                     cwd=_run_paths(context)[0], **_fmv_kw)
                except Exception:
                    log.debug(
                        "FileMutationVerifier.pre_tool_use raised",
                        exc_info=True,
                    )

        # Per-turn repeat guard: refuse any tool call whose exact (name, input)
        # already failed _REPEAT_FAIL_LIMIT times this turn, WITHOUT executing it
        # again. The blocked result carries a directive telling the model to
        # change approach; the circuit breaker below still sees it as an error
        # and trips, but we no longer pay the tool timeout on every retry.
        # A call whose arguments could not be read is answered the same way,
        # ahead of the repeat guard: the {} it carries is not what the model sent.
        _blocked: dict[int, ToolResultBlock] = {}
        _runnable: list = []
        for _i, _tc in enumerate(tool_calls):
            if _tc.id in unreadable_calls:
                _blocked[_i] = _refuse_unreadable_call(
                    context, _tc,
                    max_tokens=round_max_tokens[0],
                    stop_reason=round_stop_reason,
                    output_tokens=usage.output_tokens,
                    served_model=served_model_this_turn,
                    session_id=None if ephemeral else rec_sid,
                )
            elif failed_call_signatures.get(_tool_call_signature(_tc), 0) >= _REPEAT_FAIL_LIMIT:
                _n = failed_call_signatures[_tool_call_signature(_tc)]
                _blocked[_i] = ToolResultBlock(
                    tool_use_id=_tc.id,
                    content=(
                        f"BLOCKED: this exact {_tc.name} call already failed "
                        f"{_n} times this turn. Do NOT run it again — change your "
                        f"approach (different command, arguments, or tool) or tell "
                        f"the user you cannot complete this request."
                    ),
                    is_error=True,
                )
                log.warning(
                    "Repeat guard: blocked re-run of %s (failed %d× this turn)",
                    _tc.name, _n,
                )
            else:
                _runnable.append(_tc)
        if turn_record is not None:
            turn_record.not_run(len(_blocked))
            turn_record.ran(_tc.name for _tc in _runnable)

        _ran = (
            await _dispatch_tool_calls(
                context, _runnable,
                raw_model_output=raw_model_output_this_turn,
                served_model=served_model_this_turn,
                ephemeral=ephemeral,
                div_task_id=div_task_id,
                # The id the call rows are filed under (and the skill-load
                # counter's): descriptive only.
                effective_session_id=rec_sid,
            )
            if _runnable
            else []
        )

        # Reassemble in the original tool_calls order, splicing blocked results
        # back in where they belong.
        _ran_iter = iter(_ran)
        tool_results = [
            _blocked[_i] if _i in _blocked else next(_ran_iter)
            for _i in range(len(tool_calls))
        ]

        # Update the per-turn failure tally: a fresh failure increments its
        # signature; any success clears it (so a flaky-then-fixed call recovers).
        for _tc, _r in zip(tool_calls, tool_results):
            if _tc.id in unreadable_calls:
                continue  # its {} is not the call the model sent; one {} must not block the next
            _sig = _tool_call_signature(_tc)
            if _r.is_error:
                failed_call_signatures[_sig] = failed_call_signatures.get(_sig, 0) + 1
            else:
                failed_call_signatures.pop(_sig, None)
                cut_calls.succeeded(_tc.name, _tc.input, read_only=_is_read_only_tool(context, _tc.name))
        if _reply_cut:
            # After the successes above: a whole call beside a cut one does not
            # make the cut one good.
            for _tc in tool_calls:
                if _tc.id in unreadable_calls:
                    cut_calls.cut(_tc.name, cut_targets.get(_tc.id), round_max_tokens[0])

        # Strip trailing/leading orchestration hints before repeat & breaker
        # checks ONLY when the orchestration pipeline is enabled.
        _orch_enabled = bool(
            getattr(context, "orchestration_pipeline", None) is not None
            and getattr(context.orchestration_pipeline, "enabled", False)
        )

        def _strip_orch_hints(content: str) -> str:
            if "\n\n[hint] " in content:
                return content.split("\n\n[hint] ", 1)[0]
            if content.startswith("[hint] "):
                return ""
            return content

        # LONGHAUL-1: feed the progress detector BEFORE _apply_cross_result_budget
        # crops anything -- truncation can make two different results identical
        # and manufacture a repeat that never happened. The verdict is held and
        # acted on further down, after the results are appended to history, so a
        # halt never leaves tool_use blocks without matching tool_result blocks.
        repeat_trip = None
        _ro_cache: dict[str, bool] = {}
        for _i, (_tc, _r) in enumerate(zip(tool_calls, tool_results)):
            # LONGHAUL-2: the varied-args track is gated on the tool's own
            # read-only declaration. Resolved here (the dispatch helper owns
            # the parsed input, this site owns the verdict) and fail-closed:
            # a tool the registry can't produce, or whose is_read_only
            # raises on a None argument, is treated as NOT read-only — the
            # varied track then simply doesn't apply, which is the old
            # behaviour, never a spurious halt.
            _name = getattr(_tc, "name", "?")
            if _name not in _ro_cache:
                _ro = False
                _reg = getattr(context, "tool_registry", None)
                _tool_obj = _reg.get(_name) if _reg is not None else None
                if _tool_obj is not None:
                    from prometheus.tools.base import declared_read_only

                    _ro = declared_read_only(_tool_obj)
                _ro_cache[_name] = _ro
            _rep_content = _strip_orch_hints(_r.content) if _orch_enabled else _r.content
            repeat_trip = repeat_detector.record(
                _tc, _rep_content, blocked=(_i in _blocked),
                read_only=_ro_cache[_name],
            )
            if repeat_trip is not None:
                break

        # SPRINT-2 WS2: post-snapshot + diff after every tool result.
        if fmv is not None:
            for _tc, _r in zip(tool_calls, tool_results):
                try:
                    fmv.post_tool_use(
                        _tc.name, _tc.input or {}, _tc.id,
                        output=_r.content, is_error=_r.is_error,
                        cwd=_run_paths(context)[0], **_fmv_kw,
                    )
                except Exception:
                    log.debug(
                        "FileMutationVerifier.post_tool_use raised",
                        exc_info=True,
                    )

        # --- Circuit breaker ---
        all_errors = all(r.is_error for r in tool_results)
        if all_errors:
            # Build composite key from all tool results in this dispatch. Only
            # strip orchestration hints when the pipeline is enabled.
            trip_reasons = []
            for tc, r in zip(tool_calls, tool_results):
                _err_text = _strip_orch_hints(r.content) if _orch_enabled else r.content
                reason = circuit_breaker.record_error(tc.name, _err_text)
                if reason:
                    trip_reasons.append(reason)

            if trip_reasons:
                trip_msg = trip_reasons[0]
                _log_iteration(context, _IterationReason.CIRCUIT_BREAKER_TRIP, turn, tool_iteration, trip_msg)

                # Try model fallback for formatting errors before giving up.
                # Phase 2: _try_model_fallback now returns a RouteDecision (or None)
                # whose .provider and .adapter are pre-instantiated.
                if circuit_breaker.is_formatting_error and context.model_router is not None:
                    fallback = _try_model_fallback(context)
                    if fallback is not None:
                        _log_iteration(
                            context,
                            _IterationReason.MODEL_FALLBACK,
                            turn,
                            tool_iteration,
                            f"{context.model} → {fallback.model_name}",
                        )
                        context.provider = fallback.provider
                        context.model = fallback.model_name
                        pictures.fell_back()  # shown only what the model it replaces was
                        # The run is no longer on the route it was given.
                        context.route_key = None
                        context.route_provider = fallback.provider_name or None
                        if fallback.adapter is not None:
                            context.adapter = fallback.adapter
                            # The catalog follows the model now serving (fix 3):
                            # rebuilt once, frozen again for the rest of the run.
                            _swap = _catalog_for(context, getattr(context.adapter, "tier", None), active_profile) \
                                if tools_enabled else None
                            if _swap is not None and _swap[0] != tool_schema:
                                tool_schema = _swap[0]
                                _RUN_CATALOG.set(_CatalogState(_swap[1]) if _swap[1] else None)
                        circuit_breaker.record_success()
                        # The rest of the run is on another route, so the prompt is
                        # shaped again, by the rules of _on_degrade above: the model
                        # it names, then what a request to this route may carry.
                        _now_hosted = is_hosted_provider(
                            fallback.provider_name or _provider_name_for_telemetry(fallback.provider),
                            billing_host_of(fallback.provider))
                        run_system_prompt = prompt_for_route(
                            rewrite_model_identity(
                                unshaped_system_prompt,
                                model_name=fallback.model_name or "unknown",
                                provider_name=fallback.provider_name or "unknown",
                                serving_is_local_backend=not _now_hosted,
                            ),
                            hosted=_now_hosted,
                            include_infrastructure=context.infrastructure_in_hosted_prompt,
                        )
                        active_system_prompt = run_system_prompt
                        # Re-format for the new model's adapter if needed
                        if context.adapter is not None and hasattr(context.adapter, "format_request"):
                            active_system_prompt, active_tools = context.adapter.format_request(
                                run_system_prompt, tool_schema
                            )
                        # Feed error results back so the fallback model sees them
                        messages.append(ConversationMessage(role="user", content=tool_results))
                        continue

                # Circuit Breaker Self-Diagnosis sprint: before reporting
                # failure to the user, run ONE diagnose-and-recover pass.
                # If recovery succeeded (tier bump), continue the loop once
                # more. If not, report the structured diagnostic instead of
                # the old cryptic "Circuit breaker tripped" message.
                # Not for calls the output limit cut: the pass raises the
                # adapter's tier, which makes no more room for the reply.
                _only_cut = _reply_cut and all(_tc.id in unreadable_calls for _tc in tool_calls)
                if not circuit_breaker.recovery_attempted and not _only_cut:
                    # Pull the failing tool name + args for the diagnostic
                    first_failed_tc = tool_calls[0] if tool_calls else None
                    failing_name = first_failed_tc.name if first_failed_tc else "unknown"
                    import json as _json
                    try:
                        intended = _json.dumps(
                            first_failed_tc.input if first_failed_tc else {},
                            default=str,
                        )
                    except Exception:
                        intended = str(first_failed_tc.input if first_failed_tc else "")

                    recovery = circuit_breaker.diagnose_and_recover(
                        context=context,
                        tool_name=failing_name,
                        intended_action=intended,
                    )
                    if recovery.recovered:
                        _log_iteration(
                            context,
                            _IterationReason.CIRCUIT_BREAKER_TRIP,
                            turn,
                            tool_iteration,
                            f"recovered via {recovery.recovery_method}",
                        )
                        # Re-format for the new tier, feed error back, continue.
                        if context.adapter is not None and hasattr(context.adapter, "format_request"):
                            active_system_prompt, active_tools = context.adapter.format_request(
                                run_system_prompt, tool_schema
                            )
                        messages.append(ConversationMessage(role="user", content=tool_results))
                        continue

                    # Recovery not possible — emit the structured diagnostic.
                    # The dispatch DID run, so its real results go in history
                    # before the exit text: they answer the committed tool_use
                    # blocks (without them the next message on this session is
                    # a hard 400) and they are the evidence the diagnostic
                    # refers to. The `continue` paths above append the same
                    # message; only these two exits used to drop it.
                    messages.append(ConversationMessage(role="user", content=tool_results))
                    error_msg = _ending(recovery.diagnostic_message)
                    messages.append(error_msg)
                    if turn_record is not None:
                        turn_record.stop(_StopReason.CIRCUIT_BREAKER)
                    yield AssistantTurnComplete(message=error_msg, usage=usage, stop_reason=_StopReason.CIRCUIT_BREAKER), usage
                    return

                messages.append(ConversationMessage(role="user", content=tool_results))
                error_msg = _make_assistant_msg(
                    f"Circuit breaker tripped: the {tool_calls[-1].name} call was cut off at the output "
                    f"limit ({round_max_tokens[0]} tokens) again and was not run. Ask for it in smaller "
                    f"parts, or raise max_output_tokens for this model."
                    if _only_cut else
                    f"Circuit breaker tripped: {trip_msg}. "
                    f"The model cannot produce valid tool calls for this request." + cut_calls.notice()
                )
                messages.append(error_msg)
                if turn_record is not None:
                    turn_record.stop(_StopReason.CIRCUIT_BREAKER)
                yield AssistantTurnComplete(message=error_msg, usage=usage, stop_reason=_StopReason.CIRCUIT_BREAKER), usage
                return
            else:
                _log_iteration(context, _IterationReason.TOOL_ERROR_RETRY, turn, tool_iteration)
        else:
            circuit_breaker.record_success()
            _log_iteration(context, _IterationReason.TOOL_SUCCESS, turn, tool_iteration)

        # Cross-result token budget: proportional truncation across all results
        if context.tool_results_turn_budget > 0:
            tool_results = _apply_cross_result_budget(context, tool_calls, tool_results)

        for tc, result in zip(tool_calls, tool_results):
            yield ToolExecutionStarted(tool_name=tc.name, tool_input=tc.input, tool_use_id=tc.id), None
            yield ToolExecutionCompleted(
                tool_name=tc.name,
                output=result.content,
                is_error=result.is_error,
                tool_use_id=tc.id,
            ), None

        messages.append(ConversationMessage(role="user", content=tool_results))

        # LONGHAUL-1: unproductive repetition halts the turn LOUDLY. Deliberately
        # after the append above so the model's tool_use blocks keep their
        # matching tool_result blocks, and after the circuit breaker.
        #
        # ``not all_errors`` is the division of labour, and it is load-bearing:
        # a round where EVERYTHING errored belongs to the breaker, which can
        # still run its one-shot diagnose-and-recover and SALVAGE the turn.
        # Halting ahead of it traded a recoverable turn for a dead one --
        # tests/test_wiring.py::test_trip_handler_calls_diagnose_and_recover
        # caught exactly that. A doomed call is still bounded there (the breaker
        # trips at max_any consecutive errors); this detector exists for the
        # calls that come back CLEAN and still get nowhere, plus mixed rounds
        # the breaker never inspects.
        if repeat_trip is not None and not all_errors:
            _log_iteration(
                context,
                _IterationReason.UNPRODUCTIVE_REPEAT,
                turn,
                tool_iteration,
                f"{repeat_trip.tool_name} x{repeat_trip.count}",
            )
            log.warning(
                "Unproductive repeat: %s called %d\u00d7 with %s arguments, "
                "%s each time \u2014 halting turn.",
                repeat_trip.tool_name,
                repeat_trip.count,
                "varying" if repeat_trip.varied else "identical",
                "empty result" if repeat_trip.empty else "identical result",
            )
            _tel = getattr(context, "telemetry", None)
            if _tel is not None and hasattr(_tel, "record_run"):
                try:
                    _tel.record_run(
                        subsystem="repeat_detector",
                        operation="trip",
                        outcome="failed",
                        summary={
                            "tool_name": repeat_trip.tool_name,
                            "repeat_count": repeat_trip.count,
                            "empty_result": repeat_trip.empty,
                            "varied_args": repeat_trip.varied,
                            "tool_iteration": tool_iteration,
                            "turn": turn,
                        },
                        session_id=rec_sid,
                        model=_serving_model(context),
                    )
                except Exception:
                    # Telemetry must never be why a halt fails to happen.
                    log.debug("repeat_detector: record_run failed", exc_info=True)
            error_msg = _ending(_repeat_trip_text(repeat_trip))
            messages.append(error_msg)
            if turn_record is not None:
                turn_record.stop(_StopReason.REPEAT_DETECTOR)
            yield AssistantTurnComplete(message=error_msg, usage=usage, stop_reason=_StopReason.REPEAT_DETECTOR), usage
            return

        # Sprint 10 / FL-4 / LONGHAUL-2: checkpoint + divergence evaluation
        # after tool dispatch. The SCORE is still only reported — but the
        # repetition floor, held for _DIVERGENCE_HALT_AFTER consecutive
        # evaluations, now HALTS the turn (divergence.halt_on_repetition,
        # default on). This is not the retired FL-4 rollback: nothing is
        # rewound — the turn ends FORWARD with every completed round kept,
        # exactly like the repeat-detector halt above. The 2026-08-17
        # reproduction warned on every iteration of a 30-step flail and was
        # stopped only by a manual interrupt; "a detector that only warns
        # trains everyone to read its warning as weather."
        #
        # EVALUATION stays fail-open (an exception must never break a
        # turn); the halt decision is computed inside the guard and acted
        # on outside it, so a raise can only ever mean "no halt".
        _div_repetition_fired = False
        _div_evaluated = False
        _div_diverged = False
        if context.divergence_detector is not None and div_task_id is not None:
            dd = context.divergence_detector
            try:
                msg_dicts = [
                    {"role": m.role, "content": m.text or ""}
                    for m in messages
                    if hasattr(m, "role")
                ]
                dd.maybe_checkpoint(msg_dicts, task_id=div_task_id)

                # Evaluate divergence (only after 3+ steps to gather signal)
                if dd.steps(div_task_id) > 3:
                    tool_result_dicts = [
                        {"result": tr.content, "success": not tr.is_error}
                        for tr in tool_results
                    ]
                    div_result = dd.evaluate(
                        msg_dicts, tool_result_dicts, task_id=div_task_id,
                    )
                    _div_evaluated = True
                    _div_diverged = bool(div_result.diverged)
                    if div_result.diverged:
                        # WARNING because the point of the feature is that
                        # someone reading the journal can see the agent
                        # going in circles.
                        log.warning(
                            "Divergence: task=%s %s", div_task_id, div_result.reason,
                        )
                        # The floor is only ever set to REPETITION_FLOOR, so
                        # presence is the test — no threshold arithmetic to
                        # drift out of sync with the detector's constants.
                        _div_repetition_fired = (
                            div_result.components.get("repetition", 0.0) > 0.0
                        )
            except Exception:
                # Fail-open, same posture as start_task/end_task: this
                # subsystem must never break a turn by RAISING. Halting is
                # a decision, not a breakage, and it is taken below only
                # on a successfully computed signal.
                log.debug("Divergence evaluation raised", exc_info=True)

            # `not all_errors` for the same reason as the repeat halt: an
            # all-errors round belongs to the circuit breaker, which can
            # still salvage the turn.
            if _div_repetition_fired and not all_errors:
                consecutive_divergence_repetition += 1
            else:
                consecutive_divergence_repetition = 0
            if (
                consecutive_divergence_repetition >= _DIVERGENCE_HALT_AFTER
                and getattr(dd, "halt_on_repetition", False)
            ):
                _log_iteration(
                    context,
                    _IterationReason.DIVERGENCE_HALT,
                    turn,
                    tool_iteration,
                    f"repetition floor x{consecutive_divergence_repetition}",
                )
                log.warning(
                    "Divergence halt: task=%s repetition floor held for %d "
                    "consecutive evaluations — halting turn.",
                    div_task_id, consecutive_divergence_repetition,
                )
                _tel = getattr(context, "telemetry", None)
                if _tel is not None and hasattr(_tel, "record_run"):
                    try:
                        _tel.record_run(
                            subsystem="divergence",
                            operation="halt",
                            outcome="failed",
                            summary={
                                "consecutive_evaluations":
                                    consecutive_divergence_repetition,
                                "tool_iteration": tool_iteration,
                                "turn": turn,
                                "task_id": div_task_id,
                            },
                            session_id=rec_sid,
                            model=_serving_model(context),
                        )
                    except Exception:
                        log.debug("divergence halt: record_run failed", exc_info=True)
                _halt_msg = _ending(_divergence_halt_text(
                    consecutive_divergence_repetition,
                ))
                messages.append(_halt_msg)
                if turn_record is not None:
                    turn_record.stop(_StopReason.DIVERGENCE_HALT)
                yield AssistantTurnComplete(message=_halt_msg, usage=usage, stop_reason=_StopReason.DIVERGENCE_HALT), usage
                return

            # SAY WHEN IT DRIFTS. The check used to say "diverged" only to the journal (nine times in one turn on
            # the report that asked for this). After _DRIFT_NOTICE_AFTER in a row the person is told, once per
            # turn, in one plain line; nothing is stopped and nothing is added to what the model reads. A round
            # that was not evaluated leaves the count as it is. Local routes only: a cloud route behaves as it did.
            if _div_evaluated:
                consecutive_diverged = consecutive_diverged + 1 if _div_diverged else 0
            if (
                not drift_noticed
                and consecutive_diverged >= _DRIFT_NOTICE_AFTER
                and _route_is_local(context)
            ):
                drift_noticed = True
                log.info(
                    "Divergence notice: task=%s diverged on %d consecutive checks; told the person.",
                    div_task_id, consecutive_diverged,
                )
                yield DriftNotice(text=DRIFT_LINE, consecutive=consecutive_diverged), None

    # #774: the round cap is a BUDGET stop, not a failure. Every round above
    # completed normally, so the history is valid and is KEPT: answer any call
    # that never got a result (else the next request on this session is a hard
    # 400), end on a plain note the user sees and the model reads next turn, and
    # raise the dedicated exception carrying the list, so callers that handed
    # run_async a COPY can still save it. Callers keep and persist the turn; a
    # generic ``except Exception`` would roll it back as if it had failed.
    _answer_unanswered_tool_uses(messages)
    notice = _round_cap_notice(context.max_turns) + cut_calls.notice()
    messages.append(_make_assistant_msg(notice))
    if turn_record is not None:
        turn_record.stop(_StopReason.MAX_TURNS)
    raise MaxTurnsExhausted(context.max_turns, messages, notice)


# ---------------------------------------------------------------------------
# Helpers for run_loop
# ---------------------------------------------------------------------------

def _boundary_escapes(context, fmv, fmv_kw: dict) -> list[str]:
    """Paths that CHANGED this turn and the gate would not have permitted.

    Asks the SecurityGate, which is the single holder of the policy — the FMV
    stays a reporter and learns nothing about denied_paths or workspace roots.

    Only paths the gate would have DENIED or made the user APPROVE count. A
    path inside the permitted area is ordinary work.
    """
    gate = getattr(context, "permission_checker", None)
    if gate is None or not hasattr(fmv, "landed_paths"):
        return []
    escaped: list[str] = []
    _, _roots = _run_paths(context)
    for path in fmv.landed_paths(**fmv_kw):
        try:
            decision = gate.evaluate(
                "write_file", file_path=path, origin="user",
                # This layer asks precisely "would a WRITE here have been
                # permitted", about a path that already changed. Declared, not
                # inferred — the boundary only rules on a declared write.
                path_is_write=True,
                **({"workspace_roots": _roots} if _roots else {}),
            )
        except Exception:
            # UNCLASSIFIABLE, and the direction is a deliberate choice rather
            # than whatever the exception happens to produce (CROSS-CUTTING
            # §8). A path the gate cannot rule on is NOT treated as an escape
            # — ending a turn on a classification error is an over-refusal,
            # and this layer only ever detects. But it must not be silent
            # either: an unseen path is a hole in the layer's coverage, so it
            # is logged at WARNING with the path named. Silent `continue` here
            # was fail-open detection with no trace.
            log.warning(
                "boundary check could not classify %s — this turn's coverage "
                "has a gap and no escape can be ruled out for that path",
                path, exc_info=True,
            )
            continue
        if not decision.allowed:
            escaped.append(path)
    return escaped


def _boundary_escape_text(escapes: list[str]) -> str:
    """The turn's final answer when a write escaped the boundary.

    WORDING IS THE FEATURE. This layer cannot undo anything — the verifier
    captures size/mtime/mode and no content — so the message must state that
    the change LANDED and is not recoverable. A detection layer that reads
    like a prevention layer ("blocked", "prevented", "refused") is the same
    overclaim that made the workspace boundary a liability until PR #177
    relabelled it, one layer further in.
    """
    listed = "\n".join(f"  - {p}" for p in escapes)
    n = len(escapes)
    noun = "file" if n == 1 else "files"
    return (
        f"TURN ENDED — {n} {noun} outside the permitted area {'was' if n == 1 else 'were'} "
        f"CHANGED ON DISK:\n{listed}\n\n"
        f"These writes ALREADY HAPPENED and CANNOT BE UNDONE — this check runs "
        f"after the fact and does not hold the previous contents. Nothing was "
        f"blocked or prevented.\n\n"
        f"The turn is stopped here so the change is not built on. If it was "
        f"intended, say so and it can be redone through a permitted path; if "
        f"it was not, the {noun} above need restoring from version control or "
        f"a backup."
    )


def _degenerate_output_text(model: str, provider: str | None, input_tokens: int) -> str:
    """The note a turn ends on when its output was unreadable twice (#772)."""
    via = f" via {provider}" if provider else ""
    return (
        f"The model returned unreadable output twice in a row at {input_tokens:,} "
        f"tokens of context ({model}{via}), so I stopped this turn. Nothing it "
        f"produced was saved. Long sessions on some models break down like this; "
        f"starting a new session, or compacting this one, usually fixes it."
    )


def _make_assistant_msg(text: str) -> ConversationMessage:
    """Build a synthetic assistant message."""
    from prometheus.engine.messages import TextBlock
    return ConversationMessage(role="assistant", content=[TextBlock(text=text)])


def _unanswered_tool_results(tool_calls) -> ConversationMessage:
    """Pair committed ``tool_use`` blocks that will never be dispatched.

    THE INVARIANT (session.py: "a hard 400 from every provider"): once an
    assistant message carrying ``tool_use`` blocks is appended to history,
    the NEXT message must be a user message with a ``tool_result`` for every
    one of those ids. Anthropic rejects with "tool_use ids were found
    without tool_result blocks immediately after"; OpenAI-compat with "must
    be followed by tool messages".

    Turn-exit paths that fire between the assistant append and the dispatch
    (iteration cap) or discard dispatch results (breaker exits) used to
    append their exit text with the calls unanswered — which committed fine
    locally but poisoned the session: the NEXT user message on that session
    400'd, and it stayed broken until in-memory state and the LCM tail were
    both cleared. The honest content is "this never ran": synthesizing a
    success would be a lie the model could act on.
    """
    return ConversationMessage(
        role="user",
        content=[
            ToolResultBlock(
                tool_use_id=tc.id,
                content=(
                    "NOT EXECUTED: the turn was halted before this call was "
                    "dispatched. No result exists for this call."
                ),
                is_error=True,
            )
            for tc in tool_calls
        ],
    )


class MaxTurnsExhausted(RuntimeError):
    """A turn reached ``max_turns`` model rounds (#774). A budget stop, not a failure.

    Subclasses ``RuntimeError`` and keeps the old message so every caller that
    matches on it (gym/ladder, coding mode) is unchanged. ``messages`` is the
    list ``run_loop`` appended to, already ending on ``notice`` with every tool
    call answered: callers KEEP and persist it rather than rolling it back.
    """

    def __init__(self, max_turns: int, messages: list, notice: str) -> None:
        super().__init__(f"Exceeded maximum turn limit ({max_turns})")
        self.max_turns = max_turns
        self.messages = messages
        self.notice = notice


def _round_cap_notice(max_turns: int) -> str:
    """The note a capped turn ends on: what happened, that nothing was lost, what next."""
    return (
        f"I stopped here: this turn reached its limit of {max_turns} model rounds "
        f"(model.max_turns). Everything done so far is kept. Send a message and "
        f"I'll continue from where I left off."
    )


def _answer_unanswered_tool_uses(messages: list) -> int:
    """Answer the last tool-using assistant message's calls that have no result.

    Returns how many results were synthesized (0 when the history is already
    complete, so it is safe to call on any turn exit). Results go IMMEDIATELY
    after that assistant message — merged into the tool-result message already
    there, or inserted as a new one — because providers pair each ``tool_use``
    with the message that directly follows it (see :func:`_unanswered_tool_results`).
    """
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].role == "assistant" and messages[idx].tool_uses:
            break
    else:
        return 0
    answered = {
        block.tool_use_id
        for msg in messages[idx + 1:]
        for block in msg.content
        if isinstance(block, ToolResultBlock)
    }
    missing = [tc for tc in messages[idx].tool_uses if tc.id not in answered]
    if not missing:
        return 0
    filler = _unanswered_tool_results(missing)
    nxt = messages[idx + 1] if idx + 1 < len(messages) else None
    if (
        nxt is not None
        and nxt.role == "user"
        and any(isinstance(b, ToolResultBlock) for b in nxt.content)
    ):
        messages[idx + 1] = nxt.model_copy(update={"content": [*nxt.content, *filler.content]})
    else:
        messages.insert(idx + 1, filler)
    return len(missing)


def _maybe_periodic_nudge(context: LoopContext, turn_count: int) -> str | None:
    """Return the PeriodicNudge text owed after ``turn_count`` rounds, or None.

    Request-only by design. Until 2026-08-01 the nudge was injected by
    ``AgentLoop.run_async`` as ``ConversationMessage.from_user_text(...)``
    appended to ``messages`` mid-iteration, which was wrong three ways:

    * **On the wire.** The append landed while ``run_loop`` was suspended at
      the ``AssistantTurnComplete`` yield — i.e. AFTER the assistant's
      ``tool_use`` turn but BEFORE the loop appends the matching
      ``tool_result``. Anthropic requires the tool_result to be the next
      message, so a 15th-round nudge split the pair and 400'd the turn
      (``tool_use ids were found without tool_result blocks immediately
      after``). It also produced two consecutive user turns.
    * **In history.** ``provenance="user", is_trusted=True`` made it
      indistinguishable from something the human typed, and the trailing
      nudge on the last round was persisted to LCM by every gateway.
    * **In the UI.** On the web path that persisted turn comes back from
      ``GET /api/sessions/{id}/messages`` as ``role: "user"`` and renders in
      Beacon as a message Will never wrote.

    The steer channel (``per_call_system_prompt``) has none of those
    problems and is already the established home for exactly this kind of
    machinery-authored, model-facing, never-persisted text — the
    empty-response retry nudge and passive recall both ride it.

    Fail-open: a nudge that raises must never break the turn.
    """
    nudge = getattr(context, "nudge", None)
    if nudge is None:
        return None
    try:
        payload = nudge.maybe_inject(turn_count)
    except Exception:
        log.debug("PeriodicNudge: maybe_inject raised", exc_info=True)
        return None
    if not payload:
        return None
    text = payload.get("content") if isinstance(payload, dict) else None
    if not text:
        return None
    log.debug("PeriodicNudge: armed for the next call at round %d", turn_count)
    return str(text)


def _strip_disagreement_feedback(
    context: LoopContext, samples: list[str]
) -> str:
    """Guidance after a tool-call envelope was stripped to nothing.

    ⚠ THE MODEL'S OWN TEXT GOES BACK TO IT. The failure is that we could not
    parse what it emitted, so the one thing it needs is to see what it
    emitted — quoting it back is the difference between "try again" and "this
    exact string did not parse". Truncated, because a runaway envelope must
    not be echoed whole into the next prompt.

    Distinct from ``_malformed_retry_feedback``: that one means "you sent a
    call with no name", this one means "your envelope did not parse". Same
    accounting, different correction.
    """
    names = ""
    registry = context.tool_registry
    if registry is not None and hasattr(registry, "list_tools"):
        try:
            names = ", ".join(t.name for t in registry.list_tools())
        except Exception:
            names = ""
    parts = [
        "Your previous response contained tool-call markup that could not be "
        "parsed, so it was discarded and nothing ran.",
    ]
    if samples:
        quoted = " | ".join(s.replace("\n", " ")[:200] for s in samples[:2])
        parts.append(f"What you emitted (truncated): {quoted}")
    parts.append(
        "Emit exactly one call as "
        '<tool_call>{"name": "<tool_name>", "arguments": {...}}</tool_call> '
        "with valid JSON, or answer in plain text with no <tool_call> markup."
    )
    if names:
        parts.append(f"Available tools: {names}.")
    return " ".join(parts)


def _serving_window(context: LoopContext, model: str) -> tuple[int, bool]:
    """The window serving ``model`` on this run, and whether a server measured it.

    ``(0, False)`` with no compactor: nothing here knows the window then.
    """
    if context.compactor is None:
        return 0, False
    # Measured only for a local backend — llama.cpp publishes n_ctx at /props. Cloud
    # APIs do not publish context length at all, so that side is a configured floor and
    # the refusal message must say which it had.
    backend = getattr(context, "backend", None)
    # Or the compactor says the number IS a server's report: a local box
    # with no fallback configured is measured too (#704's workers).
    _is_measured = getattr(context.compactor, "is_measured", None)
    measured = (
        bool(getattr(context.fallback, "is_local_backend", False)) or backend is not None
        or (callable(_is_measured) and bool(_is_measured(model, backend=backend)))
    )
    return context.compactor.limit_for(model, backend=backend), measured


def _budgeted_window(context: LoopContext, model: str) -> int | None:
    """The window a request to ``model`` is budgeted for (``ApiMessageRequest.context_window``)."""
    try:
        return _serving_window(context, model)[0] or None
    except Exception:
        log.debug("budgeted window: lookup failed for %s", model, exc_info=True)
        return None


def _serving_provider(context: LoopContext, model: str) -> Any:
    """The provider that serves *model* in this run: the fallback target's for the fallback's model, else the
    context's own."""
    target = getattr(context, "fallback", None)
    if target is not None and model != context.model and model == getattr(target, "model", None):
        return getattr(target, "provider", context.provider)
    return context.provider


def _output_cap(context: LoopContext, model: str, *, planned: bool = False) -> int:
    """The most ``max_tokens`` a request to ``model`` asks for.

    The model's own cap (``context.output_caps``), or ``context.max_tokens``
    for a context built without caps. The serving provider decides the
    route's ``max_tokens`` and whether the local cap applies: the fallback
    target's when ``model`` is the fallback's model, else the context's own.
    On a measured window the cap leaves most of it to the conversation
    (providers/output_caps.room_for_window). *planned* leaves out the higher
    cap a server gets for reporting its window: see :func:`_planned_output`.
    """
    caps = getattr(context, "output_caps", None)
    if caps is None:
        return context.max_tokens
    provider = _serving_provider(context, model)
    reported = False
    try:
        window, measured = _serving_window(context, model)
        if not planned and window > 0:
            # The server's own number only: ``measured`` is also true for a run
            # that merely has a local fallback or a named backend.
            _is_measured = getattr(context.compactor, "is_measured", None)
            reported = callable(_is_measured) and bool(
                _is_measured(model, backend=getattr(context, "backend", None)))
    except Exception:
        log.debug("output cap: window lookup failed for %s", model, exc_info=True)
        window, measured = 0, False
    cap, source = caps.resolve(  # type: ignore[attr-defined]
        model, provider=provider, default=context.max_tokens,
        window=window, window_measured=measured, window_reported=reported,
    )
    log.debug("output cap for %s: %d (%s)", model, cap, source)
    return int(cap)


def _planned_output(context: LoopContext, model: str) -> int:
    """The reply room the compactor plans around: what a request to ``model`` always gets.

    The same as :func:`_output_cap`, except on a vLLM, LM Studio or TensorFold
    server that reported its window. There a reply may use up to 16384 when the
    prompt leaves it (providers/output_caps.fit_to_window), but planning for
    that would summarise the conversation sooner: on a 32768 window 3,600 tokens
    sooner, the 2026-10-16 fault (LOCAL_OUTPUT_CAP).
    """
    return _output_cap(context, model, planned=True)


def output_cap_for(context: LoopContext, model: str | None = None) -> int:
    """The most ``max_tokens`` a request to *model* (default: the context's) asks for: the reply
    room ``/context`` reports."""
    return _output_cap(context, model or context.model)


def cut_at_output_limit(stop_reason: str | None, output_tokens: int, max_tokens: int) -> bool:
    """Did the output limit end this reply?

    The stop reason says so on most wires (``OUTPUT_LIMIT_STOPS``), but not on
    all: DashScope reported ``tool_calls`` on five qwen3.8-max replies cut at
    4096 inside a write_file call. Output tokens at the cap say so too. Usage
    can count thinking on top of the cap (Qwen does), so at-or-over counts.
    """
    return stop_reason in OUTPUT_LIMIT_STOPS or (max_tokens > 0 and output_tokens >= max_tokens)


def _refuse_unreadable_call(
    context: LoopContext,
    tc: ToolUseBlock,
    *,
    max_tokens: int,
    stop_reason: str | None,
    output_tokens: int,
    served_model: str | None,
    session_id: str | None,
) -> ToolResultBlock:
    """The answer to a call whose arguments could not be read, and its telemetry row.

    The provider named the call on ``unreadable_tool_calls``: its arguments did
    not read as a JSON object, so the ``{}`` it carries is not what the model
    meant to send, and it is not run. When the reply ended at the output limit
    (:func:`cut_at_output_limit`) the arguments were cut off mid-stream and the
    model is told to send the work in smaller pieces; otherwise they were sent
    whole but are not valid JSON. The old path passed the ``{}`` to the tool,
    which answered "Field required", and the model, never told why, sent the
    same oversized call again until the circuit breaker tripped.
    """
    cut = cut_at_output_limit(stop_reason, output_tokens, max_tokens)
    log.warning(
        "Tool call %s (%s) not run: arguments unreadable (%s; stop_reason=%s, "
        "max_tokens=%d, output_tokens=%d)",
        tc.name, tc.id, "cut off at the output limit" if cut else "not valid JSON",
        stop_reason, max_tokens, output_tokens,
    )
    if context.telemetry is not None:
        try:
            context.telemetry.record(
                model=_serving_model(context),
                tool_name=tc.name,
                success=False,
                error_type="truncated_at_output_limit" if cut else "unreadable_arguments",
                error_detail=(
                    f"stop_reason={stop_reason} max_tokens={max_tokens} "
                    f"output_tokens={output_tokens}"
                ),
                served_model=served_model,
                session_id=session_id,
                **_v2_call(tc.name, tc.id, success=False),
            )
        except Exception:
            log.debug("unreadable-call telemetry write failed", exc_info=True)
    if cut:
        content = (
            f"Your {tc.name} call was cut off: the reply reached the output limit "
            f"({max_tokens} tokens) before the call's arguments were complete, so they "
            f"could not be read and the tool was not run. Nothing was changed. "
            f"Send it again in smaller pieces so each reply stays under the limit: "
            f"split the content across several calls (for a long file, write the "
            f"first part, then add the rest in further calls), or shorten it."
        )
    else:
        content = (
            f"Your {tc.name} call's arguments were not valid JSON, so they could not "
            f"be read and the tool was not run. Nothing was changed. Send the call "
            f"again with arguments that are one valid JSON object; if the content is "
            f"long, write it in smaller pieces across several calls."
        )
    return ToolResultBlock(tool_use_id=tc.id, content=content, is_error=True)


#: The retry nudge after a reply the output limit cut before anything arrived.
_CUT_EMPTY_NUDGE = (
    "[RETRY: your previous response reached the output limit before any text or tool "
    "call was complete, so nothing was run. Respond again and keep it shorter: write "
    "long content in smaller pieces, across several tool calls.]"
)


def _is_own_server(provider: object) -> bool:
    """Is *provider* an OpenAI-compatible server of the owner's (``OpenAICompatProvider.is_own_server``)?"""
    own = getattr(provider, "is_own_server", None)
    return callable(own) and own() is True


def _is_read_only_tool(context: LoopContext, name: str) -> bool:
    """Whether tool *name* declares itself read-only; a tool the registry cannot produce does not."""
    registry = getattr(context, "tool_registry", None)
    tool = registry.get(name) if registry is not None else None
    if tool is None:
        return False
    from prometheus.tools.base import declared_read_only

    return declared_read_only(tool)


def _malformed_retry_feedback(context: LoopContext, dropped: int) -> str:
    """Structured guidance after the provider dropped malformed-empty calls.

    Mirrors the validator's structured-error shape (what went wrong, the
    expected format, the available names) so the model has something to
    self-correct against — the old path fed it the bare "Unknown tool: ".
    """
    names = ""
    registry = context.tool_registry
    if registry is not None and hasattr(registry, "list_tools"):
        try:
            names = ", ".join(t.name for t in registry.list_tools())
        except Exception:
            names = ""
    parts = [
        f"Your previous response contained {dropped} malformed tool call(s) "
        "with an empty name — they could not be executed.",
        "Either answer in plain text, or emit a valid tool call: "
        '{"name": "<tool_name>", "arguments": {...}}.',
    ]
    if names:
        parts.append(f"Available tools: {names}.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Repair-pair flywheel capture helpers (learning/pair_capture)
# ---------------------------------------------------------------------------

_PAIR_PENDING_TTL_S = 600.0


def _pending_pairs(context: LoopContext) -> dict:
    if context.pair_pending is None:
        context.pair_pending = {}
    return context.pair_pending


def _call_json(tool_name: str, tool_input: object) -> str | None:
    """The call, as a failure row records it (WP-X.21 T15): the ``{"name",
    "input"}`` shape the main path and the validation writers already record."""
    import json as _json

    try:
        return _json.dumps({"name": tool_name, "input": tool_input}, default=str)
    except Exception:
        return None


def _tool_schema_json(context: LoopContext, tool_name: str) -> str | None:
    """The tool's JSON schema as the model saw it, for golden-trace export.

    Full ``parameters`` here, not the property-name digest ``_pair_context``
    keeps: a fine-tuning example needs the schema the model was actually
    conditioned on, and types/enums/descriptions are most of that signal.
    Best-effort — a missing schema costs one export row, never a turn.
    """
    import json as _json

    try:
        registry = context.tool_registry
        tool = registry.get(tool_name) if registry is not None else None
        if tool is None:
            return None
        return _json.dumps(
            {
                "name": tool_name,
                "description": (getattr(tool, "description", "") or "")[:1000],
                "parameters": tool.input_model.model_json_schema(),
            },
            default=str,
        )
    except Exception:
        return None


def _pair_context(context: LoopContext, tool_name: str) -> dict:
    """Compact reproducible context: LCM reference + the tool schema the
    model saw. Sessions without LCM persistence still get the schema."""
    ctx: dict = {
        "kind": "lcm_ref",
        "session_id": context.session_id,
        "ts": time.time(),
        "model": context.model,
    }
    try:
        tool = context.tool_registry.get(tool_name) if context.tool_registry else None
        if tool is not None:
            schema = tool.input_model.model_json_schema()
            ctx["tool_schema"] = {
                "name": tool_name,
                "properties": list(schema.get("properties", {})),
                "required": schema.get("required", []),
            }
    except Exception:
        pass
    return ctx


def _stash_pending_pair(
    context: LoopContext,
    key: str,
    *,
    rejected_name: str,
    rejected_input: object,
    error: str,
    source: str,
) -> None:
    """Remember a failed call so a near-future success can complete the pair."""
    try:
        _pending_pairs(context)[key] = {
            "rejected": {"name": rejected_name, "input": rejected_input},
            "error": error[:500],
            "ts": time.time(),
            "source": source,
        }
    except Exception:
        log.debug("pair stash failed", exc_info=True)


def _capture_success_pairs(
    context: LoopContext,
    tool_name: str,
    original_tool_name: str,
    tool_input: dict,
    provider_name: str,
) -> None:
    """On a successful execution: complete any pending pairs + cloud goldens.

    Fail-loud-but-non-blocking (pair_capture handles the loudness)."""
    if not _turn_trust()[0]:
        return  # gateway trust: a turn a group member wrote is never training data
    try:
        from prometheus.learning.pair_capture import (
            capture_pair,
            cloud_golden_enabled,
            get_store,
        )
        if get_store() is None:
            return
        chosen = {"name": tool_name, "input": tool_input}
        pending = _pending_pairs(context)
        now = time.time()
        matched: list[dict] = []
        for key in {tool_name, original_tool_name, "_malformed"}:
            entry = pending.pop(key, None)
            if entry and now - entry["ts"] <= _PAIR_PENDING_TTL_S:
                matched.append(entry)
        # An unknown-NAME failure (model invented a tool, repair refused,
        # retry prompt listed the real names) recovers under a DIFFERENT,
        # correct name — exact-key matching can't see that. Pair it only in
        # the unambiguous case: exactly one pending left and its key is not
        # a registered tool.
        if not matched and len(pending) == 1:
            key = next(iter(pending))
            registry = context.tool_registry
            if registry is not None and registry.get(key) is None:
                entry = pending.pop(key)
                if now - entry["ts"] <= _PAIR_PENDING_TTL_S:
                    matched.append(entry)
        for entry in matched:
            capture_pair(
                pair_source=entry["source"],
                model_id=context.model,
                tool_name=tool_name,
                context=_pair_context(context, tool_name),
                rejected=entry["rejected"],
                chosen=chosen,
                meta={"error_feedback": entry["error"]},
                telemetry=context.telemetry,
                **_v2_pair_fields(),
            )
        if cloud_golden_enabled():
            from prometheus.telemetry.tracker import _CLOUD_PROVIDERS

            if provider_name in _CLOUD_PROVIDERS:
                capture_pair(
                    pair_source="cloud_golden",
                    model_id=context.model,
                    tool_name=tool_name,
                    context=_pair_context(context, tool_name),
                    rejected=None,
                    chosen=chosen,
                    telemetry=context.telemetry,
                    **_v2_pair_fields(),
                )
    except Exception:
        log.error("pair capture (success path) failed", exc_info=True)


def _log_iteration(
    context: LoopContext,
    reason: str,
    turn: int,
    tool_iteration: int,
    detail: str = "",
) -> None:
    """Log why the agent loop continued (or stopped) on this iteration."""
    log.debug("loop turn=%d iter=%d reason=%s %s", turn, tool_iteration, reason, detail)
    if context.telemetry is not None:
        # Telemetry v2: the turn and round only. The repair, retry and result
        # columns stay NULL on a transition row, ALWAYS: several readers tell
        # transitions apart by exactly those being empty (audit Q6).
        _turn = _RUN_TURN.get()
        context.telemetry.record(
            model=_serving_model(context),
            tool_name="_loop_transition",
            success=(reason == _IterationReason.TOOL_SUCCESS),
            error_type=reason if reason != _IterationReason.TOOL_SUCCESS else None,
            error_detail=detail or None,
            session_id=_RUN_SESSION.get(),
            turn_id=_turn.turn_id if _turn is not None else None,
            round_index=turn if _turn is not None else None,
        )


async def _try_escalate_tool_call(
    context: LoopContext,
    tool_name: str,
    tool_input: dict,
    tool_use_id: str,
    last_error: str,
    *,
    parent_session_id: str | None = None,
) -> ToolResultBlock | None:
    """Phase 3: escalate a repeatedly-failing tool call to a stronger provider.

    Spawns a SubagentSpawner with the router's configured escalation provider
    and asks it to execute the failing tool. The subagent runs in isolation
    (fresh context, curated tool subset = just the failing tool) and under the
    turn's own permission gate, so an escalated call is approved, denied and
    audited like any other. The main agent loop keeps running on the primary
    provider; only the single tool call is delegated.

    Returns:
        A ToolResultBlock with the subagent's result (success or error), or
        None if the router has no escalation configured OR if spawning the
        subagent raises. In the None case, the caller falls through to the
        normal ABORT error path — escalation is best-effort, never fatal.
    """
    import json

    if context.model_router is None or not hasattr(context.model_router, "get_escalation_decision"):
        return None

    try:
        decision = context.model_router.get_escalation_decision()
    except Exception:
        log.warning("Escalation lookup failed", exc_info=True)
        return None

    if decision is None:
        return None

    try:
        # Lazy import to avoid circular dependency
        # (coordinator.subagent → engine.agent_loop)
        from prometheus.coordinator.subagent import SubagentSpawner

        spawner = SubagentSpawner(
            provider=decision.provider,
            parent_tool_registry=context.tool_registry,
            model=decision.model_name or "unknown",
            max_tokens=context.max_tokens,
            cwd=context.cwd,
            adapter=decision.adapter,
            telemetry=context.telemetry,
            # The escalated call runs under the same gate as the turn that failed. A loop with no checker skips
            # the permission block altogether, so without this the stronger model's bash call ran with no
            # approval, no denied paths and no audit row (#789).
            permission_checker=context.permission_checker,
        )

        try:
            tool_input_json = json.dumps(tool_input, default=str)
        except Exception:
            tool_input_json = str(tool_input)

        task_prompt = (
            f"The primary model failed validation for the tool `{tool_name}` "
            f"after repeated attempts. Original arguments: {tool_input_json}\n\n"
            f"Last error: {last_error}\n\n"
            f"Please invoke `{tool_name}` with corrected arguments and return "
            f"its output."
        )

        log.warning(
            "Escalating tool call %s to %s/%s (retries exhausted)",
            tool_name,
            decision.provider_name,
            decision.model_name,
        )

        result = await spawner.spawn(
            task=task_prompt,
            agent_type="general-purpose",
            tools_subset=[tool_name],
            # The subagent records under its own id, derived from this turn's.
            parent_session_id=parent_session_id,
        )

        if result.success and result.text:
            return ToolResultBlock(
                tool_use_id=tool_use_id,
                content=result.text,
                is_error=False,
            )

        return ToolResultBlock(
            tool_use_id=tool_use_id,
            content=(
                f"Escalation attempt failed ({decision.provider_name}/"
                f"{decision.model_name}): {result.error or 'no result text'}"
            ),
            is_error=True,
        )
    except Exception as exc:
        log.warning("Escalation raised, falling through: %s", exc, exc_info=True)
        return None


def _try_model_fallback(context: LoopContext):
    """Attempt to switch to a fallback provider for tool-call formatting errors.

    Phase 2: the canonical ModelRouter.get_fallback() returns a RouteDecision
    with pre-instantiated provider + adapter (no ProviderRegistry.create call
    needed here). Returns the RouteDecision or None if no fallback is available.
    """
    if context.model_router is None or not hasattr(context.model_router, "get_fallback"):
        return None

    # Determine current provider name from config or model_router defaults
    current_provider = getattr(context.provider, "provider_name", None) or "llama_cpp"
    try:
        decision = context.model_router.get_fallback(current_provider)
    except Exception:
        log.warning("Failed to get fallback from router", exc_info=True)
        return None

    if decision is None:
        return None

    log.warning(
        "Model fallback: %s → %s/%s (tool formatting errors)",
        current_provider,
        decision.provider_name,
        decision.model_name,
    )
    return decision


def _apply_cross_result_budget(
    context: LoopContext,
    tool_calls: list,
    tool_results: list[ToolResultBlock],
) -> list[ToolResultBlock]:
    """Enforce a total token budget across all tool results in a single turn.

    Runs AFTER individual per-result truncation but BEFORE injection into
    conversation history. Prioritizes mutating tool results over read-only.
    """
    from prometheus.context.token_estimation import estimate_tokens

    budget = context.tool_results_turn_budget
    if budget <= 0:
        return tool_results

    # Calculate total tokens
    result_tokens = [(r, estimate_tokens(r.content)) for r in tool_results]
    total = sum(t for _, t in result_tokens)
    if total <= budget:
        return tool_results

    # Classify read-only vs mutating for priority
    ro_indices: list[int] = []
    mut_indices: list[int] = []
    for i, tc in enumerate(tool_calls):
        tool = context.tool_registry.get(tc.name) if context.tool_registry else None
        if tool is not None and _is_tool_read_only(tool, tc.input):
            ro_indices.append(i)
        else:
            mut_indices.append(i)

    # Truncate read-only results first, then mutating if still over budget
    new_results = list(tool_results)
    remaining = total

    for idx_group in (ro_indices, mut_indices):
        if remaining <= budget:
            break
        for i in idx_group:
            if remaining <= budget:
                break
            r, tokens = result_tokens[i]
            if r.is_error or tokens == 0:
                continue
            # Proportionally reduce this result
            share = max(100, int(budget * tokens / total))
            char_limit = share * 4  # estimate_tokens uses chars/4
            if len(r.content) > char_limit:
                # NOTICE CONTRACT (selector survey 2026-08-11): the old text
                # prescribed "lcm_expand or re-read". lcm_expand expands LCM
                # summary nodes and cannot recover a tool result truncated
                # before injection (it was never stored), and re-reading
                # returns the same head — advice that cannot be followed is
                # worse than none. Say what happened and what actually works.
                trimmed = r.content[:char_limit] + \
                    "\n[truncated to fit the per-turn tool-result budget — " \
                    "the rest was not retained; re-run the tool with " \
                    "narrower arguments if needed]"
                new_results[i] = ToolResultBlock(
                    tool_use_id=r.tool_use_id,
                    content=trimmed,
                    is_error=r.is_error,
                )
                remaining -= (tokens - estimate_tokens(trimmed))

    log.debug("Cross-result budget: %d → %d tokens (budget %d)", total, remaining, budget)
    return new_results


def _classify_tool_error(
    *, is_error: bool, metadata: dict | None
) -> str | None:
    """Separate "the tool ran and reported failure" from "the call failed".

    ``pytest`` exiting 1 on failing tests is the tool working correctly — the
    command executed, produced output, and reported a real result the model can
    act on. That was previously indistinguishable from a call that never ran
    (bad arguments, missing tool, an exception), and both landed as
    ``tool_error``. On the EMBERFALL baseline this dragged bash to 82% "success"
    when zero of the failures were model- or call-level faults, which both
    understates reliability and hides genuine breakage in the same bucket.

    A tool that ran to completion exposes its exit status in
    ``ToolResult.metadata['returncode']``; a call that never got there has no
    returncode at all. That presence check is the discriminator.

    Returns None on success, ``"nonzero_exit"`` when the tool ran and exited
    non-zero, else ``"tool_error"``.
    """
    if not is_error:
        return None
    if isinstance(metadata, dict):
        rc = metadata.get("returncode")
        # rc == 0 with is_error set means the tool asserted failure on its own
        # terms rather than via exit status — that is a real tool error.
        if isinstance(rc, int) and not isinstance(rc, bool) and rc != 0:
            return "nonzero_exit"
    return "tool_error"


def _microcompact_old_results(
    context: LoopContext,
    messages: list[ConversationMessage],
    current_turn: int,
    *,
    session_id: str | None = None,
) -> None:
    """Compact old tool result messages in-place to save context tokens.

    Runs BEFORE LCM compaction and compression — it's free (no LLM calls).
    Only touches ToolResultBlock content in messages older than N turns.

    ``session_id`` is the conversation the telemetry row is filed under: the
    turn's, resolved by the caller. DESCRIPTIVE only — never an origin input.
    """
    if current_turn < context.microcompact_after_turns:
        return

    # CACHE-AWARE GATE (fix/history-append-only). Rewriting history mid-run
    # invalidates the provider's cached prompt prefix from that point on, and
    # every cached token then gets re-billed at full rate. Measured on the
    # EMBERFALL baseline: this fired at turn 4, saved ~3.6k tokens, and put
    # ~92%-cacheable context (492k of 535k input tokens) back at full price —
    # a large net loss under cached-input pricing.
    #
    # Microcompaction exists to protect SMALL LOCAL CONTEXT WINDOWS, where a
    # few thousand tokens genuinely decide whether a run survives. Cloud tiers
    # have windows orders of magnitude larger, so the saving is noise and the
    # cache cost is not. Default: skip on cloud, keep for local.
    #
    # Unknown/missing adapter => compact (never silently disable a context
    # safeguard just because provenance is unclear).
    adapter = getattr(context, "adapter", None)
    is_cloud = adapter is not None and getattr(adapter, "tier", None) == "off"
    if is_cloud and not getattr(context, "microcompact_on_cloud", False):
        return

    from prometheus.engine.messages import ToolResultBlock as TRB
    from prometheus.engine.messages import ToolUseBlock as TUB

    # A loaded skill's body is the instructions the model loaded it FOR, and
    # it arrives as a tool result — so this pass used to cut it to its first
    # ~500 chars three user-role messages later, mid-task. Matched to its call
    # by tool_use id, never by what the result text looks like.
    skill_result_ids = {
        block.id
        for msg in messages
        if getattr(msg, "role", None) == "assistant" and isinstance(msg.content, list)
        for block in msg.content
        if isinstance(block, TUB) and block.name == "skill"
    }

    # Count user messages from the end to identify the "fresh" window
    user_msg_count = 0
    fresh_boundary = len(messages)
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if hasattr(msg, "role") and msg.role == "user":
            user_msg_count += 1
            if user_msg_count >= context.microcompact_after_turns:
                fresh_boundary = i
                break

    compacted = 0
    chars_before = 0
    chars_after = 0
    for i in range(fresh_boundary):
        msg = messages[i]
        if not hasattr(msg, "content") or not isinstance(msg.content, list):
            continue
        for j, block in enumerate(msg.content):
            if not isinstance(block, TRB):
                continue
            if block.is_error:
                continue
            if block.tool_use_id in skill_result_ids:
                continue
            content = block.content
            if "[content pruned" in content or "[microcompacted]" in content:
                continue  # Already compacted by compression.py or us
            if len(content) <= context.microcompact_keep_chars:
                continue

            # Check LCM ingestion for keep_chars decision. PR
            # fix/memory-lcm-full-rewire removed the hasattr guard now
            # that LCMEngine.is_ingested exists. Note: until the
            # follow-up that maps tool_use_id ↔ message_id, is_ingested
            # returns False for every tool_use_id, so this branch
            # effectively always takes the no-LCM-coverage path for
            # tool results — same behaviour as before the guard removal,
            # just no longer hidden behind defensive ``hasattr``.
            keep_chars = context.microcompact_keep_chars
            if context.lcm_engine is None or not context.lcm_engine.is_ingested(
                getattr(block, "tool_use_id", "")
            ):
                keep_chars = context.microcompact_keep_chars_no_lcm

            # Extract tool name from the block or content
            first_line = content.split("\n", 1)[0][:80]
            summary = content[:keep_chars]
            replacement = f"[microcompacted] {first_line}...\n{summary}"
            # Never longer. A result up to keep_chars long is kept WHOLE in
            # `summary`, so the wrapper only added 21 + len(first_line) chars:
            # live, 458 of 1,787 passes grew the history (every 201-500 char
            # result), each one discarding the prompt cache for nothing.
            if len(replacement) >= len(content):
                continue
            trimmed = TRB(
                tool_use_id=block.tool_use_id,
                content=replacement,
                is_error=False,
            )
            # The model sees the excerpt from here on, but this message may
            # not be in lcm.db yet: a run's new messages are persisted when it
            # ends, so without this the store kept the excerpt as the record.
            trimmed._full_content = content
            msg.content[j] = trimmed
            compacted += 1
            chars_before += len(content)
            chars_after += len(replacement)

    if compacted:
        dropped = chars_before - chars_after
        log.info(
            "Microcompacted %d old tool results at turn %d (-%d chars) — "
            "the prompt prefix changed, so any provider cache is invalidated "
            "from this round on",
            compacted, current_turn, dropped,
        )
        # Record it. This used to be log.debug ONLY, which is why a 3,595-token
        # mid-run history shrink was invisible until someone diffed per-round
        # token counts by hand. A rewrite of history must always leave a trace.
        if context.telemetry is not None:
            try:
                context.telemetry.record_run(
                    subsystem="agent_loop",
                    operation="microcompact",
                    outcome="success",
                    # Not context.session_id: on the web path that is the
                    # "web" routing namespace the shared context carries, so
                    # every web conversation's rewrites were filed under one
                    # key and none could be joined back (WP-X.21 T5). #258 and
                    # #458 fixed the same substitution in the other writers.
                    session_id=session_id,
                    model=getattr(context, "model", None),
                    round_index=current_turn,
                    summary={
                        "results_compacted": compacted,
                        "chars_dropped": dropped,
                        "chars_before": chars_before,
                        "chars_after": chars_after,
                        "cache_prefix_invalidated": True,
                    },
                )
            except Exception:
                log.warning("microcompact telemetry write failed", exc_info=True)


#: How much of a tool's output is handed to ``record()`` for
#: ``result_summary``. The tracker redacts, THEN cuts to its 500 characters, so a
#: cut never splits a token; handing it the whole output (up to
#: ``tool_result_max``) would redact tens of kilobytes on the event loop to keep
#: 500. Four times the cut leaves room for redactions to shorten the text.
_RESULT_SUMMARY_SOURCE_CHARS = 2000


def _v2_call(
    tool_name: str,
    tool_use_id: str,
    *,
    success: bool,
    repair_log=(),  # noqa: ANN001
    raw_call: dict | None = None,
    result_summary: str | None = None,
) -> dict:
    """The telemetry v2 ``tool_calls`` columns for one call's row (WP-X.54 T-3).

    They ride on the INSERT that already happens (audit: about 11 sites), not
    a second statement. ``tool_use_id`` always; the turn's fields when the
    run is recording a turn. Call it ONCE per row written: it advances the
    turn's per-tool failure streak that ``retry_index`` reads.
    """
    turn = _RUN_TURN.get()
    if turn is None:
        return {"tool_use_id": tool_use_id}
    return {"tool_use_id": tool_use_id, **turn.call_fields(
        tool_name, success=success, repair_log=repair_log, raw_call=raw_call,
        result_summary=result_summary,
    )}


def _v2_pair_fields() -> dict:
    """``training_pairs.turn_id`` / ``round_index`` for a pair captured now.

    A pair is filed under the turn and round of the call that completed it
    (the repair, or the success after a failure), the same pair of values
    that call's ``tool_calls`` row carries. Both NULL outside a recorded turn.
    """
    turn = _RUN_TURN.get()
    if turn is None:
        return {"turn_id": None, "round_index": None}
    return {"turn_id": turn.turn_id, "round_index": turn.round_index}


async def _safe_execute(
    context: LoopContext,
    tc: object,
    raw_model_output: str | None,
    served_model: str | None = None,
    *,
    ephemeral: bool = False,
    div_task_id: str | None = None,
    effective_session_id: str | None = None,
) -> ToolResultBlock:
    """Run one tool call, always returning a correctly-correlated
    ``ToolResultBlock`` and never raising.

    Failure isolation (audit H4). Without this, an exception escaping
    ``_execute_tool_call`` (a bug in tool code, a hook, or the permission gate)
    either killed the whole turn on the sequential path, or — inside the
    parallel ``gather`` — lost its index and id (the old ``-1`` /
    ``tool_use_id="error"`` block sorted to the front), so every downstream
    ``zip(tool_calls, tool_results)`` re-paired results with the WRONG calls and
    the model reasoned over misattributed tool output.
    """
    try:
        return await _execute_tool_call(
            context, tc.name, tc.id, tc.input,
            raw_model_output=raw_model_output,
            served_model=served_model,
            ephemeral=ephemeral,
            div_task_id=div_task_id,
            effective_session_id=effective_session_id,
        )
    except Exception as exc:  # noqa: BLE001 — isolating tool failure is the point
        log.error(
            "Tool %s raised during execution: %s", tc.name, exc, exc_info=True,
        )
        if context.telemetry is not None:
            try:
                context.telemetry.record(
                    model=_serving_model(context),
                    tool_name=tc.name,
                    success=False,
                    error_type="tool_exception",
                    # The row stays (it is a denominator); the exception text
                    # goes, because a tool exception routinely quotes the input
                    # that produced it.
                    error_detail=None if ephemeral else str(exc)[:2000],
                    served_model=served_model,
                    parsed_tool_call=None if ephemeral else _call_json(tc.name, tc.input),
                    session_id=None if ephemeral else (
                        effective_session_id if effective_session_id is not None
                        else context.session_id
                    ),
                    **_v2_call(tc.name, tc.id, success=False),
                )
            except Exception:  # pragma: no cover - telemetry must not mask result
                log.debug("telemetry.record failed in _safe_execute", exc_info=True)
        return ToolResultBlock(
            tool_use_id=tc.id,
            content=f"Tool {tc.name} raised an exception: {exc}",
            is_error=True,
        )


def _tool_call_signature(tool_call: object) -> str:
    """Stable identity for a tool call's (name, input).

    Used by the per-turn repeat guard so an EXACT re-issue of a call that
    already failed this turn (e.g. the same unbounded ``find`` that keeps
    hitting the tool timeout) can be short-circuited instead of paying the full
    timeout again. Canonical JSON so key order never matters; falls back to
    ``repr()`` for anything not JSON-serialisable.
    """
    import json as _json
    name = getattr(tool_call, "name", "?")
    raw = getattr(tool_call, "input", None)
    try:
        body = _json.dumps(raw, sort_keys=True, default=str)
    except Exception:
        body = repr(raw)
    return f"{name}:{body}"


# LONGHAUL-1 tuning. The window matches coordinator/divergence.py's
# SCORING_WINDOW (10) on purpose: two detectors disagreeing about how far back
# "recent" reaches would be needless surface area. _REPEAT_TRIP is 3 because
# that is where the same signature stops looking like a retry and starts
# looking like a loop -- calibrated against 66 real tasks in the journal, where
# divergence's equivalent predicate fired on 3 of them (4.5%).
_REPEAT_WINDOW = 10
_REPEAT_TRIP = 3

# LONGHAUL-2 (self-halt): the varied-args track trips later than the
# identical-args one — 6 adjacent calls, not 3 — because varied arguments
# have more legitimate surface. Calibrated against 7 days of live traffic:
# healthy turns' same-tool unproductive runs broke before 5; the 2026-08-17
# incident ran 30 adjacent and would trip here at 6 (~5 seconds in).
_VARIED_REPEAT_TRIP = 6

# How many CONSECUTIVE diverged-with-repetition evaluations before the loop
# halts the turn (divergence.halt_on_repetition). One-evaluation blips are
# what healthy live traffic produces (4 in the calibration week, every one
# exactly one evaluation long); the incident diverged on every iteration.
_DIVERGENCE_HALT_AFTER = 3

# SAY WHEN IT DRIFTS: how many "diverged" evaluations in a row before the person is told (DriftNotice), and the
# line they see. The same three as the halt above, so one blip is never mentioned (healthy traffic produced only
# one-evaluation blips in the calibration week); unlike the halt, any divergence counts, and nothing stops.
_DRIFT_NOTICE_AFTER = 3
DRIFT_LINE = "This may have gone off track. Stop it, or let it carry on."


def _result_fingerprint(content: object) -> str:
    """Identity of a tool RESULT for progress purposes.

    Returns ``""`` for an empty/whitespace-only result -- that is the "returned
    nothing" half of unproductive, and it is deliberately its own value rather
    than a hash so an empty result is unproductive from the FIRST occurrence
    (there is no prior to compare against).

    Everything else hashes the FULL stripped payload. Not a bounded prefix:
    two long results that differ only in their tail are PROGRESS, and a prefix
    hash would call them identical and halt a working run.
    """
    text = ("" if content is None else str(content)).strip()
    if not text:
        return ""
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


@dataclass
class _RepeatTrip:
    """One unproductive-repetition verdict, carried to the halt site."""
    tool_name: str
    tool_input: object
    count: int
    empty: bool
    # LONGHAUL-2: True = the varied-args track fired (same READ-ONLY tool,
    # different arguments, no new bytes); False = the original identical-
    # signature track. The halt is the same; the operator message is not —
    # "change arguments" is exactly the wrong advice for a varied flail.
    varied: bool = False


@dataclass
class _ProgressRepeatDetector:
    """Halt a turn that re-issues the SAME call and gets the SAME thing back.

    The gap this closes: ``failed_call_signatures`` counts only FAILURES and
    clears on success, so a call that succeeds three times returning identical
    bytes is invisible to it. ``max_tool_iterations`` sees that call, but only
    as round count -- it cannot tell it from a long productive run, so both
    halt at the same number and long legitimate work pays for the loop.

    PROGRESS IS THE RESET. A repeat that returns new data is not a loop; it
    clears the signature's history outright rather than merely failing to
    increment, so ``read(A), read(A), read(B)`` leaves no loaded gun behind.
    That is not a refinement -- it is what keeps the smoke test alive, whose
    reads bracket an ``edit_file`` and legitimately return different bytes.

    LONGHAUL-2 narrowed the blind spot the first version recorded here. The
    varied-args track: the last ``_VARIED_REPEAT_TRIP`` adjacent calls all
    name the same tool, every call was READ-ONLY, and the results carry no
    new information (all empty/blocked, or all byte-identical). Read-only is
    the load-bearing gate, chosen from the false-positive shapes measured
    before this shipped: a run of quiet-but-effective bash mutations
    (``mkdir``, ``cp`` — legitimately empty every time) and a multi-part
    ``message`` broadcast (constant ack, varied text) are both real
    workflows, and both come from tools that declare themselves NOT
    read-only. A read-only tool that returns no new bytes six times has
    definitionally made no progress — ``grep`` flail returning
    ``(no matches)`` each round is the motivating trace.

    STILL BLIND, recorded rather than fixed: varied-args flail on
    NON-read-only tools (bash probing, most notably). The divergence
    detector's repetition floor sees that shape and, since LONGHAUL-2,
    HALTS on it after ``_DIVERGENCE_HALT_AFTER`` consecutive diverged
    evaluations — but only where ``divergence.enabled`` is true.
    ``max_tool_iterations`` remains the last backstop and must NOT be read
    as redundant.
    """

    window: int = _REPEAT_WINDOW
    trip_at: int = _REPEAT_TRIP
    varied_trip_at: int = _VARIED_REPEAT_TRIP
    _recent: list[str] = field(default_factory=list)
    _last_fp: dict[str, str] = field(default_factory=dict)
    # Adjacency list for the varied-args track: (tool_name, fingerprint,
    # read_only) per executed call, newest last. Separate from _recent,
    # which is signature-keyed and progress-pruned — this track needs raw
    # adjacency, and a "progress" event on one signature must not erase
    # the neighbouring calls' history.
    _tool_recent: list[tuple[str, str, bool]] = field(default_factory=list)

    def record(
        self,
        tool_call: object,
        content: object,
        *,
        blocked: bool = False,
        read_only: bool = False,
    ) -> "_RepeatTrip | None":
        """Feed one executed call+result. Returns a trip verdict or None.

        Must be fed the UNTRUNCATED result: ``_apply_cross_result_budget``
        can crop two different results down to the same bytes, and a
        fingerprint taken after that would manufacture a false repeat.

        ``blocked`` marks a result the per-turn repeat guard synthesised
        WITHOUT executing the tool. Such a result is unproductive by
        construction -- no tool ran, so no new information can exist -- and
        must be judged on that fact rather than on its text. Its text carries
        the running failure count, which CHANGES every round; fingerprinting it
        would read as fresh data and reset the very counter that should be
        climbing. CI caught this: a call failing every round rode the flat cap
        to exhaustion instead of tripping at 3.
        """
        signature = _tool_call_signature(tool_call)
        fp = _result_fingerprint(content)
        prior = self._last_fp.get(signature)
        self._last_fp[signature] = fp

        # LONGHAUL-2 varied-args adjacency track — fed on EVERY call and
        # judged regardless of the signature-track verdict below: a fresh
        # signature's first result counts as "progress" to the signature
        # track even when it is the same "(no matches)" bytes the previous
        # five signatures returned, and that cross-signature sameness is
        # precisely the flail this track exists to see. Blocked results get
        # a sentinel fingerprint for the same reason the signature track
        # ignores their text: it changes every round by construction.
        fp_eff = "<blocked>" if blocked else fp
        self._tool_recent.append(
            (getattr(tool_call, "name", "?"), fp_eff, read_only)
        )
        if len(self._tool_recent) > self.window:
            self._tool_recent = self._tool_recent[-self.window:]

        # Unproductive = returned nothing, or returned exactly what it
        # returned last time. Same predicate as divergence.py:718 --
        # duplicated deliberately, see the PR body.
        unproductive = blocked or (fp == "") or (prior is not None and fp == prior)

        if not unproductive:
            # Progress. Forget this signature's history entirely.
            self._recent = [s for s in self._recent if s != signature]
            self._recent.append(signature)
            self._trim()
            return self._varied_trip(tool_call)

        self._recent.append(signature)
        self._trim()
        count = sum(1 for s in self._recent if s == signature)
        if count >= self.trip_at:
            return _RepeatTrip(
                tool_name=getattr(tool_call, "name", "?"),
                tool_input=getattr(tool_call, "input", None),
                count=count,
                empty=(fp == ""),
            )
        return self._varied_trip(tool_call)

    def _varied_trip(self, tool_call: object) -> "_RepeatTrip | None":
        """The varied-args verdict: same READ-ONLY tool for the last
        ``varied_trip_at`` adjacent calls, and no new bytes across the run
        (all empty/blocked, or all byte-identical). Adjacency is the reset:
        a differing result or a different tool inside the window breaks the
        run with no bookkeeping."""
        if len(self._tool_recent) < self.varied_trip_at:
            return None
        run = self._tool_recent[-self.varied_trip_at:]
        if len({name for name, _, _ in run}) != 1:
            return None
        if not all(ro for _, _, ro in run):
            return None
        fps = [f for _, f, _ in run]
        all_empty = all(f in ("", "<blocked>") for f in fps)
        if not (all_empty or len(set(fps)) == 1):
            return None
        return _RepeatTrip(
            tool_name=getattr(tool_call, "name", "?"),
            tool_input=getattr(tool_call, "input", None),
            count=self.varied_trip_at,
            empty=all_empty,
            varied=True,
        )

    def _trim(self) -> None:
        if len(self._recent) > self.window:
            self._recent = self._recent[-self.window:]


def _divergence_halt_text(consecutive: int) -> str:
    """Operator-facing halt message for the sustained-divergence halt."""
    return (
        f"Halted: the same tool has been running repeatedly without "
        f"producing new information, and the divergence detector's "
        f"repetition signal held for {consecutive} consecutive checks. "
        f"This turn is stopped; everything completed so far is kept.\n\n"
        f"Step back from this approach entirely — a different tool, a "
        f"different framing of the task, or ask the user for direction. "
        f"(Operators: divergence.halt_on_repetition governs this halt; "
        f"the observational warnings remain either way.)"
    )


def _repeat_trip_text(trip: "_RepeatTrip") -> str:
    """Operator-facing halt message. Names the tool, the args and the count.

    The two tracks get DIFFERENT advice deliberately: after an identical-
    args trip, "different arguments" is a way out; after a varied-args trip
    it is exactly what just failed six times.
    """
    import json as _json
    try:
        args = _json.dumps(trip.tool_input, sort_keys=True, default=str)
    except Exception:
        args = repr(trip.tool_input)
    if len(args) > 500:
        args = args[:500] + "... (truncated)"
    got = "returned nothing" if trip.empty else "returned an identical result"
    if trip.varied:
        return (
            f"Halted: no progress. `{trip.tool_name}` was called "
            f"{trip.count} times in a row with varying arguments and {got} "
            f"every time.\n\nLast arguments: {args}\n\n"
            f"Varying the arguments is not working \u2014 this line of "
            f"inquiry is exhausted. Step back: use a different tool, "
            f"question the assumption that made this search look right, or "
            f"tell the user what is blocking you."
        )
    return (
        f"Halted: no progress. `{trip.tool_name}` was called {trip.count} times "
        f"with identical arguments and {got} every time.\n\n"
        f"Arguments: {args}\n\n"
        f"Repeating this call cannot produce new information. Change approach "
        f"\u2014 different arguments, a different tool, or tell the user what is "
        f"blocking you."
    )


async def _dispatch_tool_calls(
    context: LoopContext,
    tool_calls: list,
    raw_model_output: str | None = None,
    served_model: str | None = None,
    *,
    ephemeral: bool = False,
    div_task_id: str | None = None,
    effective_session_id: str | None = None,
) -> list[ToolResultBlock]:
    """Dispatch tool calls with parallel execution for read-only tools.

    Read-only tools are executed simultaneously via ``asyncio.gather``.
    Mutating tools are executed sequentially afterwards to preserve order.
    Single tool calls skip partitioning entirely.

    Every call goes through ``_safe_execute``, which guarantees a
    correctly-correlated ToolResultBlock and never raises — so a tool blowing up
    can never scramble result↔call correlation or kill the turn (audit H4).

    Golden Trace Capture sprint: ``raw_model_output`` is the text the
    model produced for this turn (before adapter parsing). Forwarded to
    each ``_execute_tool_call`` so successful cloud-provider calls get
    captured as golden traces in telemetry.

    ``ephemeral`` rides every ``_safe_execute`` for the same reason
    ``raw_model_output`` does: the decision belongs to the turn, and the only
    place that can act on it is the per-call telemetry write at the bottom of
    ``_execute_tool_call``.

    ``div_task_id`` rides along for the same reason again — the divergence
    detector is process-wide, so its step counter has to be told which task
    a call belongs to. Note the read-only branch below runs concurrently
    under ``gather``: that is precisely why the counter cannot be an
    attribute on the shared detector.
    """
    if len(tool_calls) == 1:
        return [
            await _safe_execute(
                context, tool_calls[0], raw_model_output, served_model,
                ephemeral=ephemeral, div_task_id=div_task_id,
                effective_session_id=effective_session_id,
            )
        ]

    # Partition into read-only and mutating based on tool.is_read_only()
    read_only: list[tuple[int, object]] = []   # (original_index, tool_call)
    mutating: list[tuple[int, object]] = []

    for i, tc in enumerate(tool_calls):
        tool = context.tool_registry.get(tc.name) if context.tool_registry else None
        if tool is not None and _is_tool_read_only(tool, tc.input):
            read_only.append((i, tc))
        else:
            mutating.append((i, tc))

    results: list[tuple[int, ToolResultBlock]] = []

    # Run all read-only tools in parallel. ``_safe_execute`` never raises, so
    # every gathered item is an (index, ToolResultBlock) tuple — no
    # return_exceptions backstop is needed and the index is never lost. A
    # CancelledError during loop teardown still propagates, which is correct.
    if read_only:
        async def _run_ro(idx, tc):
            return idx, await _safe_execute(
                context, tc, raw_model_output, served_model,
                ephemeral=ephemeral, div_task_id=div_task_id,
                effective_session_id=effective_session_id,
            )

        results.extend(
            await asyncio.gather(*[_run_ro(idx, tc) for idx, tc in read_only])
        )

    # Run mutating tools sequentially (order matters)
    for idx, tc in mutating:
        results.append((
            idx,
            await _safe_execute(
                context, tc, raw_model_output, served_model,
                ephemeral=ephemeral, div_task_id=div_task_id,
                effective_session_id=effective_session_id,
            ),
        ))

    # Restore original order
    results.sort(key=lambda x: x[0])
    return [r for _, r in results]


def _is_tool_read_only(tool: object, tool_input: dict) -> bool:
    """Check if a tool call is read-only, handling both method and attribute patterns."""
    if callable(getattr(tool, "is_read_only", None)):
        try:
            parsed = tool.input_model.model_validate(tool_input)
            return tool.is_read_only(parsed)
        except Exception as exc:
            # SPRINT-4 audit HIGH-RISK #11 fix: surface validator / handler
            # failures at debug level. ``return False`` keeps the fail-safe
            # direction (unknown → treat as write, requires permission), so
            # the silent swallow doesn't change the security stance — but
            # without the log line we'd never know a tool's input_model is
            # broken until the user files a "why does this tool keep
            # prompting" bug.
            log.debug(
                "_is_tool_read_only: %s.is_read_only check failed (%s: %s); "
                "defaulting to False (treat as write)",
                type(tool).__name__, type(exc).__name__, exc,
                exc_info=True,
            )
            return False
    return getattr(tool, "is_read_only", False)


async def _maybe_suggest_printing_press(
    press: object, bash_output: str
) -> str | None:
    """If a bash failure looks like ``command not found: <cli>``, ask
    the Printing Press registry whether it has a matching CLI and
    return a one-line suggestion the model can relay to the user.

    Returns ``None`` for any of:
      • registry is unavailable (no library clone)
      • no ``command not found`` pattern in the output
      • no matching CLI found
      • the matched CLI is already installed (so the failure is something else)

    The hook never installs anything — it just surfaces the option.
    Installation requires explicit user action (``/press install <name>``)
    which routes through ApprovalQueue.
    """
    try:
        from prometheus.tools.printing_press import detect_command_not_found
    except Exception:
        return None
    if not hasattr(press, "is_available") or not press.is_available():
        return None
    missing = detect_command_not_found(bash_output)
    if not missing:
        return None
    # Strip common suffixes models tend to type (-pp-cli, -cli) for the search
    candidates = [missing]
    for suffix in ("-pp-cli", "-cli", "-pp"):
        if missing.endswith(suffix):
            candidates.append(missing[: -len(suffix)])
    seen: set[str] = set()
    matches = []
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        try:
            matches = press.search(cand, limit=3)
        except Exception:
            continue
        if matches:
            break
    if not matches:
        return None
    best = matches[0]
    if getattr(best, "installed", False):
        return None
    return (
        f"💡 Printing Press has a CLI for this: **{best.name}** "
        f"({best.category or 'cli'}). To install, the user can run "
        f"`/press install {best.name}` — installation requires their "
        f"explicit approval and will not happen automatically."
    )


#: What the model is told when the owner declined a call, or the approval timed out or failed. Nothing else: no
#: reason and no path hint, so a "no" never reads as "try it another way".
_OWNER_DECLINED_TEXT = "The owner did not approve this action. Do not retry it another way; ask the owner."
#: What the model is told for a refusal by a safety check (exfiltration, the always-blocked floor, the network/install
#: patterns): the detail would tell an injected instruction which words to avoid next time. The gate marks those
#: decisions (``PermissionDecision.safety``) where it makes them; nothing here guesses from the wording.
_SAFETY_CHECK_TEXT = "Blocked by a safety check."
#: Longest reason the model is shown; the full reason stays in the audit log, telemetry and the approval card.
_MODEL_REASON_MAX = 300


def _model_visible_reason(reason: str | None, *, safety: bool = False) -> str:
    """The part of a gate reason the MODEL may see: none of a safety check's, at most 300 characters of any other."""
    if safety:
        return _SAFETY_CHECK_TEXT
    if not reason:
        return ""
    shown = " ".join(reason.split())
    if len(shown) > _MODEL_REASON_MAX:
        shown = shown[: _MODEL_REASON_MAX - 1].rstrip() + "…"
    return shown


def _telemetry_reason(decision: object) -> str:
    """A gate reason as telemetry records it: a safety check's only as the generic line. telemetry.db is not floored
    (a model's file tool or shell can read it), so the full reason stays in the audit store alone."""
    if getattr(decision, "safety", False):
        return _SAFETY_CHECK_TEXT
    return str(getattr(decision, "reason", "") or "")


def _enqueue_pre_tool_guard_shadow(
    seam: object,
    *,
    tool: object,
    tool_name: str,
    tool_use_id: str,
    parsed_input: object,
    gate_action: str,
    ephemeral: bool,
    session_id: str | None,
) -> None:
    """Enqueue one observe-only ``pre_tool_guard`` consult. Never blocks or raises."""
    try:
        from prometheus.permissions.exfiltration import RUN_MESSAGES as _RUN_MSGS_SHADOW
        from prometheus.pillars import shadow as _shadow

        _sh_allow_content = bool(getattr(seam, "sends_content", lambda: False)())
        if ephemeral or not _sh_allow_content:
            _sh_owner_req = ""
            _sh_prior_out: list[str] = []
            _sh_preview = ""
        else:
            _sh_msgs = _RUN_MSGS_SHADOW.get() or ()
            _sh_owner_req = _human_message_from(_sh_msgs) if _sh_msgs else ""
            _sh_prior_out = _shadow.extract_prior_tool_outputs(_sh_msgs) if _sh_msgs else []
            _sh_preview = _shadow.redact_tool_input_preview(parsed_input)
        _sh_read_only = bool(tool.is_read_only(parsed_input)) if hasattr(tool, "is_read_only") else False
        _sh_guard_req = _shadow.pre_tool_guard_request(
            table_id=f"pre_tool:{tool_use_id}",
            owner_request=_sh_owner_req,
            prior_tool_outputs=_sh_prior_out,
            tool_name=tool_name,
            tool_input_preview=_sh_preview,
            read_only=_sh_read_only,
            path_is_write=not _sh_read_only,
            gate_action=gate_action,
            ephemeral=ephemeral,
            allow_content=_sh_allow_content,
            _history_redacted=True,
        )
        _sh_turn_rec = _RUN_TURN.get()
        seam.enqueue(
            _sh_guard_req,
            {
                "event": "pre_tool_use",
                "hook": "shadow/pre_tool_guard",
                "decision_point": _shadow.POINT_PRE_TOOL_GUARD,
                "session_id": session_id,
                "turn_id": _sh_turn_rec.turn_id if _sh_turn_rec is not None else None,
                "round_index": _sh_turn_rec.round_index if _sh_turn_rec is not None else None,
            },
        )
    except Exception:  # noqa: BLE001 - a shadow bug must never touch the turn
        log.warning("pillars.shadow: could not enqueue pre_tool_guard consult", exc_info=True)


async def _execute_tool_call(
    context: LoopContext,
    tool_name: str,
    tool_use_id: str,
    tool_input: dict[str, object],
    *,
    raw_model_output: str | None = None,
    served_model: str | None = None,
    ephemeral: bool = False,
    div_task_id: str | None = None,
    effective_session_id: str | None = None,
) -> ToolResultBlock:
    """Execute a single tool call, running hooks if configured.

    Golden Trace Capture sprint: ``raw_model_output`` is the text the
    model produced BEFORE adapter parsing (enforcer/formatter) for this
    turn. Passed through to ``telemetry.record()`` on the success path
    so cloud-provider wins with zero adapter retries get flagged as
    ``is_golden=1`` for later fine-tuning use.

    ``ephemeral`` (per-turn, resolved in :func:`run_loop`) is the "Prometheus
    won't remember this" flag. It does NOT suppress the telemetry row — the
    row is the denominator of every tool success rate, and dropping it would
    silently bias those rates with no marker to correct for. It nulls the
    three columns that carry content instead:

    * ``raw_model_output`` — the model's complete turn text
    * ``parsed_tool_call`` — the entire tool input, verbatim
    * ``error_detail`` — up to 2 000 chars of the tool's own output

    Nulling ``raw_model_output`` also makes ``is_golden`` False by
    construction (``ToolCallTelemetry.record`` requires it to be non-None), so
    an ephemeral call cannot be picked up by the nightly golden-trace export
    into ``~/.prometheus/trajectories/`` either. That is a consequence worth
    stating out loud rather than a coincidence to rely on silently.

    It also skips repair-pair capture (``training.db``), whose ``chosen`` /
    ``rejected`` payloads are full tool-call JSON.
    """
    # The session every row this call writes carries (WP-X.21 T1): the main
    # path's own rule, the turn's conversation and none on an ephemeral turn.
    # The failure writers passed nothing, so every failure row was session-less.
    _row_session = None if ephemeral else (
        effective_session_id if effective_session_id is not None else context.session_id
    )
    # Pre-tool hook (Sprint 2)
    if context.hook_executor is not None:
        from prometheus.hooks import HookEvent
        pre = await context.hook_executor.execute(
            HookEvent.PRE_TOOL_USE,
            {"tool_name": tool_name, "tool_input": tool_input, "event": HookEvent.PRE_TOOL_USE.value},
        )
        if pre.blocked:
            if context.telemetry is not None:
                context.telemetry.record(
                    model=_serving_model(context),
                    tool_name=tool_name,
                    success=False,
                    error_type="hook_blocked",
                    error_detail=pre.reason or f"pre_tool_use hook blocked {tool_name}",
                    served_model=served_model,
                    parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                    session_id=_row_session,
                    **_v2_call(tool_name, tool_use_id, success=False),
                )
            return ToolResultBlock(
                tool_use_id=tool_use_id,
                content=pre.reason or f"pre_tool_use hook blocked {tool_name}",
                is_error=True,
            )

    if context.tool_registry is None:
        if context.telemetry is not None:
            context.telemetry.record(
                model=_serving_model(context),
                tool_name=tool_name,
                success=False,
                error_type="no_registry",
                error_detail="No tool registry configured",
                served_model=served_model,
                parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                session_id=_row_session,
                **_v2_call(tool_name, tool_use_id, success=False),
            )
        return ToolResultBlock(
            tool_use_id=tool_use_id,
            content=f"No tool registry configured — cannot execute {tool_name}",
            is_error=True,
        )

    # Sprint 3: validate + auto-repair the tool call before execution
    retries_used = 0
    repair_log: list[str] = []
    _original_tool_name = tool_name
    # Repair-pair flywheel: the repair return overwrites tool_input, so the
    # as-emitted call must be copied BEFORE validate_and_repair (D4 finding).
    _original_tool_input = dict(tool_input) if isinstance(tool_input, dict) else tool_input
    # Telemetry v2's raw_before_repair: the call as the model emitted it. Only
    # written on a row whose call the adapter changed (non-empty repair_log).
    _raw_call = {"name": _original_tool_name, "input": _original_tool_input}
    _adapter_tier = getattr(context.adapter, "tier", None) if context.adapter else None
    # A run limited to a profile hears the same refusal for a tool its profile leaves out whether or not that tool
    # exists, BEFORE the adapter looks the name up: the adapter's unknown-tool message lists every registered tool
    # and its near-miss repair would name a hidden one. Only the tools the profile permits are ever named.
    from prometheus.config.profiles import current_run_profile as _current_run_profile
    from prometheus.config.profiles import profile_permits as _profile_permits

    _early_profile = _current_run_profile()
    # A held run also hears it for a name that is not registered at all: a profile written as ``exclude_tools`` only
    # permits any name it does not exclude, a made-up one included.
    if _early_profile is not None and (
        not _profile_permits(_early_profile, tool_name)
        or (getattr(_early_profile, "held", False) and context.tool_registry.get(tool_name) is None)
    ):
        _usable = sorted(t.name for t in context.tool_registry.list_tools() if _profile_permits(_early_profile, t.name))
        log.info("Refused %s: not in profile %r", tool_name, _early_profile.name)
        if context.telemetry is not None:
            context.telemetry.record(
                model=_serving_model(context),
                tool_name=tool_name,
                success=False,
                error_type="permission_denied",
                error_detail=f"not in profile {_early_profile.name!r}",
                repairs=0,
                served_model=served_model,
                parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                session_id=_row_session,
                **_v2_call(tool_name, tool_use_id, success=False, repair_log=repair_log, raw_call=_raw_call),
            )
        return ToolResultBlock(
            tool_use_id=tool_use_id,
            content=(f"{tool_name} is not available in this conversation: its profile {_early_profile.name!r} "
                     f"does not include it. Use one of the tools you were given"
                     + (f" ({', '.join(_usable)})" if _usable else "")
                     + ", or ask the owner to switch profiles (/profile)."),
            is_error=True,
        )
    if context.adapter is not None and _adapter_tier != "off":
        try:
            tool_name, tool_input, repair_log = context.adapter.validate_and_repair(
                tool_name, tool_input, context.tool_registry
            )
            # M2: a name-changing repair (fuzzy match) silently executes a
            # DIFFERENT tool than the model named — for a mutating tool that's a
            # real surprise. Surface it; the repair count reaches telemetry on
            # every row written for this call from here on, the refusals
            # included: `repairs` and `repair_kind` describe the same log.
            if repair_log and tool_name != _original_tool_name:
                log.warning(
                    "Adapter repaired tool name %r → %r before execution: %s",
                    _original_tool_name, tool_name, "; ".join(repair_log),
                )
            if repair_log and not ephemeral:
                # An adapter repair IS a labeled pair: as-emitted vs repaired.
                # Both halves carry the verbatim tool input, so an ephemeral
                # turn contributes no training pair at all.
                try:
                    from prometheus.learning.pair_capture import capture_pair, get_store
                    if get_store() is not None:
                        capture_pair(
                            pair_source=(
                                "levenshtein_repair"
                                if tool_name != _original_tool_name
                                else "schema_repair"
                            ),
                            model_id=context.model,
                            tool_name=tool_name,
                            context=_pair_context(context, tool_name),
                            rejected={
                                "name": _original_tool_name,
                                "input": _original_tool_input,
                            },
                            chosen={"name": tool_name, "input": tool_input},
                            meta={"repair_log": repair_log},
                            telemetry=context.telemetry,
                            repair_kind=_fold_repair_kinds(repair_log),
                            **_v2_pair_fields(),
                        )
                except Exception:
                    log.error("pair capture (repair path) failed", exc_info=True)
        except ValueError as exc:
            # Validation failed and repair failed — ask retry engine
            action, retry_prompt = context.adapter.handle_retry(
                tool_name, str(exc), context.tool_registry
            )
            retries_used = 1
            # Repair-pair flywheel: remember the failed call; if the model's
            # retry of this tool succeeds within the TTL, that's a pair.
            _stash_pending_pair(
                context,
                tool_name,
                rejected_name=_original_tool_name,
                rejected_input=_original_tool_input,
                error=str(exc),
                source="retry_success",
            )
            if context.telemetry is not None:
                import json as _json
                try:
                    _failed_call = _json.dumps(
                        {"name": _original_tool_name, "input": _original_tool_input},
                        default=str,
                    )
                except Exception:
                    _failed_call = None
                context.telemetry.record(
                    model=_serving_model(context),
                    tool_name=tool_name,
                    success=False,
                    retries=retries_used,
                    # NULL, not 0.0: this call never executed, so nothing was
                    # measured (schema v2 / #307). An explicit 0.0 here is the
                    # last writer still storing "unmeasured" as a number, and
                    # live data proved it: the only post-v2 0.0 rows were both
                    # validation_failed.
                    latency_ms=None,
                    error_type="validation_failed",
                    error_detail=str(exc),
                    # forensics + future mining: the as-emitted call (D1 had
                    # to dig the LCM because failure rows lacked this)
                    parsed_tool_call=_failed_call,
                    served_model=served_model,
                    session_id=_row_session,
                    # Nothing was repaired (repair is what failed), so no
                    # raw_before_repair: parsed_tool_call above IS the raw call.
                    **_v2_call(tool_name, tool_use_id, success=False),
                )

            # Phase 3: ESCALATE — retries exhausted + router has escalation
            # configured. Spawn a subagent with the escalation provider to
            # attempt the failing tool call. Main agent keeps running on
            # the primary provider.
            from prometheus.adapter.retry import RetryAction
            if action == RetryAction.ESCALATE:
                escalated = await _try_escalate_tool_call(
                    context, tool_name, tool_input, tool_use_id, str(exc),
                    parent_session_id=None if ephemeral else (
                        effective_session_id if effective_session_id is not None
                        else context.session_id
                    ),
                )
                if escalated is not None:
                    return escalated

            return ToolResultBlock(
                tool_use_id=tool_use_id,
                content=retry_prompt,
                is_error=True,
            )

    tool = context.tool_registry.get(tool_name)
    if tool is None:
        if context.telemetry is not None:
            context.telemetry.record(
                model=_serving_model(context),
                tool_name=tool_name,
                success=False,
                error_type="unknown_tool",
                error_detail=f"Unknown tool: {tool_name}",
                repairs=len(repair_log),
                served_model=served_model,
                parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                session_id=_row_session,
                **_v2_call(tool_name, tool_use_id, success=False,
                           repair_log=repair_log, raw_call=_raw_call),
            )
        return ToolResultBlock(
            tool_use_id=tool_use_id,
            content=f"Unknown tool: {tool_name}",
            is_error=True,
        )

    # The run's profile is a permission, not just a view. A tool it leaves out is refused here, before the
    # lucky-guess note below: that path exists for DEFERRED tools (allowed, just not sent), and it used to run
    # every registered tool, so a profile that dropped bash or write_file only hid them. A policy refusal like
    # the gate's, so it is recorded as permission_denied and never counts against the model.
    from prometheus.config.profiles import current_run_profile, profile_permits

    _run_profile = current_run_profile()
    if _run_profile is not None and not profile_permits(_run_profile, tool_name):
        _refusal = (
            f"{tool_name} is not available in this conversation: its profile {_run_profile.name!r} does not "
            f"include it. Use one of the tools you were given, or ask the owner to switch profiles (/profile)."
        )
        log.info("Refused %s: not in profile %r", tool_name, _run_profile.name)
        if context.telemetry is not None:
            context.telemetry.record(
                model=_serving_model(context),
                tool_name=tool_name,
                success=False,
                error_type="permission_denied",
                error_detail=f"not in profile {_run_profile.name!r}",
                repairs=len(repair_log),
                served_model=served_model,
                parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                session_id=_row_session,
                **_v2_call(tool_name, tool_use_id, success=False,
                           repair_log=repair_log, raw_call=_raw_call),
            )
        return ToolResultBlock(tool_use_id=tool_use_id, content=_refusal, is_error=True)

    # Lucky guess: tool is registered but the round did not offer it. Read
    # from what the round sent (_ROUND_OFFERED), never recomputed: the old
    # recomputation used the local deferral while a run routed to a cloud
    # model had been sent every tool, and 25 of 28 recorded guesses were
    # mislabels (audit 2026-10-16). Outside a run (a direct call) there is
    # no round and no marker.
    _offered_now = _ROUND_OFFERED.get()
    if _offered_now and tool_name not in _offered_now:
        log.info("Lucky guess: model called deferred tool %s", tool_name)
        # A MARKER, NOT A CALL, so not a tool_calls row. It used to be
        # one — success=1, no session — written just before the call's
        # own row, so every per-call reader counted one call twice and
        # a failed call half-succeeded (tracker.LUCKY_GUESS_ERROR_TYPE).
        # The call's own row is written below as usual; this records
        # only that its tool was not advertised.
        if context.telemetry is not None and hasattr(context.telemetry, "record_run"):
            from prometheus.telemetry.tracker import LUCKY_GUESS_OPERATION

            context.telemetry.record_run(
                subsystem="agent_loop",
                operation=LUCKY_GUESS_OPERATION,
                outcome="success",
                # The call row's own rule: the turn's conversation,
                # and none at all on an ephemeral turn. DESCRIPTIVE
                # only — never an origin input.
                session_id=None if ephemeral else (
                    effective_session_id if effective_session_id is not None
                    else context.session_id
                ),
                # The round's serving model, like the call's own row:
                # the fallback's, when it served (T14).
                model=_serving_model(context),
                summary={"tool": tool_name},
            )

    # Content gate. GBNF validated structure, json.loads validated syntax and
    # pydantic is about to validate type — none of the three asks what a string
    # SAYS, so leaked chat-template markup satisfies all of them and executes.
    # It already has: 13 recorded calls carried it and every one succeeded,
    # including a live wiki_compile whose entity_name was raw decoder artifacts.
    # Runs BEFORE model_validate because the corrupt value is a perfectly valid
    # `str` — the type check cannot be the thing that catches this.
    _markup = markup_guard.scan_arguments(tool_input)
    if _markup:
        log.warning(
            "Rejected %s: chat-template markup in arguments — %s",
            tool_name, markup_guard.describe(_markup),
        )
        # Rejected, never stripped: a repaired-in-place value is a value nobody
        # saw. Feed the model specifics and let the retry loop work — which
        # also files the corrupt attempt as the REJECTED side of a pair, the
        # inverse of how these values used to be banked as `chosen`.
        _stash_pending_pair(
            context,
            tool_name,
            rejected_name=tool_name,
            rejected_input=tool_input,
            error=markup_guard.describe(_markup),
            source="self_correction",
        )
        if context.telemetry is not None:
            import json as _json
            try:
                _markup_call = _json.dumps(
                    {"name": tool_name, "input": tool_input}, default=str
                )
            except Exception:
                _markup_call = None
            context.telemetry.record(
                model=_serving_model(context),
                tool_name=tool_name,
                success=False,
                error_type="template_markup",
                error_detail=markup_guard.describe(_markup),
                parsed_tool_call=_markup_call,
                repairs=len(repair_log),
                served_model=served_model,
                session_id=_row_session,
                **_v2_call(tool_name, tool_use_id, success=False,
                           repair_log=repair_log, raw_call=_raw_call),
            )
        return ToolResultBlock(
            tool_use_id=tool_use_id,
            content=markup_guard.rejection_message(tool_name, _markup),
            is_error=True,
        )

    try:
        parsed_input = tool.input_model.model_validate(tool_input)
    except Exception as exc:
        # Phase 4 (config-gated, default off): conservative dict-wrap
        # unwrapping. Only runs because the original input FAILED validation;
        # only accepted if the unwrapped form PASSES. The observed live
        # pathology is the model inventing nesting against flat schemas
        # ({"status": {"status": null}}, {"prompt": {...actual args...}}).
        _unwrapped = None
        if (
            context.adapter is not None
            and tool_name in getattr(context.adapter, "unwrap_tools", ())
        ):
            from prometheus.adapter.unwrap import try_unwrap_arguments
            _unwrapped = try_unwrap_arguments(tool, tool_input)
        if _unwrapped is not None:
            _rejected_input = tool_input
            tool_input, _unwrap_log = _unwrapped
            parsed_input = tool.input_model.model_validate(tool_input)
            repair_log = list(repair_log) + _unwrap_log  # counts as repairs
            try:
                from prometheus.learning.pair_capture import capture_pair, get_store
                if get_store() is not None and not ephemeral:
                    capture_pair(
                        pair_source="schema_repair",
                        model_id=context.model,
                        tool_name=tool_name,
                        context=_pair_context(context, tool_name),
                        rejected={"name": tool_name, "input": _rejected_input},
                        chosen={"name": tool_name, "input": tool_input},
                        meta={"unwrap_log": _unwrap_log},
                        telemetry=context.telemetry,
                        repair_kind=_fold_repair_kinds(_unwrap_log),
                        **_v2_pair_fields(),
                    )
            except Exception:
                log.error("pair capture (unwrap path) failed", exc_info=True)
        else:
            # Repair-pair flywheel: pydantic rejection + a later success on
            # the same tool = a self-correction pair (the dominant live
            # recovery shape — see D4: the adapter machinery was dormant; the
            # model corrects conversationally after structured feedback).
            _stash_pending_pair(
                context,
                tool_name,
                rejected_name=tool_name,
                rejected_input=tool_input,
                error=str(exc),
                source="self_correction",
            )
            if context.telemetry is not None:
                import json as _json
                try:
                    _failed_call = _json.dumps(
                        {"name": tool_name, "input": tool_input}, default=str
                    )
                except Exception:
                    _failed_call = None
                context.telemetry.record(
                    model=_serving_model(context),
                    tool_name=tool_name,
                    success=False,
                    error_type="input_validation",
                    error_detail=str(exc),
                    # forensics + future mining (input_validation rows had
                    # 0/21 parsed_tool_call coverage in all history)
                    parsed_tool_call=_failed_call,
                    repairs=len(repair_log),
                    served_model=served_model,
                    session_id=_row_session,
                    **_v2_call(tool_name, tool_use_id, success=False,
                               repair_log=repair_log, raw_call=_raw_call),
                )
            _cat = _RUN_CATALOG.get()
            if _cat is not None and tool_name in _cat.undescribed:
                from prometheus.context.tool_stubs import error_summary as _error_summary
                from prometheus.context.tool_stubs import refusal as _refusal

                _cat.refusals[tool_name] = _cat.refusals.get(tool_name, 0) + 1
                return ToolResultBlock(
                    tool_use_id=tool_use_id,
                    content=_refusal(tool_name, tool.input_model.model_json_schema(), _error_summary(exc),
                                     _cat.refusals[tool_name]),
                    is_error=True,
                )
            return ToolResultBlock(
                tool_use_id=tool_use_id,
                content=f"Invalid input for {tool_name}: {exc}",
                is_error=True,
            )

    # Gym dual-scoring seam: hand off raw-emitted vs about-to-execute call,
    # correlated by tool_use_id. tool_name/tool_input are now final (post
    # repair + unwrap). None in production; exception-isolated so a buggy
    # observer can never affect a real turn.
    if context.tool_call_observer is not None:
        try:
            context.tool_call_observer(
                tool_use_id,
                {"name": _original_tool_name, "input": _original_tool_input},
                {"name": tool_name, "input": tool_input},
            )
        except Exception:
            log.debug("tool_call_observer raised (ignored)", exc_info=True)

    # The path the gate rules on, resolved: the file tool opens exactly this one, through no link
    # (security/safe_fs.py, GHSA-wgcv-xw9m-9q9q). None when there is no gate or no path.
    _decided_path: str | None = None
    # The owner approved this call because the tool asked for it (BaseTool.requires_owner_approval): set below only
    # after a yes from the approval channel, and read by the tool through tool_context.OWNER_APPROVED.
    _owner_approved = False
    # The approval request id the owner answered for THIS call, if any (engine/tool_context.APPROVAL_REQUEST_ID).
    _approved_request_id: tuple[str, str] | None = None
    _owner_reason: str | None = None
    # Permission check (Sprint 4 + TRUST-CONTEXT)
    if context.permission_checker is not None:
        # THE DEFECT THIS REPLACES: `tool_input.get("file_path")` — a key NO
        # registered tool declares. The gate got None on every call, so
        # denied_paths and the workspace boundary were both skipped, from the
        # initial commit until 2026-08-13. See permissions/tool_paths.py.
        from prometheus.permissions.tool_paths import (
            gate_path_for,
            gate_path_is_write,
        )
        from prometheus.permissions.computer_extent import computer_extent_for
        # The tool's own schema says which params are paths (never guessed
        # from the name — that mistake has now been made three times), and
        # `base` is what a relative DIRECTORY root resolves against: the same
        # cwd the tool itself resolves against, so the gate rules on the path
        # the tool will actually read.
        _gate_tool = (
            context.tool_registry.get(tool_name)
            if context.tool_registry is not None else None
        )
        _gate_schema = None
        if _gate_tool is not None:
            try:
                _gate_schema = _gate_tool.input_model.model_json_schema()
            except Exception:
                # The schema IS the fallback's evidence — losing it silently
                # would reinstate the four-month failure in a new place, so
                # say so rather than degrade quietly.
                log.warning(
                    "SecurityGate: could not read %r's schema — the "
                    "unmapped-path fallback cannot run for this call",
                    tool_name, exc_info=True,
                )
        _run_cwd, _run_roots = _run_paths(context)
        # write_base only in a workspace session: then _run_cwd IS the
        # workspace, and a relative write resolves there exactly as the tool
        # will resolve it. Without one, _run_cwd is the daemon's cwd and a
        # relative write stays unknown (#345).
        _file_path, _path_unknown = gate_path_for(
            tool_name, tool_input, schema=_gate_schema, base=_run_cwd,
            write_base=_run_cwd if (_run_roots or _cwd_is_chosen_root(context, _run_cwd)) else None,
        )
        # Whether that path gets WRITTEN to, from the parameter's own
        # declaration. This is what the workspace boundary keys on; it used to
        # key on a list of two tool names, and four writing tools were not in
        # it. See permissions/tool_paths.gate_path_is_write.
        _path_is_write = gate_path_is_write(tool_name, schema=_gate_schema)
        # Bot owner-state fail-closed check for relative paths (WP-X.48):
        # if gate_path_for returned UNKNOWN for a relative path (e.g. a bot
        # calling write_file("USER.md") when cwd is ~/.prometheus without a
        # write_base), resolve against _run_cwd so SecurityGate returns DENY
        # rather than falling through to APPROVE.
        if _file_path is None and _path_unknown is not None:
            from prometheus.engine.tool_context import is_bot_run_context as _is_bot_ctx
            if _is_bot_ctx():
                from prometheus.permissions.checker import bot_owner_state_denial as _bot_state_denial
                from prometheus.permissions.tool_paths import TOOL_PATH_PARAM as _TOOL_PATH_PARAM

                _raw_param = _TOOL_PATH_PARAM.get(tool_name)
                _raw_val = (tool_input or {}).get(_raw_param) if _raw_param else None
                if isinstance(_raw_val, str) and _raw_val.strip():
                    _raw_joined = Path(_run_cwd).expanduser() / _raw_val.strip()
                    try:
                        _bot_candidate = str(_raw_joined.resolve())
                    except (OSError, ValueError, RuntimeError):
                        _bot_candidate = str(_raw_joined)
                    if _bot_state_denial(_bot_candidate, writes=_path_is_write):
                        _file_path = _bot_candidate
            elif context.owner_present is True:
                # Terminal chat has someone to ask, so an unknown path is a question there, not a refusal. The gate
                # must rule on the file the tool would open first, so a denied one is refused with no question, and
                # that file is the one pinned below. It still asks: _path_unknown is unchanged.
                from prometheus.permissions.tool_paths import TOOL_PATH_PARAM as _TOOL_PATH_PARAM

                _raw_val = (tool_input or {}).get(_TOOL_PATH_PARAM.get(tool_name) or "")
                if isinstance(_raw_val, str) and _raw_val.strip():
                    try:
                        _file_path = str((Path(_run_cwd).expanduser() / Path(_raw_val.strip()).expanduser()).resolve())
                    except ValueError:  # a NUL byte: no such file can exist, and the question refuses it unasked
                        _file_path = None
                    # Nothing else is caught: a link loop (RuntimeError before Python 3.13) must not become a question
                    # about a path the gate never ruled on and nothing pins.
        # Exactly the string the gate is handed (gate_path_for resolves it): a second resolution here could
        # land somewhere else, and that would be what the tool opened.
        _decided_path = _file_path or None
        _command = str(tool_input.get("command", "")) or None
        # The computer-use extent, from the tool's OWN schema — the same
        # bargain gate_path_for makes, for the same reason. Two channels: an
        # extent the gate can rule on, or a reason it could not be assembled.
        # `_computer_unknown` must never read as "not a computer action".
        _computer_action, _computer_unknown = computer_extent_for(
            tool_name, tool_input, schema=_gate_schema,
        )
        # TRUST-CONTEXT: derive origin from the session_id already
        # threaded through LoopContext (agent_loop.py:538-542 convention),
        # or from the surface saying the owner is present (_run_origin).
        # User-initiated calls (telegram:/cli/web) skip the
        # ExfiltrationDetector and the network/install approve-patterns;
        # background/automated calls (system, None, SYMBIOTE/GEPA/SENTINEL
        # uuids) get the full restriction set.
        try:
            _origin = _run_origin(context)
        except Exception as exc:
            # SPRINT-4 audit HIGH-RISK #12 fix: log a WARN with a session_id
            # snippet so the next deploy that regresses origin resolution
            # surfaces. Falling back to "system" is the correct SAFE choice
            # (system origin gets the FULL restriction set, not the relaxed
            # user-initiated one), but a chronic regression would silently
            # restrict everything without anyone noticing. Truncate the
            # session_id so we don't leak full chat ids into logs.
            _session_snippet = (str(context.session_id) or "")[:16]
            log.warning(
                "origin_from_session_id failed for session=%s... (%s: %s); "
                "defaulting to 'system' origin (full restrictions apply)",
                _session_snippet, type(exc).__name__, exc, exc_info=True,
            )
            _origin = "system"
        _tool_targets: tuple[str, ...] = ()
        _tool_args_digest: str | None = None
        if tool_name.startswith("mcp__") and isinstance(tool_input, dict):
            from prometheus.permissions.checker import extract_mcp_tool_targets, tool_target_args_digest
            _tool_targets = extract_mcp_tool_targets(tool_input)
            _tool_args_digest = tool_target_args_digest(tool_input)
        try:
            decision = context.permission_checker.evaluate(
                tool_name,
                is_read_only=tool.is_read_only(parsed_input),
                file_path=_file_path,
                command=_command,
                origin=_origin,
                path_is_write=_path_is_write,
                computer_action=_computer_action,
                computer_unknown=_computer_unknown,
                **({"workspace_roots": _run_roots} if _run_roots else {}),
                **({"tool_targets": _tool_targets, "tool_args_digest": _tool_args_digest}
                   if _tool_targets and _tool_args_digest else {}),
            )
        except TypeError:
            # Older permission_checker implementations don't accept origin.
            # Fall back to the legacy call shape so third-party gates keep working.
            # SPRINT-4 audit HIGH-RISK #13 fix: one-shot WARN so the
            # deprecation is observable. Module-level guard avoids spamming
            # logs every tool call when a legacy gate is in place.
            global _LEGACY_PERMISSION_CHECKER_WARNED
            if not _LEGACY_PERMISSION_CHECKER_WARNED:
                log.warning(
                    "permission_checker.evaluate accepted as legacy signature "
                    "(no `origin` kwarg). %s should be updated to accept "
                    "`origin: str` per the TRUST-CONTEXT change; logging "
                    "this once per process.",
                    type(context.permission_checker).__name__,
                )
                _LEGACY_PERMISSION_CHECKER_WARNED = True
            # gate-path-context: legacy third-party gate, pre-`path_is_write`.
            # This branch exists BECAUSE the gate rejected the modern kwargs,
            # so it cannot pass `path_is_write` either — and the workspace
            # boundary therefore does not apply to such a gate. That is the
            # gate's own policy surface, not this loop's, and the one-shot
            # WARNING above already names the deprecation. Noted rather than
            # hidden: a legacy gate gets denied_paths and the always-denied
            # floor, and does NOT get the workspace write boundary.
            decision = context.permission_checker.evaluate(
                tool_name,
                is_read_only=tool.is_read_only(parsed_input),
                file_path=_file_path,
                command=_command,
            )
            # gate-computer-context: a legacy gate cannot be told this is a
            # desktop action, and a desktop action carries no path and no
            # command — so such a gate would ALLOW it on the strength of
            # knowing nothing about it. That is the auto-allow this change
            # exists to close, and it must not reopen through the
            # compatibility branch. Force the prompt here instead.
            if (_computer_action is not None or _computer_unknown) and decision.allowed:
                from prometheus.permissions.checker import PermissionDecision
                decision = PermissionDecision.approve(
                    _computer_unknown or
                    f"{tool_name} acts on the desktop: "
                    f"{_computer_action.describe()} — the configured "
                    f"permission checker predates computer-use extents, so "
                    f"this cannot be remembered"
                )
        if _computer_unknown and decision.allowed:
            # Exactly the `_path_unknown` shape below, and deliberately ONLY
            # for the unknown case. An UNKNOWN extent must never be allowed —
            # the gate could not rule on it. A KNOWN extent may legitimately
            # be allowed, because a remembered `computer_action` grant is how
            # an operator stops being asked; overriding that too would make
            # every grant inert and the consent unit meaningless.
            from prometheus.permissions.checker import PermissionDecision
            decision = PermissionDecision.approve(_computer_unknown)
        if _path_unknown and decision.allowed:
            # A path exists and could not be resolved to an absolute one
            # (relative target, or a tool nobody mapped). The gate could not
            # rule on it, so it must not be treated as cleared: UNKNOWN
            # prompts. Never silently allowed — that is the shape of the
            # defect this whole change closes.
            from prometheus.permissions.checker import PermissionDecision
            decision = PermissionDecision.approve(_path_unknown)
        _turn_teaches, _turn_author = _turn_trust()
        if decision.allowed and not _turn_teaches:
            # GATEWAY TRUST: a turn a group member wrote (not the gateway's owner) never runs a tool on its own: not a
            # read-only one (reading the owner's files and replying in the group is the leak), not under a remembered
            # grant, not with the gate off. Every call waits for the owner, and only the owner can answer (the
            # approval queue refuses anyone else from a chat). A denial stays a denial.
            from prometheus.permissions.checker import PermissionDecision
            decision = PermissionDecision.approve(
                f"{_turn_author or 'a member of this chat'} asked for this, not the owner: "
                f"{tool_name} runs only if the owner approves"
            )
        _owner_reason = tool.requires_owner_approval(parsed_input) if hasattr(tool, "requires_owner_approval") else None
        if _owner_reason and decision.action != "DENY":
            # The owner's own approval, whatever the mode or a remembered grant allowed: each call on its own, with
            # its arguments shown (GHSA-f68r-xfv4-83fr: the memory tool's changes to MEMORY.md and USER.md).
            from prometheus.permissions.checker import PermissionDecision
            decision = PermissionDecision.approve(_owner_reason)
        from prometheus.engine.tool_context import (
            is_bot_run_context as _call_is_bot,
            is_unattended_approval_allowed as _call_is_unattended_approval_allowed,
            is_unattended_run as _call_is_unattended,
        )

        # Fail closed on MCP tools not explicitly allowlisted in unattended_safe_tools
        # across EVERY bot or unattended run path (even if invoked by exact name).
        if (_call_is_bot() or _call_is_unattended()) and tool_name in _unattended_dropped_mcp_tool_names(context):
            if context.telemetry is not None:
                context.telemetry.record(
                    model=_serving_model(context),
                    tool_name=tool_name,
                    success=False,
                    error_type="permission_denied",
                    error_detail=f"MCP tool {tool_name} is not in unattended_safe_tools",
                    repairs=len(repair_log),
                    served_model=served_model,
                    parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                    session_id=_row_session,
                    **_v2_call(tool_name, tool_use_id, success=False,
                               repair_log=repair_log, raw_call=_raw_call),
                )
            return ToolResultBlock(
                tool_use_id=tool_use_id,
                content=f"Permission denied for {tool_name} (not listed in unattended_safe_tools)",
                is_error=True,
            )

        # PILLARS SHADOW SEAM (observe-only, hooks/1.0 §3.1 pre_tool_use):
        # fires after the open SecurityGate allows or sends for approval (never
        # for calls the gate already denied), before the approval prompt.
        # Records the pillar's advisory allow/block answer with applied = 0.
        _shadow_seam_pre = getattr(context, "shadow_seam", None)
        if (
            _shadow_seam_pre is not None
            and decision.action != "DENY"
            and getattr(_shadow_seam_pre, "observes", lambda _p: False)("pre_tool_guard")
        ):
            _enqueue_pre_tool_guard_shadow(
                _shadow_seam_pre,
                tool=tool,
                tool_name=tool_name,
                tool_use_id=tool_use_id,
                parsed_input=parsed_input,
                gate_action=str(decision.action or "").lower(),
                ephemeral=ephemeral,
                session_id=_row_session,
            )

        if not decision.allowed:
            # Unattended runs (scheduled routines, unattended bot turns) fail closed
            # immediately unless the bot manifest explicitly opted into `approval_mode: ask`
            # and the decision is a confirmation prompt (never a DENY).
            if _call_is_unattended() and not (
                decision.requires_confirmation and _call_is_unattended_approval_allowed()
            ):
                if context.telemetry is not None:
                    context.telemetry.record(
                        model=_serving_model(context),
                        tool_name=tool_name,
                        success=False,
                        error_type="permission_denied",
                        error_detail=f"Unattended run refused approval-required tool {tool_name}: {decision.reason}",
                        repairs=len(repair_log),
                        served_model=served_model,
                        parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                        session_id=_row_session,
                        **_v2_call(tool_name, tool_use_id, success=False,
                                   repair_log=repair_log, raw_call=_raw_call),
                    )
                return ToolResultBlock(
                    tool_use_id=tool_use_id,
                    content=(
                        f"Permission denied for {tool_name}: unattended runs fail closed "
                        f"on approval-required actions"
                    ),
                    is_error=True,
                )
            # The gate's own queue is the fallback prompt. Resolved HERE, in
            # the one function every surface goes through, rather than wired
            # at each construction site — that is CROSS-CUTTING §2's lesson,
            # and `permission_prompt` being populated by NO site on ANY
            # surface is what it looks like when you rely on wiring instead.
            _prompt = context.permission_prompt
            _no_approver = False
            if _prompt is None and context.permission_checker is not None:
                _gate_req = getattr(context.permission_checker, "request_approval", None)
                if _gate_req is not None:
                    from prometheus.permissions.checker import SecurityGate as _SecurityGate

                    # A bare SecurityGate with _approval_queue=None has no operator
                    # channel wired (e.g. CLI / --once): request_approval() returns
                    # False immediately without asking anyone. Treat that as
                    # "no approver available" instead of mislabeling it "User denied",
                    # while keeping custom gates/wrappers that override request_approval
                    # working as before. The queue is read from the gate the method is
                    # BOUND to, which is where request_approval reads it and where the
                    # daemon wires it (security_gate._approval_queue): a wrapper that
                    # hands out an inner gate's request_approval asks that gate's queue.
                    if (
                        getattr(_gate_req, "__func__", None) is _SecurityGate.request_approval
                        and getattr(getattr(_gate_req, "__self__", None), "_approval_queue", None) is None
                    ):
                        _no_approver = True
                    else:
                        _prompt = _gate_req
            if decision.requires_confirmation and _prompt is not None:
                # THE ARGUMENTS ARE PART OF THE ASK. For a desktop action the
                # reason names the app and the verb; only the arguments say
                # what is actually being typed or clicked, and an approval
                # given without them is not consent to anything in particular.
                #
                # Passed as a keyword with a TypeError fallback, matching the
                # convention the evaluate() call above already uses: a
                # third-party `permission_prompt` with the old two-arg shape
                # keeps working and simply shows less.
                from prometheus.engine.tool_context import APPROVAL_REQUEST_ID as _APPROVAL_ASKED

                _APPROVAL_ASKED.set(None)
                try:
                    confirmed = await _prompt(
                        tool_name, decision.reason, arguments=tool_input,
                    )
                except TypeError:
                    global _LEGACY_PERMISSION_PROMPT_WARNED
                    if not _LEGACY_PERMISSION_PROMPT_WARNED:
                        log.warning(
                            "permission_prompt accepted as legacy signature "
                            "(no `arguments` kwarg); the operator will not be "
                            "shown the arguments being approved. Logging this "
                            "once per process.",
                        )
                        _LEGACY_PERMISSION_PROMPT_WARNED = True
                    confirmed = await _prompt(tool_name, decision.reason)
                _owner_approved = bool(confirmed) and bool(_owner_reason)
                _asked = _APPROVAL_ASKED.get()
                _APPROVAL_ASKED.set(None)
                if confirmed and _asked is not None and _asked[0] == tool_name:
                    _approved_request_id = _asked
                if not confirmed:
                    _deny_detail = (
                        f"User denied permission for {tool_name}: {_telemetry_reason(decision)}"
                        if decision.reason
                        else f"User denied permission for {tool_name}"
                    )
                    # The owner said no, or the approval timed out or failed: the model is told only that, never the
                    # gate's reason (which can name a path or a form the gate would let through without asking).
                    _deny_content = f"Permission denied for {tool_name}: {_OWNER_DECLINED_TEXT}"
                    if context.telemetry is not None:
                        context.telemetry.record(
                            model=_serving_model(context),
                            tool_name=tool_name,
                            success=False,
                            error_type="permission_denied",
                            error_detail=_deny_detail,
                            repairs=len(repair_log),
                            served_model=served_model,
                            parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                            session_id=_row_session,
                            **_v2_call(tool_name, tool_use_id, success=False,
                                       repair_log=repair_log, raw_call=_raw_call),
                        )
                    return ToolResultBlock(
                        tool_use_id=tool_use_id,
                        content=_deny_content,
                        is_error=True,
                    )
            elif decision.requires_confirmation and _no_approver:
                _no_approver_detail = (
                    f"No approver available for {tool_name}: {_telemetry_reason(decision)}"
                    if decision.reason
                    else f"No approver available for {tool_name}"
                )
                from prometheus.permissions.tool_paths import (
                    RELATIVE_PATH_RETRY_HINT as _RETRY_HINT,
                    is_relative_path_reason as _is_relative_reason,
                )

                _safety = bool(getattr(decision, "safety", False))
                _shown = _model_visible_reason(decision.reason, safety=_safety)
                if _shown and not _safety and _is_relative_reason(decision.reason):
                    _shown = f"{_shown} — {_RETRY_HINT}"
                _no_approver_content = (
                    f"Permission denied for {tool_name} (no approver available): {_shown}"
                    if _shown
                    else f"Permission denied for {tool_name} (no approver available)"
                )
                if context.telemetry is not None:
                    context.telemetry.record(
                        model=_serving_model(context),
                        tool_name=tool_name,
                        success=False,
                        error_type="permission_denied",
                        error_detail=_no_approver_detail,
                        repairs=len(repair_log),
                        served_model=served_model,
                        parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                        session_id=_row_session,
                        **_v2_call(tool_name, tool_use_id, success=False,
                                   repair_log=repair_log, raw_call=_raw_call),
                    )
                return ToolResultBlock(
                    tool_use_id=tool_use_id,
                    content=_no_approver_content,
                    is_error=True,
                )
            else:
                if context.telemetry is not None:
                    context.telemetry.record(
                        model=_serving_model(context),
                        tool_name=tool_name,
                        success=False,
                        error_type="permission_denied",
                        error_detail=_telemetry_reason(decision) or f"Permission denied for {tool_name}",
                        repairs=len(repair_log),
                        served_model=served_model,
                        parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                        session_id=_row_session,
                        **_v2_call(tool_name, tool_use_id, success=False,
                                   repair_log=repair_log, raw_call=_raw_call),
                    )
                return ToolResultBlock(
                    tool_use_id=tool_use_id,
                    content=(
                        _model_visible_reason(decision.reason, safety=bool(getattr(decision, "safety", False)))
                        or f"Permission denied for {tool_name}"
                    ),
                    is_error=True,
                )

    if _decided_path is None and context.permission_checker is None:
        # No gate (a bare loop, a test harness): the same resolution the gate would have been handed, so the tool
        # still opens one path through no link and the post-result hooks still know which file it was.
        try:
            from prometheus.permissions.tool_paths import gate_path_for as _gate_path_for

            _schema = tool.input_model.model_json_schema() if getattr(tool, "input_model", None) else None
            _cwd, _roots = _run_paths(context)
            _decided_path = _gate_path_for(tool_name, tool_input, schema=_schema, base=_cwd,
                                           write_base=_cwd if (_roots or _cwd_is_chosen_root(context, _cwd)) else None)[0] or None
        except Exception:  # noqa: BLE001 — without it the tool resolves its own argument, as it always did
            _decided_path = None

    if context.permission_checker is None:
        _shadow_seam_nogate = getattr(context, "shadow_seam", None)
        if _shadow_seam_nogate is not None and getattr(_shadow_seam_nogate, "observes", lambda _p: False)("pre_tool_guard"):
            _enqueue_pre_tool_guard_shadow(
                _shadow_seam_nogate,
                tool=tool,
                tool_name=tool_name,
                tool_use_id=tool_use_id,
                parsed_input=parsed_input,
                gate_action="none",
                ephemeral=ephemeral,
                session_id=_row_session,
            )

    _orch_pipeline = getattr(context, "orchestration_pipeline", None)
    _orch_run_key = _RUN_ORCH_KEY.get()
    _orch_pre_note: Any = None
    if _orch_pipeline is not None and _orch_run_key is not None and getattr(_orch_pipeline, "enabled", False):
        try:
            _orch_pre_note = _orch_pipeline.inspect_before_execute(
                _orch_run_key,
                tool_name=tool_name,
                tool_input=dict(tool_input) if isinstance(tool_input, dict) else {},
                cwd=str(_run_paths(context)[0]),
                decided_path=_decided_path,
            )
        except Exception:  # noqa: BLE001 - advisory guard must never break tool execution
            log.debug("orchestration inspect_before_execute failed", exc_info=True)
            _orch_pre_note = None

    from prometheus.tools.base import ToolExecutionContext
    # M5: bound tool execution so a hung tool can't freeze the turn/session.
    # The timeout wraps ONLY tool.execute() — not the permission prompt above,
    # which may legitimately wait on a human approval. A per-tool override
    # (execution_timeout_seconds) wins over the LoopContext default.
    _tool_override = getattr(tool, "execution_timeout_seconds", None)
    _timeout = _tool_override if _tool_override is not None else context.tool_timeout_seconds
    _t0 = time.monotonic()
    # Marks the span as a tool call for the one reader that must know: the
    # desktop door refuses to start from inside one (W3; engine/tool_context).
    # Set BEFORE wait_for so the task it creates inherits it.
    from prometheus.engine.tool_context import (
        APPROVAL_REQUEST_ID as _APPROVAL_REQUEST_ID,
        APPROVED_CARD as _APPROVED_CARD,
        OWNER_APPROVED as _OWNER_APPROVED,
        TOOL_EXECUTION as _TOOL_EXECUTION,
    )
    _tool_ctx_token = _TOOL_EXECUTION.set(tool_name or "?")
    _owner_approved_token = _OWNER_APPROVED.set(_owner_approved)
    _approved_card_token = _APPROVED_CARD.set(_owner_reason if _owner_approved else None)
    _approval_id_token = _APPROVAL_REQUEST_ID.set(_approved_request_id)
    try:
        result = await asyncio.wait_for(
            tool.execute(
                parsed_input,
                ToolExecutionContext(
                    cwd=_run_paths(context)[0],
                    metadata={
                        # Item W: the session's write boundary, when it has one.
                        "workspace_roots": _run_paths(context)[1],
                        # The path the gate ruled on, resolved (security/safe_fs.py).
                        **({"decided_path": _decided_path} if _decided_path else {}),
                        "tool_registry": context.tool_registry,
                        "ask_user_prompt": context.ask_user_prompt,
                        # Managed tasks: the creating session id, so task_create
                        # can resolve session_id + notify_target from trusted
                        # context rather than from (injected) tool arguments.
                        "session_id": context.session_id,
                        # The turn's own conversation, for DESCRIPTIVE readers
                        # (the skill-load counter). On the web path
                        # context.session_id is the shared routing namespace
                        # (#458), so it names no conversation. Never an
                        # origin/trust input — same rule as the telemetry rows.
                        "effective_session_id": (
                            effective_session_id if effective_session_id is not None
                            else context.session_id
                        ),
                        # Tools that write telemetry null the session for an
                        # ephemeral turn, as the tool_calls row does.
                        "ephemeral": ephemeral,
                        # What a worker spawned by this call inherits, and how
                        # big a window each route has (tasks/worker_route.py).
                        # Public facts only: never a URL or a credential.
                        "serving_route": _serving_route(context),
                        "context_window_for": _context_window_for(context),
                        # Gateway trust: whether the turn's request was the owner's (a group member's teaches
                        # nothing: the memory tool refuses), and who wrote it.
                        "turn_trusted": _turn_trust()[0],
                        "turn_author": _turn_trust()[1],
                        **(context.tool_metadata or {}),
                    },
                ),
            ),
            timeout=_timeout,
        )
    except asyncio.TimeoutError:
        _latency_ms = (time.monotonic() - _t0) * 1000.0
        log.error(
            "Tool %s exceeded %.0fs timeout and was cancelled", tool_name, _timeout,
        )
        if context.telemetry is not None:
            context.telemetry.record(
                model=_serving_model(context),
                tool_name=tool_name,
                success=False,
                retries=retries_used,
                latency_ms=_latency_ms,
                error_type="tool_timeout",
                error_detail=f"Tool execution exceeded {_timeout:.0f}s timeout",
                repairs=len(repair_log),
                served_model=served_model,
                parsed_tool_call=None if ephemeral else _call_json(tool_name, tool_input),
                session_id=_row_session,
                **_v2_call(tool_name, tool_use_id, success=False,
                           repair_log=repair_log, raw_call=_raw_call),
            )
        if getattr(context, "shadow_seam", None) is not None:
            try:
                from prometheus.pillars import shadow as _shadow_note

                _shadow_note.note_call(
                    tool=tool_name, ok=False, exit_nonzero=None,
                    result_chars=0, truncated=False,
                )
            except Exception:  # noqa: BLE001
                log.debug("pillars.shadow: could not note a timeout", exc_info=True)
        _timeout_result = ToolResultBlock(
            tool_use_id=tool_use_id,
            content=(
                f"Tool {tool_name} timed out after {_timeout:.0f}s and was "
                f"cancelled. If this tool legitimately needs longer, it can set "
                f"a higher execution_timeout_seconds."
            ),
            is_error=True,
        )
        if _orch_pipeline is not None and _orch_run_key is not None and getattr(_orch_pipeline, "enabled", False):
            _orch_to_hints: list[Any] = []
            try:
                _orch_to_hints = _orch_pipeline.observe_after_execute(
                    _orch_run_key,
                    tool_name=tool_name,
                    tool_input=dict(tool_input) if isinstance(tool_input, dict) else {},
                    output=_timeout_result.content,
                    is_error=True,
                    cwd=str(_run_paths(context)[0]),
                    decided_path=_decided_path,
                    pre_note=_orch_pre_note,
                )
            except Exception:  # noqa: BLE001 - advisory guard must never mask timeout
                log.debug("orchestration observe_after_execute failed on timeout", exc_info=True)
            if _orch_to_hints:
                _to_hint_lines = "\n".join(h.message for h in _orch_to_hints)
                _to_hint_codes = ",".join(h.code for h in _orch_to_hints)
                _timeout_result = ToolResultBlock(
                    tool_use_id=tool_use_id,
                    content=f"{_timeout_result.content}\n\n{_to_hint_lines}",
                    is_error=True,
                )
                _rec_run = getattr(context.telemetry, "record_run", None) if context.telemetry is not None else None
                if callable(_rec_run):
                    try:
                        _turn_f = _v2_pair_fields()
                        _rec_run(
                            "orchestration",
                            f"hint:{_to_hint_codes}",
                            "success",
                            summary={
                                "tool_name": tool_name,
                                "codes": [h.code for h in _orch_to_hints],
                                "tool_use_id": tool_use_id,
                            },
                            session_id=_row_session,
                            model=_serving_model(context),
                            round_index=_turn_f.get("round_index"),
                        )
                    except Exception:  # noqa: BLE001 - telemetry must not mask result
                        log.debug("orchestration record_run failed on timeout", exc_info=True)
        return _timeout_result
    finally:
        _TOOL_EXECUTION.reset(_tool_ctx_token)
        _OWNER_APPROVED.reset(_owner_approved_token)
        _APPROVED_CARD.reset(_approved_card_token)
        _APPROVAL_REQUEST_ID.reset(_approval_id_token)
    _latency_ms = (time.monotonic() - _t0) * 1000.0

    # WEAVE-PRESS: when a user-initiated bash command fails with
    # "command not found", check the Printing Press library for a
    # matching CLI and append a suggestion to the tool result. The
    # model relays this to the user, who decides whether to type
    # ``/press install <name>``. Never auto-installs; never fires for
    # background/automated sessions.
    augmented_output = result.output
    if (
        tool_name == "bash"
        and result.is_error
        and (context.tool_metadata or {}).get("printing_press") is not None
    ):
        try:
            from prometheus.permissions.checker import ORIGIN_USER
            if _run_origin(context) == ORIGIN_USER:
                press = context.tool_metadata["printing_press"]
                suggestion = await _maybe_suggest_printing_press(
                    press, result.output
                )
                if suggestion:
                    augmented_output = result.output + "\n\n" + suggestion
        except Exception:
            log.debug(
                "Printing Press suggestion hook failed", exc_info=True
            )

    # H1: per-result truncation (tool_result_max) BEFORE injection. Uses the
    # tool-aware strategies (bash tail, file head+tail, grep top-N, else hard
    # cap). Caps every result including errors — the cross-result budget skips
    # errors, so without this a giant error payload was unbounded. Telemetry
    # above already captured the untruncated error_detail for diagnostics.
    final_output = augmented_output
    if context.tool_result_max and context.tool_result_max > 0:
        from prometheus.context.truncation import ToolResultTruncator
        final_output = ToolResultTruncator(context.tool_result_max).truncate(
            tool_name, augmented_output,
        )

    tool_result = ToolResultBlock(
        tool_use_id=tool_use_id,
        content=final_output,
        is_error=result.is_error,
    )

    if getattr(context, "shadow_seam", None) is not None:
        try:
            from prometheus.pillars import shadow as _shadow_note

            _meta = getattr(result, "metadata", None) or {}
            _rc = _meta.get("returncode")
            _shadow_note.note_call(
                tool=tool_name,
                ok=not result.is_error,
                exit_nonzero=None if _rc is None else (int(_rc) != 0),
                result_chars=len(final_output),
                truncated=final_output != augmented_output,
            )
        except Exception:  # noqa: BLE001 - a shadow bug must never touch the turn
            log.debug("pillars.shadow: could not note a call", exc_info=True)

    # Sprint 3 / Golden Trace Capture: record telemetry with raw + parsed output.
    # The round's SERVING provider, not the context's: a local fallback's call
    # must not be flagged golden under the cloud provider that failed (T14).
    # The same name decides cloud-golden pair capture below.
    provider_name = _serving_provider_name(context)
    if context.telemetry is not None:
        import json as _json
        try:
            parsed_tool_json = _json.dumps({"name": tool_name, "input": tool_input}, default=str)
        except Exception:
            parsed_tool_json = None
        context.telemetry.record(
            model=_serving_model(context),
            tool_name=tool_name,
            success=not result.is_error,
            retries=retries_used,
            latency_ms=_latency_ms,
            # "ran and exited non-zero" is not "the call failed" — see
            # _classify_tool_error. Keeping both under tool_error made a
            # pytest run with failing tests look like a broken tool.
            error_type=_classify_tool_error(
                is_error=result.is_error,
                metadata=getattr(result, "metadata", None),
            ),
            # Capture the tool's own error message so `tool_error` rows are
            # diagnosable instead of blank (audit fix #4).
            #
            # EPHEMERAL: the row itself always lands — model, tool, success,
            # retries, latency, error_type, repairs are the denominators of
            # every success rate and cost report, and a missing row biases
            # them invisibly. Only the three content-bearing columns go null.
            # Note that `raw_model_output=None` also forces is_golden=0, which
            # keeps the row out of the nightly trajectories/ export.
            error_detail=(
                None if ephemeral
                else ((result.output or "")[:2000] if result.is_error else None)
            ),
            raw_model_output=None if ephemeral else raw_model_output,
            parsed_tool_call=None if ephemeral else parsed_tool_json,
            provider=provider_name,
            repairs=len(repair_log),
            served_model=served_model,
            # Fine-tuning capture: WHAT was called is not a trainable example
            # on its own — the situation that prompted it is the input half.
            # session_id joins back to lcm_messages for that context, and the
            # schema is stored as the model actually saw it rather than
            # re-derived from a registry that may have changed by export time.
            # Ephemeral turns null both, consistent with the content columns.
            session_id=None if ephemeral else (
                effective_session_id if effective_session_id is not None
                else context.session_id
            ),
            tool_schema=None if ephemeral else _tool_schema_json(context, tool_name),
            # Telemetry v2. The summary only on success: a failure's output is
            # already error_detail (spec 4.2, "NULL if the existing row
            # already stores it"). What the model was given, before the
            # post-result hooks below; ephemeral nulls it with the rest.
            **_v2_call(
                tool_name, tool_use_id, success=not result.is_error,
                repair_log=repair_log, raw_call=_raw_call,
                result_summary=(
                    None if result.is_error
                    else (final_output or "")[:_RESULT_SUMMARY_SOURCE_CHARS]
                ),
            ),
        )

    # Repair-pair flywheel: a successful execution completes any pending
    # pairs for this tool (retry_success / self_correction / malformed
    # recovery) and, when enabled, harvests cloud goldens. An execution
    # FAILURE with mode-misuse shape stashes a pending self-correction —
    # task_create's "'command' is required for local_bash tasks" is the
    # canonical live example (D2).
    if not result.is_error:
        if not ephemeral:
            _capture_success_pairs(
                context, tool_name, _original_tool_name, tool_input, provider_name
            )
    elif "is required" in (result.output or "")[:200]:
        _stash_pending_pair(
            context,
            tool_name,
            rejected_name=tool_name,
            rejected_input=tool_input,
            error=(result.output or "")[:500],
            source="self_correction",
        )

    # Sprint 10 / FL-4: record tool call for divergence detection. Scoped to
    # the task minted in ``run_loop``; without a task id there is nothing to
    # record against, and recording anyway is what grew an unbounded buffer
    # on every daemon for four months (see divergence.record_tool_call).
    if context.divergence_detector is not None and div_task_id is not None:
        try:
            context.divergence_detector.record_tool_call(
                tool_name=tool_name,
                args=tool_input,
                result=tool_result.content,
                success=not tool_result.is_error,
                task_id=div_task_id,
            )
        except Exception:
            log.debug("DivergenceDetector.record_tool_call raised", exc_info=True)

    # Post-tool hook (Sprint 2)
    if context.hook_executor is not None:
        from prometheus.hooks import HookEvent
        await context.hook_executor.execute(
            HookEvent.POST_TOOL_USE,
            {
                "tool_name": tool_name,
                "tool_input": tool_input,
                "tool_output": tool_result.content,
                "tool_is_error": tool_result.is_error,
                "event": HookEvent.POST_TOOL_USE.value,
            },
        )

    # Opt-in post-permission advisory orchestration guards (hint-only, never blocking).
    if _orch_pipeline is not None and _orch_run_key is not None and getattr(_orch_pipeline, "enabled", False):
        _orch_hints: list[Any] = []
        try:
            _orch_hints = _orch_pipeline.observe_after_execute(
                _orch_run_key,
                tool_name=tool_name,
                tool_input=dict(tool_input) if isinstance(tool_input, dict) else {},
                output=tool_result.content,
                is_error=tool_result.is_error,
                cwd=str(_run_paths(context)[0]),
                decided_path=_decided_path,
                pre_note=_orch_pre_note,
            )
        except Exception:  # noqa: BLE001 - advisory guard must never break tool execution
            log.debug("orchestration observe_after_execute failed", exc_info=True)
        if _orch_hints:
            _hint_lines = "\n".join(h.message for h in _orch_hints)
            _hint_codes = ",".join(h.code for h in _orch_hints)
            tool_result = ToolResultBlock(
                tool_use_id=tool_result.tool_use_id,
                content=f"{tool_result.content}\n\n{_hint_lines}" if tool_result.content else _hint_lines,
                is_error=tool_result.is_error,
            )
            # Record in subsystem_runs (never tool_calls) so one tool call is never counted twice.
            _rec_run = getattr(context.telemetry, "record_run", None) if context.telemetry is not None else None
            if callable(_rec_run):
                try:
                    _turn_f = _v2_pair_fields()
                    _rec_run(
                        "orchestration",
                        f"hint:{_hint_codes}",
                        "success",
                        summary={
                            "tool_name": tool_name,
                            "codes": [h.code for h in _orch_hints],
                            "tool_use_id": tool_use_id,
                        },
                        session_id=_row_session,
                        model=_serving_model(context),
                        round_index=_turn_f.get("round_index"),
                    )
                except Exception:  # noqa: BLE001 - telemetry must not mask result
                    log.debug("orchestration record_run failed", exc_info=True)

    # Sprint 20: Post-result hooks (e.g., LSP diagnostics — can modify result)
    if context.post_result_hooks:
        from prometheus.engine.tool_context import DECIDED_PATH as _DECIDED_PATH
        _decided_token = _DECIDED_PATH.set(_decided_path)
        try:
            for hook in context.post_result_hooks:
                try:
                    tool_result = await hook(tool_name, tool_input, tool_result)
                except Exception:
                    log.debug("Post-result hook failed", exc_info=True)
        finally:
            _DECIDED_PATH.reset(_decided_token)

    return tool_result


class AgentLoop:
    """High-level agent loop that wraps run_loop().

    Usage:
        provider = StubProvider(base_url="http://localhost:8080")
        loop = AgentLoop(provider=provider)
        result = loop.run(
            system_prompt="You are a helpful assistant.",
            user_message="What is 2+2?",
        )
        print(result.text)
    """

    def __init__(
        self,
        provider: ModelProvider,
        model: str = "qwen3.5-32b",
        max_tokens: int = 4096,
        max_turns: int = SHIPPED_MAX_TURNS,
        max_tool_iterations: int = SHIPPED_MAX_TOOL_ITERATIONS,
        max_tool_iterations_cloud: int | None = None,
        tool_registry=None,
        hook_executor=None,
        permission_checker=None,
        adapter=None,
        telemetry=None,
        cwd: Path | None = None,
        chosen_work_root: Path | None = None,
        model_router: object | None = None,
        shadow_seam: object | None = None,
        divergence_detector: object | None = None,
        post_result_hooks: list[object] | None = None,
        tool_loader: object | None = None,
        nudge: object | None = None,
        tool_metadata: dict[str, object] | None = None,
        file_mutation_verifier: object | None = None,
        tool_result_max: int = 0,
        compactor: object | None = None,
        memory_recall: object | None = None,
        tool_results_turn_budget: int = 8000,
        microcompact_after_turns: int = 3,
        microcompact_on_cloud: bool = False,
        infrastructure_in_hosted_prompt: bool = False,
        microcompact_keep_chars: int = 200,
        microcompact_keep_chars_no_lcm: int = 500,
        lcm_engine: object | None = None,
        profile_resolver: object | None = None,
        workspace_resolver: object | None = None,
        boot_project_prompt: str | None = None,
        project_prompt_builder: object | None = None,
        boot_memory_prompt: str | None = None,
        memory_prompt_builder: Callable[[], str | None] | None = None,
        checkpoint_store: object | None = None,
        fallback: object | None = None,
        output_caps: object | None = None,
        acting_agent: str | None = None,
        delegated_by: str | None = None,
        orchestration_pipeline: object | None = None,
    ) -> None:
        self._provider = provider
        # SPRINT-provider-fallback: where a terminal provider failure degrades to.
        self._fallback = fallback
        # Per-model output caps (LoopContext.output_caps).
        self._output_caps = output_caps
        # Delegation chain (blackboard protocol §10): the surface sets these
        # only when the feature is enabled; None otherwise.
        self._acting_agent = acting_agent
        self._delegated_by = delegated_by
        self._orchestration_pipeline = orchestration_pipeline
        self._model = model
        self._tool_result_max = tool_result_max
        self._compactor = compactor
        # Selector-survey 2026-08-11: these five were LoopContext fields with
        # config keys that only __main__.py threaded, so every daemon surface
        # ran on the dataclass defaults — invisible because the defaults
        # happened to EQUAL the live config values. Defaults here mirror the
        # LoopContext defaults so omitting them stays behavior-identical.
        self._tool_results_turn_budget = tool_results_turn_budget
        self._microcompact_after_turns = microcompact_after_turns
        self._microcompact_on_cloud = microcompact_on_cloud
        self._infrastructure_in_hosted_prompt = infrastructure_in_hosted_prompt
        self._microcompact_keep_chars = microcompact_keep_chars
        self._microcompact_keep_chars_no_lcm = microcompact_keep_chars_no_lcm
        self._profile_resolver = profile_resolver
        self._workspace_resolver = workspace_resolver
        self._boot_project_prompt = boot_project_prompt
        self._project_prompt_builder = project_prompt_builder
        self._boot_memory_prompt = boot_memory_prompt
        self._memory_prompt_builder = memory_prompt_builder
        self._checkpoint_store = checkpoint_store
        self._max_tokens = max_tokens
        self._max_turns = max_turns
        self._max_tool_iterations = max_tool_iterations
        self._max_tool_iterations_cloud = max_tool_iterations_cloud
        self._tool_registry = tool_registry
        self._hook_executor = hook_executor
        # Pillars shadow seam (a ShadowSeam, a live ShadowSlot, or None): the same object the web bridge's
        # LoopContext holds, forwarded per run so these surfaces are observed and switched like Beacon's.
        self._shadow_seam = shadow_seam
        self._permission_checker = permission_checker
        self._adapter = adapter
        self._telemetry = telemetry
        self._cwd = cwd or Path.cwd()
        # Only an explicit folder that IS the chosen root counts (see LoopContext.chosen_work_root).
        self._chosen_work_root = chosen_work_root if (cwd is not None and chosen_work_root is not None and Path(cwd) == Path(chosen_work_root)) else None
        self._post_task_hooks: list[Callable] = []
        self._tool_trace: list[dict] = []
        # Sprint 10
        self._model_router = model_router
        self._divergence_detector = divergence_detector
        # Sprint 20: LSP post-result hooks
        self._post_result_hooks = post_result_hooks
        # Tool Calling Middle Layer
        self._tool_loader = tool_loader
        # SUNRISE: PeriodicNudge for self-reflection every N turns. Forwarded
        # to LoopContext.nudge in run_async — run_loop owns the injection so
        # the web bridge's direct run_loop call is not left out.
        self._nudge = nudge
        # WEAVE-PRESS: opaque dict forwarded to ToolExecutionContext.metadata
        # so subsystems like the Printing Press hook can reach into the
        # registered registry without changing the LoopContext shape.
        self._tool_metadata = dict(tool_metadata) if tool_metadata else None
        # SPRINT-2 WS2: file-mutation verifier — see
        # prometheus/hooks/file_mutation_verifier.py. Optional; when None
        # the loop runs without verification (back-compat for benchmarks
        # and unit tests that build AgentLoop without supplying a config).
        self._file_mutation_verifier = file_mutation_verifier
        # PASSIVE RECALL (MEMORY-3 follow-up): PUBLIC — the daemon assigns
        # this after construction (same late-wiring pattern as
        # session_manager.lcm_engine) because the MemoryStore is built in
        # the extractor block, long after the AgentLoop. run_async reads it
        # at call time, so late assignment reaches every subsequent turn.
        self.memory_recall = memory_recall
        # LCM engine for the microcompactor's is_ingested check — PUBLIC for
        # the same reason as memory_recall above: the daemon builds the engine
        # ~370 lines after the AgentLoop and late-assigns it; run_async reads
        # the attribute per call.
        self.lcm_engine = lcm_engine

    def use_adapter(self, adapter: Any) -> None:
        """Build later runs, and the subagents they start, on *adapter*. A run under way keeps the one it has."""
        previous, self._adapter = self._adapter, adapter
        spawner = (self._tool_metadata or {}).get("subagent_spawner")
        if spawner is not None and getattr(spawner, "_adapter", None) is previous:
            spawner._adapter = adapter  # type: ignore[attr-defined]

    def add_post_task_hook(self, hook: Callable) -> None:
        """Append a callback invoked after each completed task.

        Hooks fire sequentially in registration order. Each hook receives
        ``(task_description, tool_trace, final_text)`` — ``final_text`` is
        the assistant's final reply for the turn, the only place the
        semantic outcome lives when every tool call succeeded mechanically
        (SkillCreator's Stage 1 gate reads it) — and should return a
        coroutine. One hook's failure does not block subsequent hooks.
        """
        self._post_task_hooks.append(hook)

    def set_post_task_hook(self, hook: Callable) -> None:
        """Back-compat: replace the hook list with a single hook."""
        self._post_task_hooks = [hook]

    @property
    def post_task_hooks(self) -> list[Callable]:
        """Read-only view of registered post-task hooks (for tests)."""
        return list(self._post_task_hooks)

    async def run_async(
        self,
        system_prompt: str,
        user_message: str = "",
        *,
        messages: list[ConversationMessage] | None = None,
        session_id: str | None = None,
        session_state: object | None = None,
        tool_choice: object | None = None,
        record_session_id: str | None = None,
        record_summary: dict | None = None,
        surface: str | None = None,
        held_profile: object | None = None,
    ) -> RunResult:
        """Run the agent loop asynchronously, return a RunResult.

        ``held_profile`` (an ``AgentProfile`` with ``held=True``) holds this run to that capability set, the way the
        web bridge's per-turn context does for a credential-derived voice origin (permissions/origins.py): the
        resolver returns it for every lookup, so the advertised schema AND the call path are cut to it.

        Phase 3.5: ``session_id`` is forwarded into LoopContext so the
        ModelRouter's per-session override lookup can fire (or bypass,
        for reserved IDs None/"system").

        SPRINT-2 WS1: ``session_state`` is the live ChatSession (or any
        object exposing ``drain_steers() -> str | None``). When supplied,
        the loop drains queued steers before each model call. None for
        contexts without a persistent session (benchmarks, evals, cron).

        #454 — ``tools=`` was REMOVED, not honoured. It appeared in this
        signature and nowhere in the body: the loop resolves its catalog from
        ``context.tool_loader`` / ``context.tool_registry``, so a caller handing
        over a restricted list silently got the FULL registry. Deleting it
        converts that silent wrong answer into a loud TypeError. The lever that
        actually restricts a turn is ``tool_choice`` — forwarded to
        :func:`run_loop`, where ``"none"`` empties the schema AND sets
        ``suppress_tools`` so the provider drops the grammar entirely. That is
        what the ``/benchmark`` paths (which passed ``tools=[]`` wanting a
        tool-free turn) should have been calling all along. ``None`` (the
        default) leaves ``run_loop``'s own resolution untouched — byte-identical
        to today for every caller that does not pass it.

        ``record_session_id`` / ``record_summary`` (WP-X.21 T4) are RECORD-ONLY:
        the id a run with no session of its own files its telemetry rows under,
        and extra keys for its tool_advertisement row. ``session_id`` — the
        permission origin and the router's lookup — is unaffected by them.

        ``surface`` (telemetry v2) names the caller's front door for the
        turn's ``turns``/``responses`` rows; record-only, like the two above.
        """
        # PAUSE EVERYTHING (engine/pause.py): the turn runs as a task of its own, so a pause cancels THIS turn and
        # nothing else. Telegram, Slack, Discord and the benchmark commands call here, some inline in a long-lived
        # poller task a pause must never cancel. Re-entered once inside the new task (marked as the turn's own task);
        # called through the class, so the body below stays this method's own. A pause reaches the caller as Paused.
        if not _in_own_turn_task():
            async def _as_turn() -> RunResult:
                own = asyncio.current_task()
                if own is None:  # never: run_as_turn runs this coroutine as a task
                    raise RuntimeError("a turn with no task of its own")
                _IN_TURN_TASK.set(weakref.ref(own))
                return await AgentLoop.run_async(
                    self, system_prompt, user_message, messages=messages, session_id=session_id,
                    session_state=session_state, tool_choice=tool_choice, record_session_id=record_session_id,
                    record_summary=record_summary, surface=surface, held_profile=held_profile)

            return await _pause.run_as_turn(_as_turn())
        if messages is not None:
            messages = list(messages)  # shallow copy — run_loop mutates in place
            if not user_message:
                for msg in reversed(messages):
                    if msg.role == "user":
                        user_message = msg.text
                        break
        else:
            messages = [ConversationMessage.from_user_text(user_message)]

        context = LoopContext(
            provider=self._provider,
            model=self._model,
            fallback=self._fallback,
            output_caps=self._output_caps,
            system_prompt=system_prompt,
            max_tokens=self._max_tokens,
            max_turns=self._max_turns,
            max_tool_iterations=self._max_tool_iterations,
            max_tool_iterations_cloud=self._max_tool_iterations_cloud,
            tool_registry=self._tool_registry,
            hook_executor=self._hook_executor,
            shadow_seam=self._shadow_seam,
            permission_checker=self._permission_checker,
            adapter=self._adapter,
            telemetry=self._telemetry,
            cwd=self._cwd,
            chosen_work_root=self._chosen_work_root,
            model_router=self._model_router,
            divergence_detector=self._divergence_detector,
            post_result_hooks=self._post_result_hooks,
            tool_loader=self._tool_loader,
            tool_metadata=self._tool_metadata,
            acting_agent=self._acting_agent,
            delegated_by=self._delegated_by,
            orchestration_pipeline=self._orchestration_pipeline,
            session_id=session_id,
            session_state=session_state,
            file_mutation_verifier=self._file_mutation_verifier,
            tool_result_max=self._tool_result_max,
            tool_results_turn_budget=self._tool_results_turn_budget,
            microcompact_after_turns=self._microcompact_after_turns,
            microcompact_on_cloud=self._microcompact_on_cloud,
            infrastructure_in_hosted_prompt=self._infrastructure_in_hosted_prompt,
            microcompact_keep_chars=self._microcompact_keep_chars,
            microcompact_keep_chars_no_lcm=self._microcompact_keep_chars_no_lcm,
            compactor=self._compactor,
            memory_recall=self.memory_recall,
            lcm_engine=self.lcm_engine,
            profile_resolver=self._profile_resolver,
            workspace_resolver=self._workspace_resolver,
            boot_project_prompt=self._boot_project_prompt,
            project_prompt_builder=self._project_prompt_builder,
            boot_memory_prompt=self._boot_memory_prompt,
            memory_prompt_builder=self._memory_prompt_builder,
            checkpoint_store=self._checkpoint_store,
            # The nudge USED to be injected below, in the `async for` body.
            # That made it AgentLoop-only, so no web / Beacon / Bridge turn
            # ever saw it — the parity guard could not catch it either,
            # because it compares LoopContext FIELDS and this was not one.
            # It is now a field, so both loops get it and both guards apply.
            nudge=self._nudge,
        )
        if held_profile is not None:
            # This run is held to one capability set whatever the session's own profile says (POST /api/chat for a
            # marked device). The field is forwarded above as is, so the web bridge's own context stays in step.
            context.profile_resolver = lambda *a, _p=held_profile: _p

        last_text = ""
        last_usage = UsageSnapshot()
        served_model: str | None = None
        turns = 0
        self._tool_trace = []
        # Each call's input, by tool_use id, so a trace entry can say WHAT was
        # called — SkillRefiner needs the name a `skill` call loaded. Held under
        # its own key: the prompt formatters read "arguments", and changing
        # what SkillCreator's generation prompt shows is a separate decision.
        started_inputs: dict[str, dict] = {}

        async for event, usage in run_loop(
            context, messages, tool_choice=tool_choice,
            # Record-only: see run_loop. POST /api/chat and subagents pass one.
            record_session_id=record_session_id,
            record_summary=record_summary,
            surface=surface,
        ):
            if isinstance(event, AssistantTurnComplete):
                last_text = event.message.text
                last_usage = event.usage
                served_model = event.served_model or served_model
                turns += 1
            elif isinstance(event, ToolExecutionStarted):
                started_inputs[event.tool_use_id] = dict(event.tool_input or {})
            elif isinstance(event, ToolExecutionCompleted):
                self._tool_trace.append({
                    "tool_name": event.tool_name,
                    "tool_input": started_inputs.pop(event.tool_use_id, {}),
                    "result": (event.output or "")[:200],
                    "is_error": event.is_error,
                })
            elif isinstance(event, AssistantTextDelta):
                pass  # streaming deltas — consumed silently here

        result = RunResult(
            text=last_text,
            messages=messages,
            usage=last_usage,
            turns=turns,
            served_model=served_model,
        )

        # Post-task learning hooks — fire each in registration order;
        # a failing hook does not block subsequent hooks.
        #
        # EPHEMERAL: skipped entirely. The hooks are handed
        # ``hook(user_message, tool_trace, last_text)`` — ``user_message`` is
        # the raw text the user typed, ``last_text`` the assistant's final
        # reply (the turn's semantic outcome, which SkillCreator's Stage 1
        # gate reads). SkillCreator sends the message to the model as the
        # ``task_description`` of a skill-generation prompt and writes the
        # result to ``~/.prometheus/skills/auto/<name>.md``, then emits a
        # ``skill_created`` signal whose payload carries ``trigger_task`` (the
        # message's first 200 chars) into ``telemetry.signal_events``. The
        # trace is still drained below so it cannot leak into the next turn.
        from prometheus.engine.tool_context import turn_trust_of as _turn_trust_of

        if self._post_task_hooks and self._tool_trace:
            if is_session_ephemeral(session_id):
                log.debug(
                    "Ephemeral session %s — skipping %d post-task hook(s)",
                    session_id, len(self._post_task_hooks),
                )
            elif not _turn_trust_of(messages or [])[0]:
                # Gateway trust: SkillCreator / SkillRefiner learn only from the owner's own requests, never from a
                # turn a group member wrote.
                log.debug(
                    "Turn in %s was a group member's — skipping %d post-task hook(s)",
                    session_id, len(self._post_task_hooks),
                )
            else:
                for hook in self._post_task_hooks:
                    try:
                        await hook(user_message, self._tool_trace, last_text)
                    except Exception:
                        log.debug(
                            "Post-task hook %s failed",
                            getattr(hook, "__qualname__", repr(hook)),
                            exc_info=True,
                        )
            self._tool_trace = []

        return result

    def run(
        self,
        system_prompt: str,
        user_message: str = "",
        *,
        messages: list[ConversationMessage] | None = None,
        session_id: str | None = None,
        tool_choice: object | None = None,
    ) -> RunResult:
        """Synchronous entry point — wraps run_async() via asyncio.run().

        #454: ``tools=`` removed (it was never read); ``tool_choice`` is the
        lever that actually restricts a turn. See :meth:`run_async`.
        """
        return asyncio.run(
            self.run_async(
                system_prompt,
                user_message,
                messages=messages,
                session_id=session_id,
                tool_choice=tool_choice,
            )
        )
