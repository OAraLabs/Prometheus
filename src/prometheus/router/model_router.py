"""Model Router — selects provider + adapter for each request.

Combines:
- Hermes smart_model_routing (classify simple vs complex)
- OpenClaw fallback chain (graceful degradation)
- Claude Code subagent isolation (escalation to cloud)
- Prometheus adapter auto-adjustment (formatter/strictness per provider)

The router SELECTS. It does not EXECUTE. The agent loop still runs.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from collections.abc import Mapping
from typing import Any, Callable, Optional

from prometheus.providers.anthropic_models import CLAUDE_OPUS_5_6, CLAUDE_SONNET_5_6
from prometheus.providers.anthropic_models import CLAUDE_HAIKU, CLAUDE_OPUS, CLAUDE_RUNTIME_DEFAULT, CLAUDE_SONNET
from prometheus.router.route_tool_calls import RouteToolCalls

log = logging.getLogger(__name__)


# ── Task classification (relocated from adapter/router.py in Phase 1) ─────────
#
# Phase 1 of GRAFT-ROUTER-WIRE: TaskType, TaskClassification, and TaskClassifier
# live here now in addition to the adapter/router.py copy. This duplication is
# intentional for the zero-behavior-change guarantee — adapter/router.py is
# still the live path until Phase 2 flips the switch. Phase 1.5 will integrate
# TaskClassifier into ModelRouter.route() via a new _route_by_task_type branch.


class TaskType(Enum):
    """Task classification types for routing decisions."""
    CODE_GENERATION = "code_generation"
    REASONING = "reasoning"
    QUICK_ANSWER = "quick_answer"
    CREATIVE = "creative"
    TOOL_HEAVY = "tool_heavy"


@dataclass
class TaskClassification:
    """Result of classifying a user message."""
    task_type: TaskType
    confidence: float  # 0.0 - 1.0
    matched_tokens: list[str]
    reason: str


class TaskClassifier:
    """
    Classify incoming tasks for routing decisions.

    Uses token-based scoring similar to leaky's PortRuntime.route_prompt().
    No LLM calls — pure heuristics for speed.
    """

    # Token sets for each task type (like leaky's module name matching)
    TASK_TOKENS: dict[TaskType, set[str]] = {
        TaskType.CODE_GENERATION: {
            "write", "create", "implement", "code", "function", "class",
            "script", "program", "fix", "debug", "refactor", "optimize",
            "python", "javascript", "typescript", "rust", "go", "java",
            "api", "endpoint", "database", "query", "sql", "schema",
            "test", "unittest", "pytest", "module", "package", "library",
        },
        TaskType.REASONING: {
            "explain", "why", "how", "analyze", "compare", "evaluate",
            "assess", "think", "reason", "consider", "implications",
            "consequences", "pros", "cons", "tradeoffs", "advantages",
            "disadvantages", "strategy", "approach", "plan", "design",
            "architect", "review", "critique", "weigh",
        },
        TaskType.QUICK_ANSWER: {
            "what", "who", "when", "where", "which", "define",
            "definition", "meaning", "list", "name", "give",
            "is", "are", "does", "can", "will", "would",
        },
        TaskType.CREATIVE: {
            "story", "poem", "song", "essay", "article", "creative",
            "imaginative", "fictional", "narrative", "roleplay",
            "pretend", "imagine", "scenario", "character", "dialogue",
            "compose", "draft", "author",
        },
        TaskType.TOOL_HEAVY: {
            "search", "find", "look", "fetch", "download", "browse",
            "file", "directory", "folder", "read", "edit",
            "delete", "run", "execute", "bash", "shell", "command",
            "terminal", "dashboard", "serve", "http", "server",
            "git", "commit", "push", "pull", "deploy",
        },
    }

    # Message length thresholds
    SHORT_MSG_CHARS = 50
    LONG_MSG_CHARS = 500

    def classify(
        self,
        message: str,
        tool_mentions: Optional[list[str]] = None,
    ) -> TaskClassification:
        """
        Classify a message using token-based scoring.

        Algorithm (adapted from leaky runtime.py):
        1. Tokenize message (split on whitespace and punctuation)
        2. Score each task type by token overlap
        3. Apply length-based adjustments
        4. Apply tool-mention boosts
        5. Return highest-scoring type with confidence
        """
        # Tokenize (leaky pattern: split on / - and whitespace)
        tokens = set(
            token.lower()
            for token in re.split(r'[\s/\-_.,;:!?\'"()\[\]{}]+', message)
            if token and len(token) > 1
        )

        # Score each task type
        scores: dict[TaskType, float] = {}
        matched: dict[TaskType, list[str]] = {}

        for task_type, task_tokens in self.TASK_TOKENS.items():
            overlap = tokens & task_tokens
            scores[task_type] = len(overlap)
            matched[task_type] = list(overlap)

        # Apply adjustments
        msg_len = len(message)

        # Short messages favor quick answers
        if msg_len < self.SHORT_MSG_CHARS:
            scores[TaskType.QUICK_ANSWER] += 1.0

        # Long messages favor reasoning/code
        if msg_len > self.LONG_MSG_CHARS:
            scores[TaskType.REASONING] += 0.5
            scores[TaskType.CODE_GENERATION] += 0.5

        # Code blocks strongly indicate code generation
        if "```" in message or "`" in message:
            scores[TaskType.CODE_GENERATION] += 2.0

        # Tool mentions boost TOOL_HEAVY
        if tool_mentions:
            scores[TaskType.TOOL_HEAVY] += len(tool_mentions) * 0.5

        # Find best match
        best_type = max(scores, key=lambda t: scores[t])
        best_score = scores[best_type]
        total_score = sum(scores.values()) or 1.0

        # Confidence is relative score
        confidence = min(best_score / total_score, 1.0) if best_score > 0 else 0.3

        # Default to REASONING if no clear signal
        if best_score == 0:
            best_type = TaskType.REASONING
            confidence = 0.3
            matched[best_type] = []

        return TaskClassification(
            task_type=best_type,
            confidence=confidence,
            matched_tokens=matched[best_type],
            reason=f"tokens={best_score:.1f}, len={msg_len}, conf={confidence:.2f}",
        )


class RouteReason(str, Enum):
    """Why a particular provider was chosen."""

    PRIMARY = "primary"
    USER_OVERRIDE = "user_override"
    SMART_SIMPLE = "smart_simple"
    SMART_COMPLEX = "smart_complex"
    TASK_RULE = "task_rule"        # Phase 1.5: TaskClassifier matched a config rule
    ESCALATION = "escalation"
    FALLBACK = "fallback"
    QUEUE = "queue"


@dataclass
class RouteDecision:
    """Everything the agent loop needs to handle this turn."""

    provider: Any              # ModelProvider instance
    adapter: Any               # ModelAdapter instance
    reason: RouteReason
    use_subagent: bool = False
    model_name: str = ""
    provider_name: str = ""
    cost_warning: str | None = None
    # The registry name of the local box serving this decision (`/4090`), or
    # None for the primary and for cloud overrides. Downstream reads it for the
    # context window (that backend's REPORTED n_ctx) and the identity line.
    backend: str | None = None
    # The picker key this decision serves (`qwen`, `qwen:qwen3.8-flash`,
    # `4090`, `local` for the primary), when there is one: what a worker this
    # turn spawns inherits (tasks/worker_route.py). None for a route the
    # catalog does not name (a task rule, smart routing, escalation).
    key: str | None = None


@dataclass
class RoutingRule:
    """A rule mapping a classified task type to a provider+model.

    Phase 1.5: consumed by ModelRouter._route_by_task_type(). Configured under
    `router.rules` in prometheus.yaml.
    """
    task_type: TaskType
    provider: str
    model: str
    base_url: Optional[str] = None
    min_confidence: float = 0.0
    # The rest of the rule's provider config (api_key_env, timeout, ...),
    # passed to ProviderRegistry.create with provider, model and base_url.
    # load_router_config admits only keys the provider reads.
    provider_options: dict[str, Any] = field(default_factory=dict)


@dataclass
class RouterConfig:
    """Loaded from prometheus.yaml router: section."""

    fallback_chain: list[dict] = field(default_factory=list)

    # Task-type rules (Phase 1.5)
    task_rules: list[RoutingRule] = field(default_factory=list)

    # Smart routing
    smart_routing_enabled: bool = False
    max_simple_chars: int = 160
    max_simple_words: int = 28
    simple_provider: dict | None = None

    # Escalation
    escalation_enabled: bool = False
    escalation_provider: dict | None = None
    escalation_as_subagent: bool = True
    escalation_budget_usd: float = 1.00

    # Per-session user overrides (Phase 4: /claude, /gpt, /gemini, /xai, /grok, /local, /route)
    # overrides_enabled=False → direct-mode commands are no-ops (reply with warning, don't crash)
    # overrides_sticky=True  → overrides persist until /local
    # overrides_sticky=False → overrides auto-clear after one route() call (one-shot mode)
    overrides_enabled: bool = True
    overrides_sticky: bool = True

    # What read_router_config refused, one line per entry, naming the entry
    # and the key. load_router_config logs each as a WARNING at boot, and
    # /doctor shows them. A refused entry is skipped; the daemon still starts.
    problems: list[str] = field(default_factory=list)


# ── Per-session override (Phase 3.5) ──────────────────────────────

# Session IDs that MUST NEVER match an override. Passing one of these to
# get_override_for_session() always returns None. Eval runners, benchmarks,
# smoke tests, cron-dispatched paths, and SENTINEL-adjacent code should use
# "system" (or leave LoopContext.session_id as None) so user-set overrides
# can never leak into system-invocation flows.
_RESERVED_NO_OVERRIDE_SESSION_IDS: frozenset[str | None] = frozenset({None, "system"})


@dataclass
class ProviderOverride:
    """A user-set override entry stored per session_id on the router.

    Built lazily — the provider + adapter are None until first route() call
    for that session, which populates them via ProviderRegistry.create() and
    ModelRouter._adapter_for().
    """
    provider_config: dict           # source config (for diagnostics + lazy rebuild)
    provider: Any | None = None     # ModelProvider instance (lazy)
    adapter: Any | None = None      # ModelAdapter instance (lazy)
    adapter_built_on: Any = None    # the router's adapter that ``adapter`` is a copy of
    # The picker key the surface was given (`claude`, `qwen:qwen3.8-flash`,
    # `4090`) — what is stored, and what a boot resolves again. None when the
    # caller set a raw config without one.
    key: str | None = None
    # True when this choice has a row in the durable store, so dropping it
    # must delete that row.
    persisted: bool = False


# -- Provider override presets for /claude, /gpt, etc. --

# Values are heterogeneous (str + the bool `vision`), so this is not dict[str, str].
OVERRIDE_PRESETS: dict[str, dict[str, Any]] = {
    "claude": {
        "provider": "anthropic",
        "api_key_env": "ANTHROPIC_API_KEY",
        # DECLARED, never inferred from the model name. A `*-vl-*` heuristic gets the
        # next model that breaks the convention wrong, and the failure mode is a
        # dropped picture. Absent means False everywhere that reads this.
        "vision": True,
        # Haiku 5.5 (Haiku 4.5 until 2027-01-01): cheap + fast for
        # interactive chat. Users wanting a heavier model can set an explicit
        # slash_commands.claude block in prometheus.yaml — see
        # resolve_slash_command_target() below. The value lives in
        # providers/anthropic_models.py with every other Claude default.
        "model": CLAUDE_RUNTIME_DEFAULT,
    },
    "gpt": {
        "provider": "openai",
        "api_key_env": "OPENAI_API_KEY",
        # gpt-5.6-luna, not gpt-4o: same "cheap + fast for interactive chat"
        # intent this preset has always had, on the current generation.
        # $0.20/$1.20 per Mtok vs gpt-4o's $2.50/$10 — an order of magnitude
        # cheaper AND newer (developers.openai.com/api/docs/pricing, 2026-09-21).
        "model": "gpt-5.6-luna",
    },
    "gemini": {
        "provider": "gemini",
        "api_key_env": "GEMINI_API_KEY",
        # Google's named replacement for gemini-2.5-flash (routed there from 2026-12-01); see CLOUD_DEFAULTS.
        "model": "gemini-3.5-flash-lite",
    },
    "xai": {
        "provider": "xai",
        "api_key_env": "XAI_API_KEY",
        # The newest grok must be requested by its EXACT name: probed 2026-07-10 on the SuperGrok OAuth surface,
        # "grok-3"/"grok-4"/"grok-4-latest" were all silently served as grok-4.3. grok-4.7: probed 2026-12-02 on the SuperGrok OAuth surface: the response's reported model was grok-4.7 for "grok-4.7" and grok-4.5 for "grok-4.5", while "grok-4-latest" is still served as grok-4.3.
        "model": "grok-4.7",
    },
    # -- CLOUD EXPANSION (2026-07) --
    "deepseek": {
        "provider": "deepseek",
        "api_key_env": "DEEPSEEK_API_KEY",
        # `deepseek-flash` is the CURRENT name; `deepseek-v4-flash` is a legacy
        # alias DeepSeek still accepts (api-docs.deepseek.com/quick_start/pricing,
        # read 2026-09-21). Both are priced identically in cost.py so a config
        # still pinning the old name bills correctly. The reasoning flagship is
        # deepseek-v4-pro — pin it via slash_commands.deepseek in prometheus.yaml.
        # The pre-V4 aliases (deepseek-chat / deepseek-reasoner) are deprecated.
        "model": "deepseek-flash",
    },
    "kimi": {
        "provider": "kimi",
        "api_key_env": "MOONSHOT_API_KEY",
        "model": "kimi-k2.6",
    },
    "glm": {
        "provider": "glm",
        "api_key_env": "ZAI_API_KEY",
        # glm-5.3 supersedes glm-5.2 at the SAME price ($1.40/$4.40 per Mtok —
        # docs.z.ai/guides/overview/pricing, read 2026-09-21), so this is a
        # free upgrade. glm-5.2 stays priced in cost.py for existing configs.
        "model": "glm-5.3",
    },
    "mimo": {
        "provider": "mimo",
        "api_key_env": "MIMO_API_KEY",
        # Xiaomi names mimo-v2.6-pro as the system replacement for mimo-v2.5-pro,
        # at the same price: requests for v2.5-pro were routed to it from
        # 2026-10-14, and the old ids stopped working on 2026-10-21
        # (mimo.mi.com/docs/en-US/updates/deprecate, read 2027-01-01).
        "model": "mimo-v2.6-pro",
    },
    "qwen": {
        "provider": "qwen",
        "api_key_env": "QWEN_API_KEY",
        # Base URL comes from CLOUD_DEFAULTS["qwen"] (international
        # pay-as-you-go). Alibaba's subscription plans are different hosts with
        # different keys — see the CLOUD_DEFAULTS comment, and set
        # slash_commands.qwen.base_url to switch. qwen4-max since 2027-01-01:
        # Alibaba's newest flagship, and cheaper than 3.8-max ($1.5 / $4.5 on
        # its model page, read 2027-01-01, against the $2 / $6 in cost.py). It
        # thinks by default, and a cloud Qwen is sent nothing about thinking,
        # side calls included.
        "model": "qwen4-max",
    },
}

# Known slash commands that route through OVERRIDE_PRESETS. Used by
# log_slash_command_wiring() at startup and by tests.
SLASH_COMMAND_NAMES: tuple[str, ...] = (
    "claude", "gpt", "gemini", "xai", "deepseek", "kimi", "glm", "mimo", "qwen",
)

# Selectable models per preset — the allowlist behind the flattened
# GET /api/models catalog and the `/qwen <model>` argument.
#
# THIS LIST EXISTS FOR VERSION SELECTION. A preset with one entry gives the
# Models tab nothing to offer, which defeats the point: the tab becomes a
# provider switcher rather than a model switcher. Every entry below is a model
# the provider's OWN model-list page carries (verified 2026-09-21), so a preset
# should be single-entry only when there is a documented reason (none is
# today; xai was until it gained a second name served as itself, 2026-12-02).
#
# THESE LISTS ARE DELIBERATELY CONSERVATIVE. They carry only names verified
# against provider docs at the time of writing, because a wrong name is a
# runtime 404 that looks like a Prometheus bug. Providers ship models far
# faster than this file is edited, so the list is meant to be OVERRIDDEN:
# `slash_commands.<key>.models` in prometheus.yaml replaces it wholesale, and
# needs no release. A preset absent here offers just its default model.
#
# Enumerating the provider instead was considered and rejected: xAI returns
# 403 on GET /v1/models for standard SuperGrok subscribers even though
# chat/completions works (see providers/xai_oauth.py), so discovery cannot be
# relied on uniformly. The list is configured, not enumerated.
PRESET_MODEL_CHOICES: dict[str, tuple[str, ...]] = {
    # The default first, then the rest of the current family, then earlier
    # models Anthropic still serves. Nothing retired or deprecated
    # (providers/anthropic_models.py; tests/test_catalog_retired_models.py).
    # The default is one of the current family, so it is listed once.
    "claude": tuple(dict.fromkeys((
        CLAUDE_RUNTIME_DEFAULT,
        CLAUDE_HAIKU,
        CLAUDE_SONNET,
        CLAUDE_OPUS,
        CLAUDE_SONNET_5_6,
        # Needs 30-day data retention on the account, or every request is a 400 (model page, read 2027-01-01).
        CLAUDE_OPUS_5_6,
        # The /claude default until 2027-01-01; still served, not deprecated (deprecations page, read 2027-01-01).
        "claude-haiku-4-5-20251001",
        "claude-sonnet-5",
        "claude-opus-5",
        "claude-sonnet-4-6",
    ))),
    "gpt": (
        "gpt-5.6-luna",
        "gpt-5.6-terra",
        "gpt-5.6-sol",
        # Answers only: OpenAI allows no tool calls for GPT-6 Astra over Chat
        # Completions ("tool calling requires Responses"), which is the API
        # every OpenAI route here speaks. A turn that calls a tool fails.
        "gpt-6-astra",
        # Shut down 2026-12-11; OpenAI names gpt-6-luna as the replacement
        # (deprecations page, read 2027-01-01). Still listed because taking a
        # model off this list deletes every session's saved choice of it at the
        # next restart; a later change handles saved models first. The GPT-6
        # models are priced but not offered until each passes a real tool-call
        # test over Chat Completions.
        "gpt-5-nano",
    ),
    # The replacements Google names for gemini-2.5-flash and gemini-2.5-pro (deprecations page, read 2026-11-23),
    # then the stable Gemini 4 models, each with function calling (models page, read 2027-01-01).
    "gemini": (
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-helium",
    ),
    "deepseek": ("deepseek-flash", "deepseek-v4-pro"),
    "glm": ("glm-5.3", "glm-5.4", "glm-5.3-flash", "glm-5.3-flashx"),
    "kimi": (
        "kimi-k2.6",
        "kimi-k3",
        "kimi-k2.7-code",
        "kimi-k2.7-code-highspeed",
    ),
    "mimo": ("mimo-v2.6-pro", "mimo-v2.6-flash"),
    "qwen": (
        # The current commercial text family per Alibaba's own model list
        # (2026-09-21). qwen3.7-max is NOT on it any more — its PRICING row
        # stays for anyone still pinning it, since the model string is
        # free-form, but it is no longer offered as a choice.
        #
        # Alibaba's newest flagship (model page, 2026-11-23), the default since 2027-01-01. Also on the Token
        # Plan's model list; not on the Coding Plan, which keeps its own list (providers/plans.py).
        "qwen4-max",
        # Still priced, with no retirement notice, though Alibaba no longer lists it under "Select Model" (read
        # 2027-01-01). Kept, so a session that saved it keeps it.
        "qwen3.8-max",
        "qwen3.8-flash",
        "qwen3.7-plus",
    ),
    # xai offers only EXACT names a probe saw served as themselves: "grok-3"/"grok-4"/"grok-4-latest" are silently
    # served as grok-4.3 on the OAuth surface (probed 2026-07-10, again 2026-12-02), so offering them would be offering
    # models the user does not actually get. grok-4.7 and grok-4.5 each reported their own name (2026-12-02).
    "xai": (
        "grok-4.7",
        "grok-4.5",
    ),
}

# Separator between a preset key and a specific model in a catalog key
# ("qwen:qwen3.7-plus"). Split on the FIRST occurrence only, so a model name
# containing a colon still round-trips.
MODEL_KEY_SEPARATOR = ":"

# Track which slash commands we've already warned about falling back to
# the hardcoded preset. Set semantics: warn once per process per command,
# not once per Telegram message.
_FALLBACK_WARNED: set[str] = set()


def resolve_slash_command_target(
    command_name: str,
    prometheus_config: dict[str, Any] | None = None,
) -> dict[str, str] | None:
    """Resolve provider + model for a slash command.

    Looks up ``prometheus_config["slash_commands"][command_name]`` first;
    merges any ``provider`` / ``model`` / ``api_key_env`` / ``base_url`` keys
    over the matching :data:`OVERRIDE_PRESETS` entry. If the user's config is missing
    the section or the specific command, falls back to the preset alone and
    emits a one-time WARN log so the user knows the daemon used a default.

    Returns ``None`` for unknown command names (i.e., names that don't exist
    in :data:`OVERRIDE_PRESETS`).
    """
    default_preset = OVERRIDE_PRESETS.get(command_name)
    if default_preset is None:
        # Not a cloud preset — a configured local backend resolves through the
        # SAME function, so `/4090` and `/claude` are one code path from here on.
        return resolve_backend_target(command_name, prometheus_config)

    cfg = prometheus_config or {}
    slash_section = cfg.get("slash_commands") or {}
    user_entry = slash_section.get(command_name) or {}

    # A subscription plan with its own models (providers/plans.py) supplies the default model when the user's config
    # names none: Kimi Code serves `kimi-for-coding`, not the pay-as-you-go default. The plan is read from the
    # endpoint variable at call time, so a plan saved over REST applies to the next resolution with no restart.
    from prometheus.providers.plans import active_plan_models

    plan_models = active_plan_models(command_name, cfg)

    if not user_entry:
        if plan_models:
            return {**default_preset, "model": plan_models[0]}
        if command_name not in _FALLBACK_WARNED:
            _FALLBACK_WARNED.add(command_name)
            log.warning(
                "slash_commands.%s not configured — using built-in default "
                "(%s / %s). Add a slash_commands section to prometheus.yaml "
                "to override.",
                command_name,
                default_preset.get("provider", "?"),
                default_preset.get("model", "?"),
            )
        return dict(default_preset)

    resolved = dict(default_preset)
    if user_entry.get("provider"):
        resolved["provider"] = user_entry["provider"]
    if user_entry.get("model"):
        resolved["model"] = user_entry["model"]
    elif plan_models:
        resolved["model"] = plan_models[0]
    if user_entry.get("api_key_env"):
        resolved["api_key_env"] = user_entry["api_key_env"]
    # base_url is absent from every built-in preset (each provider's default
    # lives in CLOUD_DEFAULTS), so this only ever ADDS a key. It exists because
    # several providers front more than one host — Alibaba's pay-as-you-go vs
    # subscription-plan endpoints, Moonshot's .ai vs .cn, GLM's z.ai vs
    # bigmodel.cn — and picking between them was previously a code edit.
    if user_entry.get("base_url"):
        resolved["base_url"] = user_entry["base_url"]
    return resolved


def _backend_of(override_fields: Mapping[str, Any] | None) -> str | None:
    """The registry name an override names, or None (a cloud preset). These
    fields are a PROVIDER config (the tuple ProviderRegistry.create takes), not
    a section of prometheus.yaml — read through this helper so the config-key
    extractors do not mistake them for one."""
    if not isinstance(override_fields, Mapping):
        return None
    value = override_fields.get("backend")
    return str(value) if value else None


def _model_of(override_fields: Mapping[str, Any] | None) -> str | None:
    """The model an override names, or None — read through a helper for the
    same reason as :func:`_backend_of`."""
    if not isinstance(override_fields, Mapping):
        return None
    value = override_fields.get("model")
    return str(value) if value else None


def _backend_key(provider_config: Mapping[str, Any] | None) -> str | None:
    """The picker key a backend config is stored under when its caller named
    none: bare for the backend's default model, composite (`mini:<model>`)
    when a specific vetted model was chosen — the key REST accepts. None for
    a cloud config (it has no backend name to fall back on)."""
    name = _backend_of(provider_config)
    if not name:
        return None
    model = _model_of(provider_config)
    spec = _backend_table(None).get(name)
    models = tuple(getattr(spec, "models", ()) or ())
    if model and models and model != models[0] and model in models:
        return f"{name}{MODEL_KEY_SEPARATOR}{model}"
    return name


def _backend_table(prometheus_config: dict[str, Any] | None) -> Any:
    """The registry: the daemon's live one (probed) when it exists, else a
    config-only table with the same specs and no probe results. One source of
    "which backends exist" either way — never a second parse of `backends:`."""
    from prometheus.providers.backends import BackendRegistry, get_registry

    reg = get_registry()
    if reg is None:
        reg = BackendRegistry.from_config(prometheus_config or {})
    return reg


def _backend_spec(name: str, prometheus_config: dict[str, Any] | None) -> Any | None:
    if name in OVERRIDE_PRESETS:
        return None
    spec = _backend_table(prometheus_config).get(name)
    if spec is None or getattr(spec, "is_primary", False):
        # `local` is the clear-override key (bare /local), never an override target.
        return None
    return spec


def resolve_backend_target(
    name: str,
    prometheus_config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Provider config for a configured local backend, or None.

    Carries `backend: <name>` so the router, the context resolver and the
    identity line know which box a turn ran on. When the registry has probed
    the box, the served model fills a missing `model` and DETECTED vision sets
    `vision: True` — the gate then reads a probe result where a cloud preset
    would carry a declared flag. Absent probe → absent flag → no images, by the
    same absence-is-not-permission rule.
    """
    spec = _backend_spec(name, prometheus_config)
    if spec is None:
        return None
    target = spec.provider_config()
    status = _backend_table(prometheus_config).status(name)
    if status is not None and status.ok:
        if not target.get("model") and status.model:
            target["model"] = status.model
        if status.vision is True:
            target["vision"] = True
    return target


def backend_command_names(prometheus_config: dict[str, Any] | None) -> tuple[str, ...]:
    """The slash commands the configured backends add (`/4090`, `/mini`) — the
    non-primary registry names. Gateways register one handler per name."""
    reg = _backend_table(prometheus_config)
    return tuple(n for n in reg.names() if not getattr(reg.get(n), "is_primary", False))


def restore_backend_overrides(
    router: "ModelRouter",
    registry: Any,
    bindings: Mapping[str, str],
    prometheus_config: dict[str, Any] | None = None,
) -> tuple[int, list[tuple[str, str, str]]]:
    """Re-apply persisted backend overrides at boot — onto boxes the boot probe
    found UP, and only those.

    ``bindings`` is session_id → catalog key (``"4090"``, ``"mini:qwen2.5:7b"``)
    as the conversation store remembers them. A binding whose backend is no
    longer configured, or whose box is down, is SKIPPED with the reason and the
    session starts on the primary — a dead pointer is never restored. Applied
    directly to the override table (not via set_override) so restoring does
    not re-persist what is already persisted. Cloud keys in the same table are
    not this function's: :func:`restore_cloud_overrides` settles them earlier,
    before the gateways start. Nothing is restored while
    ``router.overrides.enabled`` is false. Returns (restored, skipped)."""
    restored = 0
    skipped: list[tuple[str, str, str]] = []
    if not router.config.overrides_enabled:
        return restored, skipped
    for session_id, key in bindings.items():
        if not is_backend_key(key, prometheus_config):
            continue  # a cloud choice: restore_cloud_overrides already settled it
        if session_id in router._overrides:
            continue  # chosen this boot, and stored when it was; never overwrite it
        target = resolve_model_target(key, prometheus_config)
        name = (target or {}).get("backend")
        status = registry.status(name) if name else None
        if target is None:
            skipped.append((session_id, key, RESTORE_NOT_CONFIGURED))
            continue
        if status is None or not status.ok:
            skipped.append((session_id, key, (status.error if status is not None else "never probed") or "down"))
            continue
        router._overrides[session_id] = ProviderOverride(
            provider_config=dict(target), key=key, persisted=True,
        )
        restored += 1
    return restored, skipped


# Why a stored choice was not restored. `settle_restore` acts on these two:
# a retired key's row is deleted; a keyless one is kept for the next boot.
RESTORE_NOT_CONFIGURED = "not configured"
RESTORE_NO_CREDENTIAL = "no credential"


def is_backend_key(key: str, prometheus_config: dict[str, Any] | None = None) -> bool:
    """True when a stored picker key names a local backend (`4090`,
    `mini:qwen2.5:7b-instruct`) rather than a cloud preset. Decided by the
    preset part, so a key whose model was retired is still sorted to the
    restore that owns it. A name that is neither is not a backend: the cloud
    restore reports it as retired."""
    preset, _model = split_model_key(key)
    return _backend_spec(preset, prometheus_config) is not None


def restore_cloud_overrides(
    router: "ModelRouter",
    bindings: Mapping[str, str],
    prometheus_config: dict[str, Any] | None = None,
) -> tuple[int, list[tuple[str, str, str]]]:
    """Re-apply stored CLOUD choices at boot (WP-X.7), before any gateway starts.

    ``bindings`` is session_id → picker key, as the conversation store holds
    them. Backend keys are skipped here and restored later, after the boot
    probe, by :func:`restore_backend_overrides`. Each cloud key is resolved
    against the CURRENT vetted list (config + built-ins) — a key the config no
    longer offers is reported ``not configured``, never restored as a raw
    model name — and its credential is checked the way ``/claude`` checks it,
    so a choice whose key is missing is reported ``no credential`` instead of
    failing on the session's first turn. With ``router.overrides.enabled:
    false`` nothing is restored and nothing is reported: the rows stay for the
    day the switch comes back on. Returns (restored, skipped)."""
    from prometheus.providers.credentials import credential_status

    restored = 0
    skipped: list[tuple[str, str, str]] = []
    if not router.config.overrides_enabled:
        return restored, skipped
    for session_id, key in bindings.items():
        if is_backend_key(key, prometheus_config):
            continue
        if session_id in router._overrides:
            continue
        target = resolve_model_target(key, prometheus_config)
        if target is None:
            skipped.append((session_id, key, RESTORE_NOT_CONFIGURED))
            continue
        api_key_env = target.get("api_key_env", "")
        if api_key_env and credential_status(target.get("provider", ""), api_key_env)["mode"] is None:
            skipped.append((session_id, key, RESTORE_NO_CREDENTIAL))
            continue
        router._overrides[session_id] = ProviderOverride(
            provider_config=dict(target), key=key, persisted=True,
        )
        restored += 1
    return restored, skipped


def store_backed_persister(store: Any) -> Callable[[str, str | None], None]:
    """The router's ``persist_override``, writing to the conversation store's
    per-session model table (``session_backends``; the name predates cloud
    choices being stored there). A key is written; None deletes the row.

    An EPHEMERAL session's choice is never written — "Prometheus won't
    remember this" covers which model the chat used. A choice made while
    ephemeral DELETES any row written before the session went ephemeral:
    skipping the write would leave that older choice to come back at the next
    boot."""
    from prometheus.config.ephemeral import is_session_ephemeral

    def persist(session_id: str, key: str | None) -> None:
        if key is not None and is_session_ephemeral(session_id):
            key = None
        store.set_session_backend(session_id, key)

    return persist


def settle_restore(
    skipped: list[tuple[str, str, str]],
    store: Any,
    telemetry: Any | None,
) -> None:
    """Act on what a boot restore could not restore, so nothing fails silently.

    * ``not configured`` — the model or provider is gone from the config: the
      session is on the default model, a WARNING names the session and the key,
      a ``silent_failures`` row records it (the key survives there), and the
      stored row is DELETED so what is stored matches what is served.
    * ``no credential`` — the same WARNING and row, but the stored row is KEPT:
      fix the key, restart, and the choice comes back.
    * anything else (a backend box that is down) — logged at INFO and kept, as
      the backend restore always has.
    """
    down: list[str] = []
    for session_id, key, why in skipped:
        if why not in (RESTORE_NOT_CONFIGURED, RESTORE_NO_CREDENTIAL):
            down.append(f"{session_id} → {key} ({why})")
            continue
        deleted = why == RESTORE_NOT_CONFIGURED
        if deleted:
            try:
                store.set_session_backend(session_id, None)
            except Exception:  # noqa: BLE001 — the warning below still says what happened
                log.exception("stored model choice for %s could not be deleted", session_id)
                deleted = False
        log.warning(
            "Model choice for session %s NOT restored: %r is %s — the session is on "
            "the default model. %s",
            session_id, key, why,
            "The stored choice was deleted; pick a model again."
            if why == RESTORE_NOT_CONFIGURED else
            "The stored choice is kept; set the provider's key and restart to get it back.",
        )
        if telemetry is not None and hasattr(telemetry, "record_silent_failure"):
            telemetry.record_silent_failure(
                subsystem="model_choice",
                operation="restore",
                exc=LookupError(f"{key!r}: {why}"),
                context={"session_id": session_id, "key": key, "reason": why,
                         "row_deleted": deleted},
            )
    if down:
        log.info("Model choices left on the default model: %s", "; ".join(down))


def split_model_key(key: str) -> tuple[str, str | None]:
    """Split a catalog key into ``(preset_name, model_or_None)``.

    ``"qwen"`` → ``("qwen", None)`` (the preset's default model).
    ``"qwen:qwen3.7-plus"`` → ``("qwen", "qwen3.7-plus")``.
    """
    preset, sep, model = key.partition(MODEL_KEY_SEPARATOR)
    if not sep:
        return key.strip(), None
    return preset.strip(), model.strip() or None


def resolve_model_choices(
    command_name: str,
    prometheus_config: dict[str, Any] | None = None,
) -> tuple[str, ...]:
    """Selectable models for a preset, most-preferred first.

    Precedence: a user's ``slash_commands.<name>.models`` list replaces the
    built-in :data:`PRESET_MODEL_CHOICES` entry outright (so a provider that
    ships new models is a config edit, not a release). Falls back to the
    built-in list, then to just the preset's resolved default model.

    The resolved default model is always present and always first — selecting
    the bare preset key and selecting its default from the list must agree.
    Returns ``()`` for an unknown preset name.
    """
    target = resolve_slash_command_target(command_name, prometheus_config)
    if target is None:
        return ()

    default_model = target.get("model", "")
    cfg = prometheus_config or {}
    user_entry = (cfg.get("slash_commands") or {}).get(command_name) or {}
    user_models = user_entry.get("models")

    backend_spec = _backend_spec(command_name, prometheus_config)
    if backend_spec is not None:
        # A backend's vetted list is its `models:` (ollama swaps per request);
        # a llama.cpp box serves one model, so its list is just what it serves.
        candidates = list(backend_spec.models)
    elif isinstance(user_models, (list, tuple)) and user_models:
        candidates = [str(m).strip() for m in user_models if str(m).strip()]
    else:
        from prometheus.providers.plans import active_plan_models

        # A plan that serves its own models offers those, not the pay-as-you-go list it cannot serve.
        candidates = list(active_plan_models(command_name, prometheus_config)
                          or PRESET_MODEL_CHOICES.get(command_name, ()))

    ordered = [default_model] if default_model else []
    for model in candidates:
        if model and model not in ordered:
            ordered.append(model)
    return tuple(ordered)


def resolve_model_target(
    key: str,
    prometheus_config: dict[str, Any] | None = None,
) -> dict[str, str] | None:
    """Resolve a catalog key — bare or ``preset:model`` — to a provider config.

    This is the composite-aware sibling of
    :func:`resolve_slash_command_target`, used by the REST model switcher and
    the ``/qwen <model>`` argument. The requested model must appear in
    :func:`resolve_model_choices`; anything else returns ``None`` rather than
    being passed through, so a client can pick a *model* from a vetted list but
    can never inject an arbitrary one.

    Returns ``None`` for an unknown preset or a model outside its list.
    """
    preset_name, model = split_model_key(key)
    target = resolve_slash_command_target(preset_name, prometheus_config)
    if target is None:
        return None
    if model is None:
        return target
    if model not in resolve_model_choices(preset_name, prometheus_config):
        return None
    resolved = dict(target)
    resolved["model"] = model
    return resolved


def log_slash_command_wiring(
    prometheus_config: dict[str, Any] | None,
    logger_obj: logging.Logger | None = None,
) -> None:
    """Emit one INFO line per known slash command at startup.

    Output shape:

        INFO  slash_commands.claude  → anthropic / claude-sonnet-5-5
        INFO  slash_commands.gpt     → openai / gpt-4o
        INFO  slash_commands.gemini  → gemini / gemini-3.5-flash-lite
        INFO  slash_commands.xai     → xai / grok-4.5

    This is the diagnostic that makes "why is /claude returning Haiku?"
    answerable in 5 seconds: ``journalctl --user -u prometheus.service |
    grep "slash_commands"``.
    """
    target_log = logger_obj or log
    for cmd in SLASH_COMMAND_NAMES:
        target = resolve_slash_command_target(cmd, prometheus_config)
        if target is None:
            continue
        target_log.info(
            "slash_commands.%-7s → %s / %s",
            cmd,
            target.get("provider", "?"),
            target.get("model", "?"),
        )


class ModelRouter:
    """Select provider + adapter for each request.

    Usage::

        router = ModelRouter(config, primary_provider, primary_adapter)
        decision = router.route("refactor auth.py")
        # decision.provider, decision.adapter ready for AgentLoop
    """

    def __init__(
        self,
        config: RouterConfig,
        primary_provider: Any,
        primary_adapter: Any,
        primary_model: str = "local",
        persist_override: Callable[[str, str | None], None] | None = None,
        make_adapter: Callable[[dict[str, Any], Any], Any] | None = None,
    ) -> None:
        self.config = config
        # (provider config, what is known about tool calls there) -> adapter: ``create_adapter``, so every local
        # route gets the decision the main model gets. ``create_model_router`` sets it. None (a router built
        # directly) leaves local routes on ``_build_adapter_for``.
        self._make_adapter = make_adapter
        self._route_tool_calls = RouteToolCalls()
        # One adapter per decision (provider, model, what is known about tool calls); turns get copies.
        self._route_adapters: dict[tuple[str, str, Any], Any] = {}
        self.primary_provider = primary_provider
        self.primary_adapter = primary_adapter
        self.primary_model = primary_model
        # Durable home for every STICKY choice, cloud and backend alike, so a
        # session comes back on its model after any restart, crash or stop
        # (WP-X.7; until then only `/4090`-style backend choices were stored and
        # cloud ones were RAM-only — a plain restart dropped them silently).
        # Called with the picker key on set and None on clear. Wired by the
        # daemon to the conversation store (`store_backed_persister`); None in
        # tests and the CLI.
        self.persist_override = persist_override

        # Lazy-built providers
        self._fallback_cache: list[tuple[dict, Any | None]] = [
            (cfg, None) for cfg in config.fallback_chain
        ]
        self._escalation_provider: Any | None = None
        self._simple_provider: Any | None = None

        # Task-type rule provider cache (Phase 1.5); keyed by the provider
        # config each rule builds — see _route_by_task_type.
        self._task_rule_providers: dict[tuple[tuple[str, str], ...], Any] = {}
        # Rules whose provider could not be built, by index, so each one is
        # reported once rather than on every turn it matches.
        self._unbuildable_rules: set[int] = set()

        # Task classifier (Phase 1.5); used by _route_by_task_type
        self.classifier = TaskClassifier()

        # Phase 3.5: per-session user overrides (set by /claude, /gpt; cleared
        # by /local). Keyed by session_id (Telegram chat_id as str, Slack
        # channel_id, "cli", "web", etc.). Reserved session_ids None and
        # "system" never match — used by eval/benchmark/cron paths to
        # guarantee they always see the primary provider.
        self._overrides: dict[str, ProviderOverride] = {}

    def use_primary_adapter(self, adapter: Any) -> None:
        """Run the primary on *adapter* from its next turn on.

        ``route()`` hands the adapter out once, at the start of a turn, so a turn under way keeps the one it has.
        """
        if hasattr(adapter, "retry"):
            adapter.retry.router = self
        self.primary_adapter = adapter

    def _adapter_for(self, cfg: dict[str, Any], provider: Any, held: tuple[Any, Any] | None = None) -> tuple[Any, Any]:
        """The adapter for a turn routed to *cfg*, and the one it is a copy of. *held* is a chat's own from its last
        turn, kept unless the decision has changed since. Handed out at the start of a turn, so a turn under way keeps
        the one it has. A route no single chat owns gets a new copy each turn: retry counts stay with one turn."""
        from prometheus.providers.registry import LOCAL_PROVIDERS

        name = str(cfg.get("provider", ""))
        if name not in LOCAL_PROVIDERS or self._make_adapter is None:
            return held or (_build_adapter_for(name), None)
        try:
            known, model = self._route_tool_calls.known(cfg, provider)
            key = (name, model, known)
            if key not in self._route_adapters:
                self._route_adapters[key] = self._make_adapter({**cfg, "model": model}, known)
            decided = self._route_adapters[key]
        except Exception as exc:  # noqa: BLE001 - e.g. a `model` no name can be made of: route as before, never raise
            log.warning("the adapter tier of a %s route could not be decided (%s)", name, type(exc).__name__)
            return held or (_build_adapter_for(name), None)
        if held is not None and held[1] is decided:
            return held
        return decided.fresh_copy(), decided

    # ── Main entry point ──────────────────────────────────────────

    def route(self, message: str, context: dict | None = None) -> RouteDecision:
        """Select provider + adapter for this message.

        Args:
            message: User message text.
            context: Optional metadata. Recognised keys:
              - ``session_id`` (str | None): used by the per-session override
                lookup (Phase 3.5). Reserved values None and "system" never
                match any override — eval runners, benchmarks, cron paths,
                and SENTINEL-adjacent flows pass these so user commands
                can never leak in.
              - ``retry_count`` (int): used by the escalation branch.
        """
        context = context or {}

        # 1. Per-session user override (Phase 3.5: /claude, /gpt, /local)
        session_id = context.get("session_id")
        override = self.get_override_for_session(session_id)
        if override is not None:
            decision = self._route_override(session_id)  # type: ignore[arg-type]
            # None means the override could not be built and has been dropped.
            # Fall through to normal routing rather than raising: the turn is
            # served, and by the model the router will now truthfully report.
            if decision is not None:
                return decision

        # 2. Retry escalation
        retry_count = context.get("retry_count", 0)
        if retry_count >= 3 and self.config.escalation_enabled:
            return self._route_escalation()

        # 3. Smart routing (simple → cheap model)
        if self.config.smart_routing_enabled and self.config.simple_provider:
            if self._classify_complexity(message) == "simple":
                return self._route_simple()

        # 4. Task-type rules (Phase 1.5)
        # Cost-first ordering intentional: smart routing at #3 catches short/simple
        # messages before capability matching runs. See GRAFT-ROUTER-WIRE v3 Phase 1.5
        # design note for rationale.
        task_rule_decision = self._route_by_task_type(message)
        if task_rule_decision is not None:
            return task_rule_decision

        # 5. Primary (with fallback if needed)
        return self._route_primary()

    # ── Per-session user override (Phase 3.5) ─────────────────────

    def set_override(
        self,
        session_id: str,
        provider_config: dict,
        *,
        key: str | None = None,
        persist: bool = True,
    ) -> None:
        """Set a per-session user override (called by /claude, /gpt, etc.).

        Reserved session_ids (None and "system") cannot hold an override —
        they're the escape hatch for system-invocation flows. Passing one
        raises ValueError to catch callsite bugs early.

        ``key`` is the picker key the surface was given (`claude`,
        `qwen:qwen3.8-flash`, `4090`); it is what gets stored, and a boot
        resolves it again against the config of that day. A backend config
        set without one is stored by its backend name, as before; a cloud
        config without one cannot be resolved again and is not stored.
        ``persist=False`` is for a choice that lives for one request (the
        OpenAI-compatible surface): a row would outlive it.
        """
        if session_id in _RESERVED_NO_OVERRIDE_SESSION_IDS:
            raise ValueError(
                f"Cannot set override on reserved session_id {session_id!r}. "
                f"Reserved IDs {tuple(_RESERVED_NO_OVERRIDE_SESSION_IDS)} always "
                f"resolve to the primary provider."
            )
        stored_key = key or _backend_key(provider_config)
        entry = ProviderOverride(provider_config=provider_config, key=stored_key)
        self._overrides[session_id] = entry
        if (
            persist
            and self.persist_override is not None
            and stored_key
            and self.config.overrides_sticky
        ):
            try:
                self.persist_override(session_id, stored_key)
                entry.persisted = True
            except Exception:  # noqa: BLE001 — the choice is set; the log says it will not survive a restart
                log.exception(
                    "model choice %r for %s could not be stored — it will not survive a restart",
                    stored_key, session_id,
                )

    def refresh_preset(self, preset: str, prometheus_config: dict[str, Any] | None) -> int:
        """Rebuild what uses *preset*'s provider on its next turn, against the key and plan saved now.

        A built provider holds the key and endpoint it was built with. After ``PUT /api/providers/keys`` changes
        either, each session choice whose picker key is this preset (bare or ``preset:model``) is resolved again
        and its provider dropped; a model the new plan does not serve falls back to the plan's default, and the
        stored choice says so. The router's own lazily built providers of the same provider (fallback entries,
        task rules, smart routing, escalation) are dropped too, so they rebuild from their config. The daemon's
        primary provider is built once at boot and still applies on restart. Returns how many session choices
        were refreshed.
        """
        provider_name = str(OVERRIDE_PRESETS.get(preset, {}).get("provider", ""))
        refreshed = 0
        for session_id, entry in self._overrides.items():
            if not entry.key or split_model_key(entry.key)[0] != preset:
                continue
            target = resolve_model_target(entry.key, prometheus_config)
            if target is None:
                target = resolve_slash_command_target(preset, prometheus_config)
                if target is None:
                    continue
                # The chosen model is not served on the new plan: the choice is now the preset's default.
                entry.key = preset
                if entry.persisted and self.persist_override is not None:
                    try:
                        self.persist_override(session_id, preset)
                    except Exception:  # noqa: BLE001 — the choice is set; the log says it will not survive a restart
                        log.exception("model choice for %s could not be stored after a plan change", session_id)
            entry.provider_config = dict(target)
            entry.provider = None
            entry.adapter = None
            refreshed += 1
        if provider_name:
            self._fallback_cache = [
                (cfg, None if _entry_provider(cfg) == provider_name else cached)
                for cfg, cached in self._fallback_cache
            ]
            if (self.config.simple_provider or {}).get("provider") == provider_name:
                self._simple_provider = None
            if (self.config.escalation_provider or {}).get("provider") == provider_name:
                self._escalation_provider = None
            marker = ("provider", repr(provider_name))
            self._task_rule_providers = {
                k: v for k, v in self._task_rule_providers.items() if marker not in k
            }
        return refreshed

    @staticmethod
    def _override_targets_backend(entry: ProviderOverride, name: str) -> bool:
        if _backend_of(entry.provider_config) == name:
            return True
        return bool(entry.key) and split_model_key(entry.key)[0] == name

    def backend_session_ids(self, name: str, store: Any | None = None) -> set[str]:
        """Every non-reserved session bound to local backend *name* (live overrides + durable store)."""
        if not name or name == "local":
            return set()
        bound: set[str] = {
            sid
            for sid, entry in self._overrides.items()
            if sid not in _RESERVED_NO_OVERRIDE_SESSION_IDS
            and self._override_targets_backend(entry, name)
        }
        if store is not None and hasattr(store, "all_session_backends"):
            try:
                stored = store.all_session_backends()
            except Exception:  # noqa: BLE001
                stored = {}
            for sid, stored_key in (stored or {}).items():
                if sid in _RESERVED_NO_OVERRIDE_SESSION_IDS or sid in self._overrides:
                    continue
                if stored_key and split_model_key(str(stored_key))[0] == name:
                    bound.add(sid)
        return bound

    def count_backend_sessions(self, name: str, store: Any | None = None) -> int:
        """How many sessions currently use local backend *name*."""
        return len(self.backend_session_ids(name, store))

    def refresh_backend(
        self,
        name: str,
        prometheus_config: dict[str, Any] | None,
        *,
        store: Any | None = None,
    ) -> int:
        """Invalidate cached provider instances for sessions bound to *name* after an edit.

        A turn already in flight keeps the ``ModelProvider`` instance ``route()`` handed it at the
        start of that turn; the next message on any session bound to *name* lazily builds against
        the updated address, model, and key variable. If a session's ``name:<model>`` sub-choice is
        no longer in the backend's ``models`` list, it falls back to bare ``name``.
        """
        refreshed = 0
        for session_id, entry in list(self._overrides.items()):
            if not self._override_targets_backend(entry, name):
                continue
            lookup_key = entry.key or name
            target = resolve_model_target(lookup_key, prometheus_config)
            if target is None:
                target = resolve_slash_command_target(name, prometheus_config)
                if target is None:
                    continue
                entry.key = name
                if entry.persisted and self.persist_override is not None:
                    try:
                        self.persist_override(session_id, name)
                    except Exception:  # noqa: BLE001
                        log.exception("model choice for %s could not be stored after backend edit", session_id)
            entry.provider_config = dict(target)
            entry.provider = None
            entry.adapter = None
            refreshed += 1

        if store is not None and hasattr(store, "all_session_backends") and self.config.overrides_enabled:
            reg = _backend_table(prometheus_config)
            st = reg.status(name)
            if st is not None and st.ok:
                try:
                    stored_map = store.all_session_backends()
                except Exception:  # noqa: BLE001
                    stored_map = {}
                for sid, stored_key in (stored_map or {}).items():
                    if sid in _RESERVED_NO_OVERRIDE_SESSION_IDS or sid in self._overrides:
                        continue
                    if not stored_key or split_model_key(str(stored_key))[0] != name:
                        continue
                    effective_key = str(stored_key)
                    target = resolve_model_target(effective_key, prometheus_config)
                    if target is None:
                        target = resolve_slash_command_target(name, prometheus_config)
                        if target is None:
                            continue
                        effective_key = name
                        if hasattr(store, "set_session_backend"):
                            try:
                                store.set_session_backend(sid, name)
                            except Exception:  # noqa: BLE001
                                log.exception("model choice for %s could not be updated", sid)
                    self._overrides[sid] = ProviderOverride(
                        provider_config=dict(target), key=effective_key, persisted=True,
                    )
                    refreshed += 1
        return refreshed

    def drop_backend(self, name: str, store: Any | None = None) -> int:
        """Move every session bound to *name* back to the main model; return how many moved."""
        sids = self.backend_session_ids(name, store)
        for sid in sids:
            self.clear_override(sid, persist=True)
            if store is not None and hasattr(store, "set_session_backend"):
                try:
                    store.set_session_backend(sid, None)
                except Exception:  # noqa: BLE001
                    log.exception("stored model choice for %s could not be deleted", sid)
        return len(sids)

    def clear_override(self, session_id: str, *, persist: bool = True) -> None:
        """Clear the override for one session (called by /local).

        Clearing a session that never had an override is a no-op in memory.
        Clearing a reserved session_id is also a silent no-op (nothing to
        clear — reserved IDs never hold overrides).

        The stored choice is deleted whether or not one is in memory: a row a
        boot could not restore (a box that was down, a key that was missing) is
        still the session's choice until the user picks another, and `/local`
        must stick across the next boot too. ``persist=False`` pairs with the
        same flag on :meth:`set_override`.
        """
        self._overrides.pop(session_id, None)
        if (
            persist
            and self.persist_override is not None
            and session_id not in _RESERVED_NO_OVERRIDE_SESSION_IDS
        ):
            try:
                self.persist_override(session_id, None)
            except Exception:  # noqa: BLE001
                log.exception("stored model choice for %s could not be deleted", session_id)

    def get_override_for_session(self, session_id: str | None) -> ProviderOverride | None:
        """Look up an override for this session.

        Always returns None for reserved session_ids (None, "system") so
        system flows never inherit user overrides.
        """
        if session_id in _RESERVED_NO_OVERRIDE_SESSION_IDS:
            return None
        return self._overrides.get(session_id)

    @property
    def has_override(self) -> bool:
        """True if ANY session currently has an override set.

        Useful for diagnostic / status commands. For per-session checks
        use ``get_override_for_session(session_id)`` instead.
        """
        return bool(self._overrides)

    def _route_override(self, session_id: str) -> RouteDecision | None:
        """Build (or reuse cached) override provider+adapter for this session.

        Returns ``None`` when the override CANNOT BE BUILT — see below. The
        caller then continues with normal routing, so the turn is served by
        whatever would have served it had no override been set.

        Phase 4: if ``router.overrides.sticky`` is False (one-shot mode), the
        override is cleared after building the decision so the next message
        on this session routes to primary again. Default is sticky=True, i.e.
        override persists until /local explicitly clears it.
        """
        entry = self._overrides[session_id]
        if entry.provider is None:
            from prometheus.providers.registry import ProviderRegistry
            try:
                entry.provider = ProviderRegistry.create(entry.provider_config)
            except Exception as exc:
                # AN OVERRIDE THAT CANNOT BE BUILT IS NOT AN ACTIVE OVERRIDE.
                #
                # Selecting a cloud model whose credential is not configured
                # raised here on EVERY turn. `agent_loop` caught it, logged a
                # warning, and served the primary — while this router kept the
                # entry, so `get_override_for_session` (and the REST surface
                # that reads it) went on reporting the override as active.
                # Measured before this change: three turns, three raises, and
                # `get_override_for_session(...) is not None` still True.
                #
                # The user was told their override was in effect; the primary
                # answered every message. Dropping the entry makes the reported
                # state match what actually served — which is the whole point
                # of reporting it.
                #
                # Deliberately NOT retried on later turns: the credential is
                # read at build time from config, so a second attempt fails
                # identically. Re-issuing /claude after fixing the config is
                # the way back, and it is one command.
                provider_name = entry.provider_config.get("provider", "unknown")
                model_name = entry.provider_config.get("model", "unknown")
                log.error(
                    "Model override %s/%s for session %s CANNOT BE BUILT (%s: %s) "
                    "— dropping the override and serving the primary. The "
                    "override is no longer reported as active, because it is "
                    "not. Re-issue the override command once the provider is "
                    "configured.",
                    provider_name, model_name, session_id,
                    type(exc).__name__, exc,
                )
                # Drop it the way clear_override does — a dropped override and
                # a user-cleared one must leave the same state behind, stored
                # row included. Only a stored choice has a row to delete.
                had = self._overrides.pop(session_id, None)
                if (
                    self.persist_override is not None
                    and had is not None
                    and had.persisted
                ):
                    try:
                        self.persist_override(session_id, None)
                    except Exception:  # noqa: BLE001
                        log.exception(
                            "stored model choice for %s could not be deleted",
                            session_id,
                        )
                return None
        held = (entry.adapter, entry.adapter_built_on) if entry.adapter is not None else None
        entry.adapter, entry.adapter_built_on = self._adapter_for(entry.provider_config, entry.provider, held)
        decision = RouteDecision(
            provider=entry.provider,
            adapter=entry.adapter,
            reason=RouteReason.USER_OVERRIDE,
            model_name=entry.provider_config.get("model", "unknown"),
            provider_name=entry.provider_config.get("provider", "unknown"),
            backend=entry.provider_config.get("backend"),
            key=entry.key,
        )
        if not self.config.overrides_sticky:
            # One-shot mode — drop the override so the next message falls
            # back to primary (or whatever the normal routing decision is).
            self._overrides.pop(session_id, None)
        return decision

    # ── Smart routing (Hermes pattern) ────────────────────────────

    def _classify_complexity(self, message: str) -> str:
        """Classify as 'simple' or 'complex'. Conservative — defaults to complex."""
        if len(message) > self.config.max_simple_chars:
            return "complex"
        if len(message.split()) > self.config.max_simple_words:
            return "complex"
        if "\n" in message.strip():
            return "complex"

        lowered = message.lower()
        complex_indicators = (
            "```", "def ", "class ", "import ", "function ",
            "refactor", "debug", "implement", "build", "create",
            "fix the", "edit the", "write a", "modify",
            "analyze", "explain in detail", "compare", "research",
            "plan", "architect", "design", "review",
        )
        if any(ind in lowered for ind in complex_indicators):
            return "complex"
        return "simple"

    def _route_simple(self) -> RouteDecision:
        assert self.config.simple_provider is not None
        if self._simple_provider is None:
            from prometheus.providers.registry import ProviderRegistry
            self._simple_provider = ProviderRegistry.create(self.config.simple_provider)
        pname = self.config.simple_provider.get("provider", "")
        return RouteDecision(
            provider=self._simple_provider,
            adapter=self._adapter_for(self.config.simple_provider, self._simple_provider)[0],
            reason=RouteReason.SMART_SIMPLE,
            model_name=self.config.simple_provider.get("model", "unknown"),
            provider_name=pname,
        )

    # ── Escalation (Claude Code pattern) ──────────────────────────

    def get_escalation_decision(self) -> RouteDecision | None:
        """Return an escalation RouteDecision if enabled and configured.

        Phase 3 public API: the agent_loop's ESCALATE handler calls this when
        RetryEngine returns RetryAction.ESCALATE so it can reach the
        pre-instantiated escalation provider + adapter without poking at
        private internals.
        """
        if not self.config.escalation_enabled:
            return None
        if not self.config.escalation_provider:
            return None
        return self._route_escalation()

    def _route_escalation(self) -> RouteDecision:
        if not self.config.escalation_provider:
            return self._route_primary()
        if self._escalation_provider is None:
            from prometheus.providers.registry import ProviderRegistry
            self._escalation_provider = ProviderRegistry.create(
                self.config.escalation_provider
            )
        pname = self.config.escalation_provider.get("provider", "")
        model = self.config.escalation_provider.get("model", "unknown")
        return RouteDecision(
            provider=self._escalation_provider,
            adapter=self._adapter_for(self.config.escalation_provider, self._escalation_provider)[0],
            reason=RouteReason.ESCALATION,
            use_subagent=self.config.escalation_as_subagent,
            model_name=model,
            provider_name=pname,
            cost_warning=f"Escalating to {model} (local retries exhausted)",
        )

    # ── Task-type rules (Phase 1.5: Hermes-style rule-based routing) ──

    def _route_by_task_type(self, message: str) -> RouteDecision | None:
        """Classify the message and search config.task_rules for a match.

        Returns a RouteDecision with reason=TASK_RULE if a rule matches (and
        classification.confidence >= rule.min_confidence); otherwise returns
        None so the caller falls through to the next routing branch.
        """
        if not self.config.task_rules:
            return None

        classification = self.classifier.classify(message)
        for index, rule in enumerate(self.config.task_rules):
            if rule.task_type != classification.task_type:
                continue
            if classification.confidence < rule.min_confidence:
                continue

            provider_cfg: dict[str, Any] = {
                "provider": rule.provider,
                "model": rule.model,
            }
            if rule.base_url:
                provider_cfg["base_url"] = rule.base_url
            provider_cfg.update(rule.provider_options)
            # Keyed on the WHOLE config the provider is built from. The key was
            # "provider:model", so two rules naming one model on two hosts (two
            # llama.cpp boxes, say) shared whichever provider was built first,
            # and the second rule's requests went to the first rule's host.
            # Deriving the key from provider_cfg means a field added to it
            # later is in the key without anyone having to remember.
            #
            # repr(), not the raw values: YAML can put a list or a map in any
            # of these fields, and hashing one raises. repr() can raise too (an
            # int past the 4300-digit limit, which a YAML hex literal builds),
            # so the key is made inside the try: a rule that cannot be keyed
            # falls through exactly like one whose provider cannot be built.
            from prometheus.providers.registry import ProviderRegistry
            try:
                cache_key = tuple((k, repr(v)) for k, v in provider_cfg.items())
                if cache_key not in self._task_rule_providers:
                    self._task_rule_providers[cache_key] = ProviderRegistry.create(
                        provider_cfg
                    )
            except Exception as exc:
                # Named by index and task type, never by its config: the
                # config can hold an api_key, and printing its values is
                # what raised on HUGE_INT above. Once per rule, not per turn.
                if index not in self._unbuildable_rules:
                    self._unbuildable_rules.add(index)
                    log.warning(
                        "router.rules[%d] (%s) cannot be built (%s: %s) — turns it "
                        "matches go to the next routing branch instead",
                        index, rule.task_type.value, type(exc).__name__, exc,
                    )
                log.debug("task-rule provider build failed", exc_info=True)
                return None

            return RouteDecision(
                provider=self._task_rule_providers[cache_key],
                adapter=self._adapter_for(provider_cfg, self._task_rule_providers[cache_key])[0],
                reason=RouteReason.TASK_RULE,
                model_name=rule.model,
                provider_name=rule.provider,
            )
        return None

    # ── Primary + fallback (OpenClaw pattern) ─────────────────────

    @property
    def primary_provider_name(self) -> str:
        """The primary's provider name, from the SAME source telemetry uses.

        Every other branch names its provider from the config it was built
        from; the primary is handed in as an instance, and the one thing
        that already names an instance is the telemetry helper (an explicit
        ``provider_name`` attribute, else the class). Sharing it is what
        keeps the identity line and the telemetry rows agreeing about the
        primary. Read per route, not cached: a getattr and a class-name
        check, and a provider swapped under the router is named by what it
        is. Imported lazily — the router sits below the loop, and the
        helper lives in engine/agent_loop.py until a later change moves it.
        """
        from prometheus.engine.agent_loop import _provider_name_for_telemetry
        return _provider_name_for_telemetry(self.primary_provider)

    def _route_primary(self) -> RouteDecision:
        return RouteDecision(
            provider=self.primary_provider,
            adapter=self.primary_adapter,
            reason=RouteReason.PRIMARY,
            model_name=self.primary_model,
            # Without this the routing step rewrote the boot line's
            # "(provider: llama_cpp)" to "(provider: unknown)" on every
            # primary turn — the one route that never had a name to give.
            provider_name=self.primary_provider_name,
            key="local",
        )

    def get_fallback(self, failed_provider_name: str = "") -> RouteDecision | None:
        """The first entry in router.fallback that is not the provider that failed.

        The caller names the failed provider by its registry key: the loop
        reads ``provider_name`` off the instance that just failed. A key is
        all the router is told, and it cannot tell one Ollama box from
        another by it, so every entry with that key is passed over. An empty
        name passes nothing over. When no entry is left, one WARNING names
        the failed provider and why each entry was passed over.
        """
        from prometheus.providers.registry import ProviderRegistry

        passed_over: list[str] = []
        for i, (cfg, cached) in enumerate(self._fallback_cache):
            label = _entry_label(cfg)
            if failed_provider_name and _entry_provider(cfg) == failed_provider_name:
                passed_over.append(f"{label}: skipped, {failed_provider_name} is what failed")
                continue
            if cached is None:
                try:
                    cached = ProviderRegistry.create(cfg)
                except Exception as exc:
                    # By label, never the entry itself: it can hold an api_key.
                    reason = f"{label}: could not be built ({type(exc).__name__}: {exc})"
                    log.warning("router.fallback %s", reason)
                    passed_over.append(reason)
                    continue
                self._fallback_cache[i] = (cfg, cached)
            pname = cfg.get("provider", "unknown")
            return RouteDecision(
                provider=cached,
                adapter=self._adapter_for(cfg, cached)[0],
                reason=RouteReason.FALLBACK,
                model_name=cfg.get("model", "unknown"),
                provider_name=pname,
                cost_warning=f"Primary unavailable — using fallback: {cfg.get('model', 'unknown')}",
            )
        if passed_over:
            log.warning(
                "ModelRouter: no fallback left after %s failed — router.fallback %s",
                failed_provider_name or "the current provider",
                "; ".join(passed_over),
            )
        return None

    # ── Status ────────────────────────────────────────────────────

    def status(self, session_id: str | None = None) -> dict[str, Any]:
        """Current router state for /route command (Phase 3.5 aware).

        If ``session_id`` is provided, ``override`` reflects that specific
        session's override (or None). Without a session_id, ``override`` is
        None and ``active_override_count`` reports how many sessions have
        overrides set.
        """
        session_override = self.get_override_for_session(session_id) if session_id else None
        return {
            "primary": self.primary_model,
            "override": (
                session_override.provider_config.get("model")
                if session_override
                else None
            ),
            "active_override_count": len(self._overrides),
            "smart_routing": self.config.smart_routing_enabled,
            "escalation": (
                self.config.escalation_provider.get("model")
                if self.config.escalation_provider
                else None
            ),
            "fallback_count": len(self.config.fallback_chain),
        }


# ── Adapter factory (Prometheus novel) ────────────────────────────

def _build_adapter_for(provider_name: str) -> Any:
    """Build the right ModelAdapter for a given cloud provider.

    A local provider gets ``ModelRouter._adapter_for`` instead: the decision the
    main model gets. The local default below serves a router built without
    ``make_adapter``, and a provider that is neither.

    Cloud providers (anthropic, openai, gemini, xai) all have native tool
    calling at the API layer — Anthropic returns structured ``tool_use``
    blocks, OpenAI-compat returns ``function_call`` objects. The adapter's
    validator, GBNF grammar, and text-based tool-call extraction are all
    unnecessary (and potentially harmful — tier="full" fires
    ``extract_tool_calls`` on response text, which could false-match). Pass
    ``tier="off"`` explicitly so ``ModelAdapter.__init__`` pins
    strictness=NONE, max_retries=0, and short-circuits the full pipeline.
    See ``ModelAdapter`` class docstring: '"off" — API enforces structure
    (Anthropic, OpenAI). Skip everything.'

    The local default is the full adapter pipeline with QwenFormatter.
    """
    from prometheus.adapter import ModelAdapter
    from prometheus.adapter.formatter import (
        AnthropicFormatter,
        PassthroughFormatter,
        QwenFormatter,
    )

    if provider_name == "anthropic":
        return ModelAdapter(
            formatter=AnthropicFormatter(),
            tier=ModelAdapter.TIER_OFF,
        )
    if provider_name in (
        "openai", "gemini", "xai",
        # CLOUD EXPANSION (2026-07): same OpenAI-compat wire path, same
        # API-enforced structure → tier off.
        "deepseek", "kimi", "glm", "mimo",
        # Alibaba Model Studio's compatible-mode surface enforces tool-call
        # structure the same way — it must NOT fall through to the local
        # QwenFormatter default below just because it is named "qwen".
        "qwen",
        # OpenRouter is a cloud API in front of other vendors' models, OpenAI-compatible tool calls included.
        "openrouter",
        "huggingface",
    ):
        return ModelAdapter(
            formatter=PassthroughFormatter(),
            tier=ModelAdapter.TIER_OFF,
        )
    return ModelAdapter(formatter=QwenFormatter(), strictness="MEDIUM")


# Keys a router entry may carry besides its provider's own
# (PROVIDER_CONFIG_KEYS): the model the turn asks for, which the router reads
# even where the provider does not (llama.cpp serves whatever it loaded), and,
# for a rule, what it matches.
_FALLBACK_ENTRY_KEYS = frozenset({"model"})
_RULE_KEYS = _FALLBACK_ENTRY_KEYS | {"task_type", "min_confidence"}
_RULE_REQUIRED = ("task_type", "provider", "model")


def _entry_provider(entry: Mapping[str, Any]) -> Any:
    """The provider an entry builds — ProviderRegistry.create's own default."""
    return entry.get("provider", "llama_cpp")


def _printable(value: Any) -> str:
    """A config value for a log line, or its type. YAML can put a list, a map
    or an int str() refuses (a 4300-digit hex literal) where a name belongs,
    and a label that raises would take boot down with it."""
    if value is None:
        return "?"
    return value if isinstance(value, str) else f"<{type(value).__name__}>"


def _entry_label(entry: Any) -> str:
    """provider/model — never the whole entry, which can hold an api_key."""
    if not isinstance(entry, Mapping):
        return f"<{type(entry).__name__}>"
    return f"{_printable(entry.get('provider'))}/{_printable(entry.get('model') or None)}"


def _entry_refusal(entry: Any, own_keys: frozenset[str]) -> str | None:
    """Why a rule or fallback entry cannot be loaded as written, or None.

    Names keys and the provider, never a value: an entry can hold an api_key.
    """
    from prometheus.providers.registry import PROVIDER_CONFIG_KEYS

    if not isinstance(entry, Mapping):
        return f"expected a mapping, got {type(entry).__name__}"
    if "provider" not in entry:
        return "missing provider"
    provider = entry["provider"]
    if not isinstance(provider, str):
        return f"provider must be a name, got {type(provider).__name__}"
    if provider not in PROVIDER_CONFIG_KEYS:
        return f"unknown provider {provider!r}"
    accepted = PROVIDER_CONFIG_KEYS[provider] | own_keys
    unread = sorted(str(k) for k in entry if k not in accepted)
    if unread:
        return (
            f"{', '.join(unread)} {'is' if len(unread) == 1 else 'are'} not read "
            f"for provider {provider} (it reads {', '.join(sorted(accepted))})"
        )
    return None


def _parse_task_rules(rules_config: list | None, problems: list[str]) -> list[RoutingRule]:
    """Parse task-type routing rules from config (Phase 1.5).

    A rule that cannot be loaded as written is refused into ``problems`` and
    skipped rather than raising, so a typo in one rule doesn't break the
    whole daemon — and never loaded with a key dropped, which would build its
    provider from defaults (a rule's api_key_env quietly became the
    provider's default key).
    """
    rules: list[RoutingRule] = []
    for i, r in enumerate(rules_config or []):
        missing = [k for k in _RULE_REQUIRED if isinstance(r, Mapping) and k not in r]
        refusal = f"missing {', '.join(missing)}" if missing else _entry_refusal(r, _RULE_KEYS)
        if refusal is None:
            try:
                task_type = TaskType(r["task_type"])
            except ValueError as e:
                refusal = str(e)
        if refusal is not None:
            problems.append(f"router.rules[{i}] {_entry_label(r)} refused: {refusal}")
            continue
        rules.append(
            RoutingRule(
                task_type=task_type,
                provider=r["provider"],
                model=r["model"],
                base_url=r.get("base_url"),
                min_confidence=r.get("min_confidence", 0.0),
                provider_options={
                    k: v for k, v in r.items()
                    if k not in _RULE_KEYS | {"provider", "base_url"}
                },
            )
        )
    return rules


def _parse_fallback_chain(chain_config: list | None, problems: list[str]) -> list[dict]:
    """The router.fallback entries that can be loaded as written.

    An entry carrying a key its provider never reads is refused into
    ``problems``, the same as a rule: kept, it would build a provider that
    silently ignores that key.
    """
    chain: list[dict] = []
    for i, entry in enumerate(chain_config or []):
        refusal = _entry_refusal(entry, _FALLBACK_ENTRY_KEYS)
        if refusal is None:
            chain.append(entry)
        else:
            problems.append(f"router.fallback[{i}] {_entry_label(entry)} refused: {refusal}")
    return chain


def read_router_config(config: dict) -> RouterConfig:
    """Parse the router: section from prometheus.yaml, logging nothing.

    Never raises on a bad entry: what cannot be loaded as written is skipped
    and named in ``.problems``, so an upgrade that starts refusing an entry
    still boots with everything else. /doctor reads ``.problems`` from here;
    the daemon goes through :func:`load_router_config`, which logs them.
    """
    # `or {}`: a section left empty in YAML is null, and .get on it crashed boot.
    rc = config.get("router", {}) or {}
    smart = rc.get("smart_routing", {}) or {}
    esc = rc.get("escalation", {}) or {}
    overrides = rc.get("overrides", {}) or {}

    problems: list[str] = []
    # A membership test, not a read: nothing reads this block, so the config
    # reference must not list it (tests/test_config_drift.py DEPRECATED_KEYS).
    if "auxiliary" in rc:
        problems.append(
            "router.auxiliary: config key is deprecated — nothing ever routed a "
            "task through it, so no provider configured there has been used. "
            "Delete the block."
        )

    return RouterConfig(
        fallback_chain=_parse_fallback_chain(rc.get("fallback", []), problems),
        task_rules=_parse_task_rules(rc.get("rules", []), problems),
        smart_routing_enabled=smart.get("enabled", False),
        max_simple_chars=smart.get("max_simple_chars", 160),
        max_simple_words=smart.get("max_simple_words", 28),
        simple_provider=smart.get("simple_provider"),
        escalation_enabled=esc.get("enabled", False),
        escalation_provider=esc.get("provider"),
        escalation_as_subagent=esc.get("as_subagent", True),
        escalation_budget_usd=esc.get("budget_usd", 1.00),
        # Phase 4: direct-mode provider overrides
        overrides_enabled=overrides.get("enabled", True),
        overrides_sticky=overrides.get("sticky", True),
        problems=problems,
    )


def load_router_config(config: dict) -> RouterConfig:
    """Parse the router: section for the daemon: one WARNING per refused
    entry, then one INFO line naming what did load."""
    cfg = read_router_config(config)
    for problem in cfg.problems:
        log.warning("%s", problem)
    if cfg.task_rules or cfg.fallback_chain or cfg.problems:
        log.info(
            "router: loaded rules [%s], fallback [%s]%s",
            ", ".join(
                f"{r.task_type.value} → {_printable(r.provider)}/{_printable(r.model)}"
                for r in cfg.task_rules
            ),
            ", ".join(_entry_label(e) for e in cfg.fallback_chain),
            f"; {len(cfg.problems)} refused (see the WARNINGs above, or oara doctor)"
            if cfg.problems else "",
        )
    return cfg
