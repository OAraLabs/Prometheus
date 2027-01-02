"""Declarative Bot manifest schema and security-boundary validator (WP-X.48).

Enforces the v1.1 Bot isolation invariants at load time:

* **B-2 / B-3 (Memory & exposure isolation):** Each bot gets its own memory and
  wiki root under ``<workspace>/memory/``. No bot ever writes main memory. An
  ``internet-facing`` bot MUST declare ``memory: isolated`` (never ``read_main``).
* **B-4 (Additive-only critical actions):** ``extra_critical`` may only add to
  the gate's built-in and owner-configured critical rules, never remove or relax them.
* **B-5 (Unattended-eligible model & plan):** Bots run unattended, so any provider
  plan marked ``terms == "interactive"`` in :mod:`prometheus.providers.plans`
  (e.g. coding/token subscriptions restricted to interactive use) is refused.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml

from prometheus.engine.tool_context import BotGuardRefusalError
from prometheus.memory.session_kind import BOT_ID_PATTERN, bot_session_id
from prometheus.permissions.critical import CriticalRules
from prometheus.providers.locality import is_home_address, is_local_provider
from prometheus.providers.plans import (
    PROVIDER_PLANS,
    TERMS_INTERACTIVE,
    Plan,
    active_plan,
    endpoint_env_for,
    plan_by_id,
    plan_for_endpoint,
    plans_for,
    service_for_provider,
)
from prometheus.providers.registry import LOCAL_PROVIDERS, ROOT_ADDRESS_PROVIDERS, provider_base_url

MemoryMode = Literal["isolated", "read_main"]
ExposureMode = Literal["internal", "internet-facing"]
DeploymentMode = Literal["light", "heavy"]
ApprovalMode = Literal["fail", "ask"]
NotifyMode = Literal["none", "news"]

_VALID_MEMORY_MODES = frozenset({"isolated", "read_main"})
_VALID_EXPOSURE_MODES = frozenset({"internal", "internet-facing"})
_VALID_DEPLOYMENT_MODES = frozenset({"light", "heavy"})
_VALID_APPROVAL_MODES = frozenset({"fail", "ask"})

#: Allowed restricted profiles for ``exposure: internet-facing`` bots (never ``full`` or owner profiles).
INTERNET_FACING_ALLOWED_PROFILES: frozenset[str] = frozenset({"minimal", "research", "coder"})

#: Documented safe tool allowlist for ``exposure: internet-facing`` bots (no bash, computer-use,
#: owner messaging, vault, audit_query, cron, sessions_send, sessions_spawn, or arbitrary MCP tools).
INTERNET_FACING_SAFE_TOOLS: frozenset[str] = frozenset({
    "read_file",
    "write_file",
    "edit_file",
    "grep",
    "glob",
    "web_search",
    "web_fetch",
    "todo_write",
    "memory",
    "wiki_query",
    "skill",
})

_BOT_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,127}$")
_MAX_BOT_SKILLS = 64

#: Strict allowlist of top-level bot manifest keys so unknown fields can never bypass validation or widening checks.
KNOWN_MANIFEST_KEYS: frozenset[str] = frozenset({
    "id",
    "name",
    "soul",
    "profile",
    "workspace",
    "deployment",
    "exposure",
    "memory",
    "approval_mode",
    "notify",
    "enabled",
    "group",
    "tags",
    "allowed_tools",
    "mcp_tools",
    "skills",
    "browser",
    "model",
    "limits",
    "extra_critical",
    "routines",
    "watch_folders",
    "triggers",
    "delegates_to",
})

#: Validation constants for Phase 5 inbound triggers & scoped bot delegation.
MAX_BOT_TRIGGERS = 16
MAX_BOT_DELEGATES = 8
MAX_TRIGGER_PROMPT_CHARS = 4000
MAX_TRIGGER_EVENTS = 32
MAX_TRIGGER_SENDERS = 64
MIN_TRIGGER_REPLAY_WINDOW = 30
MAX_TRIGGER_REPLAY_WINDOW = 3600
MIN_TRIGGER_RATE_LIMIT = 1
MAX_TRIGGER_RATE_LIMIT = 60
_TRIGGER_ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$")
_SECRET_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_SIGNATURE_HEADER_RE = re.compile(r"^[A-Za-z0-9-]{3,64}$")
_EVENT_NAME_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,64}$")
_TRIGGER_PLATFORMS = frozenset({"slack", "telegram", "discord"})
_FORBIDDEN_SIGNATURE_HEADERS = frozenset({"authorization", "cookie", "host", "content-type", "content-length"})
_FORBIDDEN_WEBHOOK_SECRET_ENVS = frozenset({
    "PROMETHEUS_API_TOKEN",
    "PROMETHEUS_TELEGRAM_TOKEN",
    "PROMETHEUS_SLACK_BOT_TOKEN",
    "PROMETHEUS_SLACK_APP_TOKEN",
    "PROMETHEUS_DISCORD_TOKEN",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "XAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "MOONSHOT_API_KEY",
    "ZAI_API_KEY",
    "MIMO_API_KEY",
    "QWEN_API_KEY",
    "DASHSCOPE_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "SLACK_BOT_TOKEN",
    "SLACK_APP_TOKEN",
    "DISCORD_BOT_TOKEN",
})
_WEBHOOK_TRIGGER_KEYS = frozenset({
    "id",
    "kind",
    "enabled",
    "prompt_template",
    "secret_env",
    "signature_header",
    "replay_window_seconds",
    "require_timestamp",
    "allowed_events",
    "rate_limit_per_minute",
})
_CHANNEL_TRIGGER_KEYS = frozenset({
    "id",
    "kind",
    "enabled",
    "prompt_template",
    "platform",
    "channel_id",
    "sender_allowlist",
    "mention_only",
    "prefix",
    "rate_limit_per_minute",
})

#: Forbidden manifest keys that would attempt to weaken or replace the security gate's critical list.
_FORBIDDEN_CRITICAL_RELAXATION_KEYS = frozenset({
    "remove_critical",
    "exempt_critical",
    "disable_critical",
    "override_critical",
    "critical_exceptions",
    "skip_critical",
    "critical",
    "critical_rules",
    "allow_critical",
    "exclude_critical",
})

#: Canonical MCP registry tool name (``mcp__<server>__<tool>``). Enforced on ``mcp_tools``
#: so a manifest can never smuggle built-in tools (e.g. ``bash`` or ``cron_create``) via ``mcp_tools``.
_MCP_TOOL_NAME_RE = re.compile(r"^mcp__[A-Za-z0-9_-]+__[A-Za-z0-9_.-]+$")

#: Sensitive directories a bot workspace may never equal or reside under.
_FORBIDDEN_WORKSPACE_SUBTREES = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".config/prometheus",
)


class BotManifestError(ValueError):
    """Raised when a bot manifest violates schema or security invariants."""


class BotPlanNotAllowedError(BotManifestError, BotGuardRefusalError):
    """Raised when a bot attempts to use an interactive-only model plan (B-5)."""


@dataclass(frozen=True)
class BotModelSpec:
    """Declared model backend and plan for a bot."""

    backend: str
    plan: str | None = None
    model: str | None = None
    base_url: str | None = None


MISSED_POLICIES: frozenset[str] = frozenset({"skip", "run_once"})
#: ``run_once``: a routine missed while the machine slept or the daemon was off runs once when it
#: comes back, if the missed slot is within ``missed_window_hours`` (what routines did before this
#: setting existed, while the daemon stayed up). ``skip`` waits for the next slot instead.
DEFAULT_MISSED_POLICY: str = "run_once"
DEFAULT_MISSED_WINDOW_HOURS: int = 6
MAX_MISSED_WINDOW_HOURS: int = 72


@dataclass(frozen=True)
class BotRoutineSpec:
    """One scheduled routine belonging to a bot."""

    id: str
    schedule: str
    prompt: str
    enabled: bool = True
    missed_policy: str = DEFAULT_MISSED_POLICY
    missed_window_hours: int = DEFAULT_MISSED_WINDOW_HOURS


TriggerKind = Literal["webhook", "channel"]
TriggerPlatform = Literal["slack", "telegram", "discord"]


@dataclass(frozen=True)
class BotTriggerSpec:
    """One inbound event trigger belonging to a bot (Phase 5).

    Supports signed HMAC-SHA256 webhooks (``kind="webhook"``) and routed gateway
    channel messages (``kind="channel"``). Never embeds raw secrets — webhook
    triggers reference an environment variable name via ``secret_env``.
    """

    id: str
    kind: TriggerKind
    prompt_template: str
    enabled: bool = True
    # Webhook-only fields
    secret_env: str | None = None
    signature_header: str = "X-Prometheus-Signature-256"
    replay_window_seconds: int = 300
    require_timestamp: bool = False
    allowed_events: tuple[str, ...] = ()
    # Channel-only fields
    platform: TriggerPlatform | None = None
    channel_id: str | None = None
    sender_allowlist: tuple[str, ...] = ()
    mention_only: bool = True
    prefix: str | None = None
    # Common
    rate_limit_per_minute: int = 10

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a clean JSON/YAML-safe dict (never exposes secret values)."""
        base: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "enabled": self.enabled,
            "prompt_template": self.prompt_template,
            "rate_limit_per_minute": self.rate_limit_per_minute,
        }
        if self.kind == "webhook":
            base["secret_env"] = self.secret_env
            base["signature_header"] = self.signature_header
            base["replay_window_seconds"] = self.replay_window_seconds
            base["require_timestamp"] = self.require_timestamp
            if self.allowed_events:
                base["allowed_events"] = list(self.allowed_events)
        else:
            base["platform"] = self.platform
            base["channel_id"] = self.channel_id
            base["mention_only"] = self.mention_only
            if self.sender_allowlist:
                base["sender_allowlist"] = list(self.sender_allowlist)
            if self.prefix:
                base["prefix"] = self.prefix
        return base


MAX_BOT_WATCH_FOLDERS: int = 16
MIN_WATCH_COOLDOWN_SECONDS: int = 10
MAX_WATCH_COOLDOWN_SECONDS: int = 86400
DEFAULT_WATCH_COOLDOWN_SECONDS: int = 60


@dataclass(frozen=True)
class BotWatchFolderSpec:
    """One local folder file-drop trigger belonging to an ``internal`` bot."""

    id: str
    path: str
    prompt: str
    glob: str = "*"
    enabled: bool = True
    cooldown_seconds: int = DEFAULT_WATCH_COOLDOWN_SECONDS
    # Set only when a saved folder stopped being valid after it was saved (it became a link, or a
    # denied path now covers it). The bot still loads; this one trigger is skipped and the reason is
    # shown. ``path`` then holds the text as saved, so the YAML round-trips unchanged.
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class BotLimits:
    """Resource caps enforced on every bot run."""

    spend_daily_usd: float = 5.0
    max_turns_per_run: int = 20


@dataclass(frozen=True)
class BotExtraCritical:
    """Additive-only critical actions declared by a bot manifest (B-4)."""

    tools: tuple[str, ...] = ()
    commands: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()

    def to_critical_rules(self) -> CriticalRules:
        """Return a :class:`CriticalRules` carrying ONLY these additive entries."""
        return CriticalRules(
            tools=self.tools,
            commands=self.commands,
            paths=self.paths,
        )


@dataclass(frozen=True)
class BotMemoryNamespace:
    """Isolated memory, wiki, and LCM storage roots for one bot (B-2 / B-3).

    ``can_write_main_memory`` is ALWAYS ``False``: promoting a fact from a bot
    into the owner's main memory is an explicit owner action, never a bot write.
    """

    bot_id: str
    root: Path
    memory_dir: Path
    memory_db: Path
    memory_md: Path
    user_md: Path
    wiki_dir: Path
    lcm_db: Path
    can_read_main_memory: bool
    can_write_main_memory: Literal[False] = False

    def to_scope(self) -> Any:
        """Convert to a runtime :class:`prometheus.engine.tool_context.BotMemoryScope`."""
        from prometheus.engine.tool_context import BotMemoryScope

        return BotMemoryScope(
            bot_id=self.bot_id,
            memory_dir=self.memory_dir,
            memory_md=self.memory_md,
            user_md=self.user_md,
            wiki_dir=self.wiki_dir,
            memory_db=self.memory_db,
            lcm_db=self.lcm_db,
            can_read_main_memory=self.can_read_main_memory,
            can_write_main_memory=False,
            workspace=self.root,
        )


@dataclass(frozen=True)
class BotBrowserSpec:
    """Declarative domain-fenced browser profile policy for an internal bot (Phase 4)."""

    enabled: bool = False
    persistent: bool = False
    allowed_domains: tuple[str, ...] = ()


@dataclass(frozen=True)
class BotManifest:
    """Validated declarative package for one ongoing Bot persona."""

    id: str
    name: str
    soul: str
    profile: str
    model: BotModelSpec
    workspace: Path
    memory: MemoryMode = "isolated"
    exposure: ExposureMode = "internal"
    deployment: DeploymentMode = "light"
    approval_mode: ApprovalMode = "fail"
    #: ``news``: a run that ends while nobody is watching sends the owner's phones one quiet push that says which bot
    #: and which chat, and nothing of what was said (push/bot_news.py). ``none``, the default, sends nothing.
    notify: NotifyMode = "none"
    allowed_tools: tuple[str, ...] = ()
    mcp_tools: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    browser: BotBrowserSpec = field(default_factory=BotBrowserSpec)
    routines: tuple[BotRoutineSpec, ...] = ()
    watch_folders: tuple[BotWatchFolderSpec, ...] = ()
    triggers: tuple[BotTriggerSpec, ...] = ()
    delegates_to: tuple[str, ...] = ()
    limits: BotLimits = field(default_factory=BotLimits)
    extra_critical: BotExtraCritical = field(default_factory=BotExtraCritical)
    enabled: bool = True
    group: str | None = None
    tags: tuple[str, ...] = ()
    source_path: Path | None = None

    def session_id(self, suffix: str = "main") -> str:
        """Canonical session id ``bot:<id>:<suffix>``."""
        return bot_session_id(self.id, suffix)

    def delegation_scope(self) -> Any:
        """Return this bot's runtime :class:`prometheus.engine.tool_context.BotDelegationScope`."""
        from prometheus.engine.tool_context import BotDelegationScope

        allowed = self.delegates_to if self.exposure == "internal" else ()
        return BotDelegationScope(
            bot_id=self.id,
            allowed_targets=allowed,
        )

    def memory_namespace(self) -> BotMemoryNamespace:
        """Return this bot's isolated memory/wiki/LCM paths and main-memory read policy."""
        from prometheus.config.paths import lcm_db_path_in

        mem_dir = self.workspace / "memory"
        return BotMemoryNamespace(
            bot_id=self.id,
            root=self.workspace,
            memory_dir=mem_dir,
            memory_db=mem_dir / "memory.db",
            memory_md=mem_dir / "MEMORY.md",
            user_md=mem_dir / "USER.md",
            wiki_dir=mem_dir / "wiki",
            lcm_db=lcm_db_path_in(mem_dir),
            can_read_main_memory=(self.memory == "read_main" and self.exposure == "internal"),
            can_write_main_memory=False,
        )

    def browser_profile_dir(self, *, bots_dir: Path | None = None) -> Path:
        """Return the OS-floored ``browser-profile`` folder strictly inside the bot folder and outside workspace."""
        from prometheus.config.paths import config_dir_path

        # Keep path unresolved so BotBrowserScope.safe_profile_dir() can inspect every ancestor for symlinks.
        if bots_dir is not None:
            bot_root = Path(bots_dir).expanduser() / self.id
        elif self.source_path is not None and self.source_path.name in ("bot.yaml", "bot.yml"):
            bot_root = Path(self.source_path).expanduser().parent
        elif self.workspace.parent.name == self.id:
            bot_root = self.workspace.parent
        else:
            bot_root = config_dir_path().expanduser() / "bots" / self.id
        return bot_root / "browser-profile"

    def browser_scope(self, *, bots_dir: Path | None = None) -> Any:
        """Build the runtime :class:`prometheus.engine.tool_context.BotBrowserScope`."""
        from prometheus.engine.tool_context import BotBrowserScope

        enabled = bool(self.browser.enabled and self.exposure == "internal")
        persistent = bool(enabled and self.browser.persistent)
        return BotBrowserScope(
            bot_id=self.id,
            enabled=enabled,
            persistent=persistent,
            profile_dir=self.browser_profile_dir(bots_dir=bots_dir) if persistent else None,
            allowed_domains=self.browser.allowed_domains if enabled else (),
            workspace=self.workspace,
        )

    def effective_critical_rules(self, base: CriticalRules | None = None) -> CriticalRules:
        """Merge ``extra_critical`` additively onto *base* (never removes any base rule)."""
        base_rules = base if base is not None else CriticalRules()
        return base_rules.with_extra(
            tools=self.extra_critical.tools,
            commands=self.extra_critical.commands,
            paths=self.extra_critical.paths,
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Safe, JSON-serializable summary (never exposes credentials or raw environment)."""
        ns = self.memory_namespace()
        return {
            "id": self.id,
            "name": self.name,
            "profile": self.profile,
            "deployment": self.deployment,
            "exposure": self.exposure,
            "memory": self.memory,
            "approval_mode": self.approval_mode,
            "notify": self.notify,
            "can_read_main_memory": ns.can_read_main_memory,
            "can_write_main_memory": ns.can_write_main_memory,
            "workspace": str(self.workspace),
            "model": {
                "backend": self.model.backend,
                "plan": self.model.plan,
                "model": self.model.model,
            },
            "limits": {
                "spend_daily_usd": self.limits.spend_daily_usd,
                "max_turns_per_run": self.limits.max_turns_per_run,
            },
            "routines_count": len(self.routines),
            "triggers_count": len(self.triggers),
            "mcp_tools": list(self.mcp_tools),
            "skills": list(self.skills),
            "browser": {
                "enabled": self.browser.enabled,
                "persistent": self.browser.persistent,
                "allowed_domains": list(self.browser.allowed_domains),
            },
            "delegates_to": list(self.delegates_to),
            "enabled": self.enabled,
            "group": self.group,
            "tags": list(self.tags),
        }


def _resolve_service_id(backend: str) -> str | None:
    """Resolve a bot's declared model backend to a ``PROVIDER_PLANS`` service id, if any."""
    key = backend.strip().lower()
    if not key:
        return None
    if key in PROVIDER_PLANS:
        return key
    return service_for_provider(key)


def _normalize_endpoint_url(raw_url: str) -> str:
    """Canonicalize an endpoint URL for comparison (case-folded scheme/host, default ports stripped)."""
    text = raw_url.strip()
    if not text:
        return ""
    parsed = urlsplit(text)
    if not parsed.scheme or not parsed.hostname:
        return text.rstrip("/")
    scheme = parsed.scheme.lower()
    host = parsed.hostname.lower()
    try:
        port = parsed.port
    except ValueError:
        return text.rstrip("/")
    default_port = 443 if scheme == "https" else (80 if scheme == "http" else None)
    netloc = f"{host}:{port}" if (port is not None and port != default_port) else host
    path = parsed.path.rstrip("/")
    return f"{scheme}://{netloc}{path}"


def _same_endpoint(backend: str, declared: str, live: str) -> bool:
    """Whether a bot's declared address is the live provider's. A llama.cpp or Ollama address names the same server
    with or without a trailing ``/v1`` (``providers.registry.provider_base_url``)."""
    if _normalize_endpoint_url(declared) == _normalize_endpoint_url(live):
        return True
    for provider in ROOT_ADDRESS_PROVIDERS:
        if backend == normalize_backend_name(provider):
            return _normalize_endpoint_url(provider_base_url(provider, declared.strip())) == _normalize_endpoint_url(
                provider_base_url(provider, live.strip()))
    return False


def _interactive_plan_for_url(raw_url: str) -> tuple[str, Plan] | None:
    """Return ``(service_id, plan)`` if *raw_url* matches ANY interactive-only plan endpoint."""
    norm = _normalize_endpoint_url(raw_url)
    if not norm:
        return None
    for svc_id, svc_plans in PROVIDER_PLANS.items():
        for plan in svc_plans:
            if plan.terms == TERMS_INTERACTIVE and plan.endpoint:
                if _normalize_endpoint_url(plan.endpoint) == norm:
                    return svc_id, plan
    return None


def check_unattended_plan_eligibility(
    model_spec: BotModelSpec,
    *,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Verify that *model_spec* is eligible for unattended bot execution (B-5).

    Raises :class:`BotManifestError` when the resolved provider/plan or endpoint
    is marked ``terms == "interactive"`` (for example, coding or token
    subscription plans restricted by their provider to interactive human use),
    when ``base_url`` contradicts a declared ``plan``, or when an unknown plan
    id is named for a provider with a fixed plan list.
    """
    # 1. Always screen an explicit base_url against EVERY interactive-only endpoint
    #    across all providers (catches openai_compatible + interactive URL, contradictory
    #    plan + interactive base_url, uppercase hostnames, and default :443/:80 ports).
    if model_spec.base_url:
        hit = _interactive_plan_for_url(model_spec.base_url)
        if hit is not None:
            _hit_svc, hit_plan = hit
            raise BotPlanNotAllowedError(
                f"backend {model_spec.backend!r} endpoint matches plan {hit_plan.id!r} "
                f"({hit_plan.label}), which is restricted to interactive use and cannot run "
                f"unattended bots; choose a metered or local backend"
            )

    service_id = _resolve_service_id(model_spec.backend)
    if service_id is None:
        return  # Local or single-host metered provider without interactive-only plans.

    service_plans = plans_for(service_id)
    if not service_plans:
        return

    resolved_plan_id: str | None
    if model_spec.plan:
        declared = plan_by_id(service_id, model_spec.plan)
        if declared is None:
            valid = ", ".join(p.id for p in service_plans)
            raise BotManifestError(
                f"unknown plan {model_spec.plan!r} for backend {model_spec.backend!r} "
                f"(known plans: {valid})"
            )
        if (
            model_spec.base_url
            and declared.endpoint
            and _normalize_endpoint_url(model_spec.base_url) != _normalize_endpoint_url(declared.endpoint)
        ):
            raise BotManifestError(
                f"backend {model_spec.backend!r} base_url contradicts declared plan {declared.id!r}"
            )
        resolved_plan_id = declared.id
    elif model_spec.base_url:
        resolved_plan_id = plan_for_endpoint(service_id, _normalize_endpoint_url(model_spec.base_url))
    else:
        # Check the raw config/env endpoint through the normalized URL matcher first so
        # uppercase hostnames or explicit :443 ports cannot bypass as "custom".
        user_entry = ((config or {}).get("slash_commands") or {}).get(service_id) or {}
        pinned = user_entry.get("base_url")
        if pinned:
            hit = _interactive_plan_for_url(str(pinned))
            if hit is not None:
                _hit_svc, hit_plan = hit
                raise BotPlanNotAllowedError(
                    f"backend {model_spec.backend!r} plan {hit_plan.id!r} ({hit_plan.label}) is restricted "
                    f"to interactive use and cannot run unattended bots; choose a metered or local backend"
                )
        else:
            environ = os.environ if env is None else env
            env_url = environ.get(endpoint_env_for(service_id), "")
            if env_url:
                hit = _interactive_plan_for_url(env_url)
                if hit is not None:
                    _hit_svc, hit_plan = hit
                    raise BotPlanNotAllowedError(
                        f"backend {model_spec.backend!r} plan {hit_plan.id!r} ({hit_plan.label}) is restricted "
                        f"to interactive use and cannot run unattended bots; choose a metered or local backend"
                    )
        resolved_plan_id = active_plan(service_id, config=config, env=env)

    plan = plan_by_id(service_id, resolved_plan_id or "")
    if plan is not None and plan.terms == TERMS_INTERACTIVE:
        raise BotPlanNotAllowedError(
            f"backend {model_spec.backend!r} plan {plan.id!r} ({plan.label}) is restricted "
            f"to interactive use and cannot run unattended bots; choose a metered or local backend"
        )


_BACKEND_ALIASES: dict[str, str] = {
    "llama_cpp": "local",
    "llama-cpp": "local",
    "llamacpp": "local",
    "local": "local",
    "ollama": "ollama",
    "lmstudio": "lm_studio",
    "lm_studio": "lm_studio",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "openai": "openai",
    "openrouter": "openrouter",
    "google": "google",
    "gemini": "google",
    "xai": "xai",
    "grok": "xai",
    "deepseek": "deepseek",
    "minimax": "minimax",
    "moonshot": "moonshot",
    "kimi": "moonshot",
    "zhipu": "zhipu",
    "glm": "zhipu",
    "openai_compat": "openai_compatible",
    "openai-compatible": "openai_compatible",
    "openai_compatible": "openai_compatible",
}


def normalize_backend_name(name: str | None) -> str:
    """Canonicalize a backend/provider identifier for manifest-vs-live-provider matching."""
    raw = (name or "").strip().lower()
    if not raw:
        return ""
    return _BACKEND_ALIASES.get(raw, raw)


#: ``(manifest name, live name)`` pairs that are one service. ``telemetry.cost.provider_id_of`` names an ``openai``
#: provider at OpenAI's own hosts by its key card, ``gpt``; a bot that says ``backend: openai`` means that service. Not an
#: alias in ``_BACKEND_ALIASES``: only this pair is accepted, and every other name compares as before.
_SAME_SERVICE: frozenset[tuple[str, str]] = frozenset({("openai", "gpt")})


def _live_provider_identity(provider_obj: object) -> tuple[str, str | None, str | None]:
    """Return ``(normalized_backend, plan_id, base_url)`` for a live provider object."""
    from prometheus.telemetry.cost import provider_plan_stamp

    if getattr(provider_obj, "_is_bot_budget_proxy", False):
        inner = getattr(provider_obj, "_provider", None)
        if inner is not None:
            provider_obj = inner

    p_id, p_plan = provider_plan_stamp(provider_obj)
    if not p_id:
        raw_name = getattr(provider_obj, "provider_name", None)
        if isinstance(raw_name, str) and raw_name.strip():
            p_id = raw_name.strip()
        else:
            cls_name = type(provider_obj).__name__.lower()
            if "anthropic" in cls_name:
                p_id = "anthropic"
            elif "ollama" in cls_name:
                p_id = "ollama"
            elif "llama" in cls_name:
                p_id = "local"
            elif "stub" in cls_name:
                p_id = "stub"
    if not p_plan:
        raw_plan = getattr(provider_obj, "plan", None) or getattr(provider_obj, "plan_id", None)
        if isinstance(raw_plan, str) and raw_plan.strip():
            p_plan = raw_plan.strip()
    live_url: str | None = None
    for attr in ("base_url", "_base_url", "api_base", "endpoint"):
        raw = getattr(provider_obj, attr, None)
        if isinstance(raw, str) and raw.strip():
            live_url = raw.strip()
            break
    return normalize_backend_name(p_id), p_plan, live_url


#: The one manifest word that means "my own machine", not one engine. llama.cpp keeps running at any address, as
#: before: its spellings share this canonical name. Ollama, LM Studio, vLLM, TensorFold and ``openai_compatible`` run
#: only at a home address (``providers.locality.is_home_address``); to run one of them elsewhere, name the engine. The
#: check reads what the manifest wrote, so ``backend: llama_cpp`` stays a pin to llama.cpp.
_ANY_LOCAL_BACKEND = "local"


def assert_provider_unattended_eligible(provider_obj: object | None) -> None:
    """Refuse live provider objects whose endpoint, plan, or billing mode is interactive-only (B-5)."""
    if provider_obj is None:
        return
    for attr in ("base_url", "_base_url", "api_base", "endpoint"):
        raw = getattr(provider_obj, attr, None)
        if isinstance(raw, str) and raw.strip():
            hit = _interactive_plan_for_url(raw)
            if hit is not None:
                _svc, hit_plan = hit
                raise BotPlanNotAllowedError(
                    f"active provider endpoint matches interactive-only plan {hit_plan.id!r} "
                    f"({hit_plan.label}), which cannot run unattended bots"
                )
    live_backend, live_plan, _live_url = _live_provider_identity(provider_obj)
    if live_plan:
        svc = _resolve_service_id(live_backend) if live_backend else None
        if svc is not None:
            plan_obj = plan_by_id(svc, live_plan)
            if plan_obj is not None and plan_obj.terms == TERMS_INTERACTIVE:
                raise BotPlanNotAllowedError(
                    f"active provider plan {plan_obj.id!r} ({plan_obj.label}) is restricted "
                    f"to interactive use and cannot run unattended bots"
                )
        else:
            # Check all services if backend name was generic (e.g. openai_compatible).
            for _svc_id, svc_plans in PROVIDER_PLANS.items():
                for plan_obj in svc_plans:
                    if plan_obj.id == live_plan and plan_obj.terms == TERMS_INTERACTIVE:
                        raise BotPlanNotAllowedError(
                            f"active provider plan {plan_obj.id!r} ({plan_obj.label}) is restricted "
                            f"to interactive use and cannot run unattended bots"
                        )
    # Also refuse explicit interactive/subscription flags on custom provider objects.
    terms_attr = getattr(provider_obj, "plan_terms", None) or getattr(provider_obj, "terms", None)
    if isinstance(terms_attr, str) and terms_attr.strip().lower() == TERMS_INTERACTIVE:
        raise BotPlanNotAllowedError(
            "active provider is marked interactive-only and cannot run unattended bots"
        )
    billing_attr = getattr(provider_obj, "billing_mode", None)
    if isinstance(billing_attr, str) and billing_attr.strip().lower() == "subscription":
        raise BotPlanNotAllowedError(
            "active provider uses an interactive subscription billing mode and cannot run unattended bots"
        )


def assert_provider_matches_manifest(
    manifest: BotManifest,
    provider_obj: object | None,
    *,
    unattended: bool = False,
) -> None:
    """Verify the live provider actually serves ``manifest.model`` (backend, plan, base_url); refuse on mismatch.

    ``backend: local`` means the owner's own machine. llama.cpp keeps running at any address, as before. Ollama,
    LM Studio, vLLM, TensorFold and ``openai_compatible`` run only at a home address (``providers.locality``: this
    computer, the home network or the tailnet); a server with no known address is refused. To run on one of them
    elsewhere, name the engine (``backend: vllm``). Every other name, llama.cpp's own spellings included, must match
    the live provider's engine.

    In unattended runs (``unattended=True`` or active ``RUN_UNATTENDED`` context), a live provider
    whose backend cannot be positively identified is refused rather than silently passed.
    """
    from prometheus.engine.tool_context import is_unattended_run

    assert_provider_unattended_eligible(provider_obj)
    effective_unattended = bool(unattended) or is_unattended_run()
    if provider_obj is None:
        if effective_unattended:
            raise BotPlanNotAllowedError(
                f"bot {manifest.id!r} declares model.backend={manifest.model.backend!r}, "
                f"but no live provider is configured (None); refusing unattended run"
            )
        return
    declared_backend = normalize_backend_name(manifest.model.backend)
    live_backend, live_plan, live_url = _live_provider_identity(provider_obj)
    if (declared_backend, live_backend) in _SAME_SERVICE:
        declared_backend = live_backend
    if effective_unattended and not live_backend:
        raw_obj = (
            getattr(provider_obj, "_provider", provider_obj)
            if getattr(provider_obj, "_is_bot_budget_proxy", False)
            else provider_obj
        )
        provider_label = f"{type(raw_obj).__module__}.{type(raw_obj).__qualname__}"
        raise BotPlanNotAllowedError(
            f"bot {manifest.id!r} declares model.backend={manifest.model.backend!r}, "
            f"but active provider {provider_label!r} could not be identified; "
            f"refusing unattended run on unidentified provider"
        )
    # Allow explicit test stubs only when backend is stub; otherwise enforce exact backend match.
    if live_backend and live_backend != "stub" and declared_backend != live_backend:
        # Allow openai_compatible to match any OpenAI-compat provider when explicit base_url matches.
        compat_match = (
            declared_backend == "openai_compatible"
            and live_backend in ("openai_compatible", "openai")
            and manifest.model.base_url is not None
            and bool(manifest.model.base_url)
            and live_url is not None
            and bool(live_url)
            and _normalize_endpoint_url(manifest.model.base_url) == _normalize_endpoint_url(live_url)
        )
        # ``backend: local`` runs on whichever of the owner's own servers is live, at a home address; a named engine
        # stays pinned. (llama.cpp with ``local`` never gets here: both normalize to "local".)
        wrote_local = manifest.model.backend.strip().lower() == _ANY_LOCAL_BACKEND
        any_own_server = (
            wrote_local
            and is_local_provider(live_backend, live_url)
            and is_home_address(live_url)
        )
        if wrote_local and live_backend in LOCAL_PROVIDERS and not any_own_server:
            where = "is not at a home address" if live_url else "has no known address"
            raise BotPlanNotAllowedError(
                f"bot {manifest.id!r} declares model.backend={manifest.model.backend!r}, but active provider "
                f"{live_backend!r} {where}; refusing to run on mismatched backend. `backend: local` runs only on a "
                f"server at a home address; to run on this one, name its engine: `backend: {live_backend}`"
            )
        if not (compat_match or any_own_server):
            raise BotPlanNotAllowedError(
                f"bot {manifest.id!r} declares model.backend={manifest.model.backend!r}, "
                f"but active provider is {live_backend!r}; refusing to run on mismatched backend"
            )
    if manifest.model.plan:
        if live_backend != "stub" and live_plan and live_plan.strip().lower() != manifest.model.plan.strip().lower():
            raise BotPlanNotAllowedError(
                f"bot {manifest.id!r} declares model.plan={manifest.model.plan!r}, "
                f"but active provider plan is {live_plan!r}; refusing to run on mismatched plan"
            )
        if live_backend != "stub" and not live_plan:
            svc = _resolve_service_id(manifest.model.backend)
            if svc is not None and plans_for(svc):
                raise BotPlanNotAllowedError(
                    f"bot {manifest.id!r} declares model.plan={manifest.model.plan!r}, "
                    f"but active provider has no verified plan; refusing to run unverified"
                )
    if manifest.model.base_url and live_url:
        if not _same_endpoint(live_backend, manifest.model.base_url, live_url):
            raise BotPlanNotAllowedError(
                f"bot {manifest.id!r} declares base_url={manifest.model.base_url!r}, "
                f"but active provider endpoint is {live_url!r}; refusing to run on mismatched endpoint"
            )


def _assert_no_symlink_in_subpath(path: Path, anchor: Path, label: str) -> None:
    """Reject any symlink component in *path* down to *anchor*."""
    stop = anchor.resolve()
    cur = path
    while True:
        if cur.is_symlink():
            raise BotManifestError(f"{label} may not contain symlink component: {cur}")
        if cur == stop or cur == cur.parent:
            break
        try:
            if cur.resolve() == stop:
                break
        except OSError:
            pass
        cur = cur.parent


def _validate_workspace(
    raw_workspace: Any,
    *,
    bot_id: str,
    config: Mapping[str, Any] | None = None,
    source_path: Path | None = None,
    bots_dir: Path | None = None,
) -> Path:
    """Validate and resolve a bot workspace path, refusing sensitive host roots and denied paths."""
    from prometheus.config.paths import config_dir_path, data_dir_path
    from prometheus.security.path_guard import denying_entry, fold_component, volume_folds_case

    if not isinstance(raw_workspace, str) or not raw_workspace.strip():
        raise BotManifestError("workspace must be a non-empty path string")
    text = raw_workspace.strip()
    if "\x00" in text:
        raise BotManifestError("workspace path may not contain NUL bytes")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        raise BotManifestError("workspace must be an absolute path (or start with ~)")
    try:
        resolved = candidate.resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise BotManifestError(f"workspace path is invalid: {exc}") from exc

    home = Path.home().resolve()
    if resolved == Path(resolved.anchor) or resolved == home:
        raise BotManifestError(f"workspace may not be {resolved}")

    def _same_path(a: Path, b: Path) -> bool:
        if a == b:
            return True
        if volume_folds_case(b.parent if b.parent != b else b):
            return tuple(fold_component(p) for p in a.parts) == tuple(
                fold_component(p) for p in b.parts
            )
        return False

    # Refuse Prometheus's data directory (and every subtree under it: lcm.db, devices.db, tasks.db, etc.).
    try:
        data_root = data_dir_path().expanduser().resolve()
    except (OSError, RuntimeError):
        data_root = None
    if data_root is not None and denying_entry(resolved, [str(data_root)]) is not None:
        raise BotManifestError(
            f"workspace may not target Prometheus's shared data directory ({resolved})"
        )

    # Refuse Prometheus's config/state roots (~/.prometheus and PROMETHEUS_CONFIG_DIR) and all
    # subtrees (wiki/*, config/*, data/*, skills/*, etc.), allowing ONLY dedicated bot directories
    # strictly inside <config_root>/bots/<subpath>.
    config_roots: list[Path] = [(home / ".prometheus").resolve()]
    try:
        cfg_root = config_dir_path().expanduser().resolve()
        if cfg_root not in config_roots:
            config_roots.append(cfg_root)
    except (OSError, RuntimeError):
        pass

    for state_root in config_roots:
        if denying_entry(resolved, [str(state_root)]) is not None:
            bots_subdir = (state_root / "bots").resolve()
            own_bot_dir = (bots_subdir / bot_id).resolve()
            under_own_bot = (
                denying_entry(resolved, [str(own_bot_dir)]) is not None
                and not _same_path(resolved, own_bot_dir)
            )
            if not under_own_bot:
                raise BotManifestError(
                    f"workspace under Prometheus state must reside strictly inside the bot's own folder "
                    f"({own_bot_dir}/<subdir>), got {resolved}"
                )

    # Enforce strict bot-folder confinement whenever loaded from a bots_dir or folder manifest
    # (matching CRUD identically so hand-written manifests cannot plant files under sibling bots).
    if bots_dir is not None:
        bots_root = bots_dir.expanduser().resolve()
        own_folder = (bots_root / bot_id).resolve()
        _assert_no_symlink_in_subpath(candidate, own_folder, "workspace")
        if not _is_within(resolved, own_folder) or _same_path(resolved, own_folder):
            raise BotManifestError(
                f"workspace must resolve strictly inside the bot's own folder ({own_folder}/<subdir>), "
                f"got {resolved}"
            )
    elif source_path is not None and source_path.name in ("bot.yaml", "bot.yml"):
        own_folder = source_path.expanduser().resolve().parent
        _assert_no_symlink_in_subpath(candidate, own_folder, "workspace")
        if not _is_within(resolved, own_folder) or _same_path(resolved, own_folder):
            raise BotManifestError(
                f"workspace must resolve strictly inside the bot's own folder ({own_folder}/<subdir>), "
                f"got {resolved}"
            )

    # Refuse sensitive user subtrees (case-aware on case-insensitive filesystems like APFS).
    forbidden_entries = {str((home / rel).resolve()): rel for rel in _FORBIDDEN_WORKSPACE_SUBTREES}
    sensitive_hit = denying_entry(resolved, forbidden_entries)
    if sensitive_hit is not None:
        raise BotManifestError(
            f"workspace may not reside in sensitive directory {sensitive_hit}"
        )

    # Enforce the shared daemon workspace & denied-paths rules (same matcher as every other surface).
    security_cfg: dict[str, Any] = {}
    if isinstance(config, Mapping):
        raw_sec = config.get("security")
        if isinstance(raw_sec, Mapping):
            security_cfg = dict(raw_sec)

    if resolved.exists():
        from prometheus.context.workspace import validate_workspace_path

        validated, err = validate_workspace_path(text, security_cfg)
        if err is not None or validated is None:
            raise BotManifestError(f"workspace refused: {err}")
        resolved = validated
    else:
        from prometheus.config.shipped_defaults import resolve_denied_paths
        from prometheus.security.path_guard import denied_entry_matches

        raw_entries = resolve_denied_paths(security_cfg)
        resolved_str = str(resolved)
        for raw in raw_entries:
            if denied_entry_matches(resolved_str, raw):
                raise BotManifestError(f"workspace refused: {resolved} is under denied path {raw}")
        entries: dict[str, str] = {}
        for raw in raw_entries:
            entries.setdefault(str(Path(raw).expanduser()), raw)
        hit = denying_entry(resolved, entries)
        if hit is not None:
            raise BotManifestError(
                f"workspace refused: {resolved} is under denied path {entries[hit]}"
            )

    # Refuse workspaces equal to or overlapping `<bot_folder>/browser-profile` (case-insensitive for APFS).
    if any(part.lower() == "browser-profile" for part in resolved.parts):
        raise BotManifestError("workspace may not overlap a bot browser-profile directory")

    # B-1: a bot's writable workspace must NEVER contain its own manifest file (or equal its
    # package root folder), otherwise the bot could edit bot.yaml and escalate privileges.
    if source_path is not None:
        try:
            src_resolved = source_path.expanduser().resolve()
        except (OSError, RuntimeError):
            src_resolved = source_path
        if _is_within(src_resolved, resolved):
            raise BotManifestError("workspace may not contain the bot's own manifest file")
        if source_path.name in ("bot.yaml", "bot.yml") and _same_path(resolved, src_resolved.parent):
            raise BotManifestError(
                "workspace must be a subdirectory inside the bot folder, not the bot root itself"
            )

    return resolved


def _string_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise BotManifestError(f"{field_name} must be a list of strings")
    return tuple(v.strip() for v in value if v.strip())


def _parse_mcp_tools(value: Any) -> tuple[str, ...]:
    """Validate and deduplicate ``mcp_tools`` (canonical ``mcp__<server>__<tool>`` names only)."""
    items = _string_tuple(value, "mcp_tools")
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not _MCP_TOOL_NAME_RE.fullmatch(item):
            raise BotManifestError(
                f"mcp_tools entries must be canonical MCP tool names (mcp__<server>__<tool>), got {item!r}"
            )
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _parse_model(raw: Any) -> BotModelSpec:
    if isinstance(raw, str) and raw.strip():
        return BotModelSpec(backend=raw.strip())
    if not isinstance(raw, Mapping):
        raise BotManifestError("model must be a mapping with at least 'backend'")
    backend = raw.get("backend")
    if not isinstance(backend, str) or not backend.strip():
        raise BotManifestError("model.backend must be a non-empty string")
    plan = raw.get("plan")
    if plan is not None and (not isinstance(plan, str) or not plan.strip()):
        raise BotManifestError("model.plan must be a non-empty string when provided")
    model_name = raw.get("model")
    if model_name is not None and (not isinstance(model_name, str) or not model_name.strip()):
        raise BotManifestError("model.model must be a non-empty string when provided")
    base_url = raw.get("base_url")
    if base_url is not None and (not isinstance(base_url, str) or not base_url.strip()):
        raise BotManifestError("model.base_url must be a non-empty string when provided")
    return BotModelSpec(
        backend=backend.strip(),
        plan=plan.strip() if isinstance(plan, str) else None,
        model=model_name.strip() if isinstance(model_name, str) else None,
        base_url=base_url.strip() if isinstance(base_url, str) else None,
    )


def _parse_limits(raw: Any) -> BotLimits:
    if raw is None:
        return BotLimits()
    if not isinstance(raw, Mapping):
        raise BotManifestError("limits must be a mapping")
    spend = raw.get("spend_daily_usd", 5.0)
    if (
        isinstance(spend, bool)
        or not isinstance(spend, (int, float))
        or not math.isfinite(float(spend))
        or spend <= 0
    ):
        raise BotManifestError("limits.spend_daily_usd must be a finite positive number")
    max_turns = raw.get("max_turns_per_run", 20)
    if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
        raise BotManifestError("limits.max_turns_per_run must be a positive integer")
    return BotLimits(spend_daily_usd=float(spend), max_turns_per_run=max_turns)


def _parse_extra_critical(raw: Any) -> BotExtraCritical:
    if raw is None:
        return BotExtraCritical()
    if not isinstance(raw, Mapping):
        raise BotManifestError("extra_critical must be a mapping")
    bad_keys = _FORBIDDEN_CRITICAL_RELAXATION_KEYS.intersection(raw.keys())
    if bad_keys:
        raise BotManifestError(
            "bot manifests may only add critical actions via extra_critical, never remove them "
            f"(forbidden key(s): {', '.join(sorted(bad_keys))})"
        )
    allowed_keys = {"tools", "commands", "paths"}
    unknown = set(raw.keys()) - allowed_keys
    if unknown:
        raise BotManifestError(
            f"unknown key(s) in extra_critical: {', '.join(sorted(unknown))}"
        )
    tools = _string_tuple(raw.get("tools"), "extra_critical.tools")
    commands = _string_tuple(raw.get("commands"), "extra_critical.commands")
    paths = _string_tuple(raw.get("paths"), "extra_critical.paths")
    for field_name, items in (
        ("extra_critical.tools", tools),
        ("extra_critical.commands", commands),
        ("extra_critical.paths", paths),
    ):
        for item in items:
            if item.startswith(("!", "-")):
                raise BotManifestError(
                    f"{field_name} may only add critical actions, never negate/remove them ({item!r})"
                )
    return BotExtraCritical(tools=tools, commands=commands, paths=paths)


def _parse_routines(raw: Any) -> tuple[BotRoutineSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise BotManifestError("routines must be a list")
    out: list[BotRoutineSpec] = []
    seen_ids: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise BotManifestError(f"routines[{i}] must be a mapping")
        rid = item.get("id")
        schedule = item.get("schedule")
        prompt = item.get("prompt")
        enabled = item.get("enabled", True)
        if not isinstance(rid, str) or not BOT_ID_PATTERN.fullmatch(rid.strip()):
            raise BotManifestError(f"routines[{i}].id must be a valid slug")
        rid = rid.strip()
        if rid in seen_ids:
            raise BotManifestError(f"duplicate routine id {rid!r}")
        seen_ids.add(rid)
        if not isinstance(schedule, str) or not schedule.strip():
            raise BotManifestError(f"routines[{i}].schedule must be a non-empty string")
        from prometheus.gateway.cron_service import validate_cron_expression

        if not validate_cron_expression(schedule.strip()):
            raise BotManifestError(
                f"routines[{i}].schedule must be a valid 5-field cron expression, got {schedule!r}"
            )
        if not isinstance(prompt, str) or not prompt.strip():
            raise BotManifestError(f"routines[{i}].prompt must be a non-empty string")
        if not isinstance(enabled, bool):
            raise BotManifestError(f"routines[{i}].enabled must be a boolean")
        raw_missed = item.get("missed_policy", DEFAULT_MISSED_POLICY)
        if raw_missed is None:
            missed_policy = DEFAULT_MISSED_POLICY
        elif isinstance(raw_missed, str) and raw_missed.strip().lower() in MISSED_POLICIES:
            missed_policy = raw_missed.strip().lower()
        else:
            raise BotManifestError(
                f"routines[{i}].missed_policy must be one of {sorted(MISSED_POLICIES)}, got {raw_missed!r}"
            )
        raw_window = item.get("missed_window_hours", DEFAULT_MISSED_WINDOW_HOURS)
        if raw_window is None:
            missed_window_hours = DEFAULT_MISSED_WINDOW_HOURS
        elif (
            isinstance(raw_window, int)
            and not isinstance(raw_window, bool)
            and 1 <= raw_window <= MAX_MISSED_WINDOW_HOURS
        ):
            missed_window_hours = raw_window
        else:
            raise BotManifestError(
                f"routines[{i}].missed_window_hours must be an integer between 1 and {MAX_MISSED_WINDOW_HOURS}, got {raw_window!r}"
            )
        out.append(
            BotRoutineSpec(
                id=rid,
                schedule=schedule.strip(),
                prompt=prompt.strip(),
                enabled=enabled,
                missed_policy=missed_policy,
                missed_window_hours=missed_window_hours,
            )
        )
    return tuple(out)


def _validate_watch_folder_path(
    raw_path: Any,
    *,
    bot_id: str,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Validate a local watch-folder path, refusing sensitive roots, denied paths, and symlinks."""
    from prometheus.config.paths import config_dir_path, data_dir_path
    from prometheus.config.shipped_defaults import resolve_denied_paths
    from prometheus.permissions.checker import _ALWAYS_DENIED_PATHS
    from prometheus.security.path_guard import (
        denied_entry_matches,
        denying_entry,
        file_identity,
        fold_component,
        volume_folds_case,
    )

    if not isinstance(raw_path, str) or not raw_path.strip():
        raise BotManifestError("watch_folders path must be a non-empty path string")
    text = raw_path.strip()
    if "\x00" in text:
        raise BotManifestError("watch_folders path may not contain NUL bytes")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        raise BotManifestError("watch_folders path must be an absolute path (or start with ~)")
    if candidate.is_symlink():
        raise BotManifestError(f"watch_folders path may not be a symlink: {candidate}")
    try:
        resolved = candidate.resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise BotManifestError(f"watch_folders path is invalid: {exc}") from exc

    def _same_path(a: Path, b: Path) -> bool:
        if a == b:
            return True
        # Compare inode identity when both exist (catches macOS /System/Volumes/Data firmlinks & APFS case-folding).
        id_a = file_identity(a)
        id_b = file_identity(b)
        if id_a is not None and id_b is not None and id_a == id_b:
            return True
        if volume_folds_case(b.parent if b.parent != b else b):
            if tuple(fold_component(p) for p in a.parts) == tuple(fold_component(p) for p in b.parts):
                return True
        # Also normalize macOS firmlink prefix (case-folded) when comparing non-existent paths.
        def _strip_firmlink(p: Path) -> tuple[str, ...]:
            if len(p.parts) >= 4 and tuple(fold_component(x) for x in p.parts[:4]) == (
                "/",
                "system",
                "volumes",
                "data",
            ):
                return p.parts[4:]
            return p.parts[1:]

        parts_a = _strip_firmlink(a)
        parts_b = _strip_firmlink(b)
        if volume_folds_case(b.parent if b.parent != b else b):
            return tuple(fold_component(p) for p in parts_a) == tuple(fold_component(p) for p in parts_b)
        return parts_a == parts_b

    home = Path.home().resolve()
    if resolved == Path(resolved.anchor) or _same_path(resolved, home):
        raise BotManifestError(f"watch_folders path may not be {resolved}")

    try:
        data_root = data_dir_path().expanduser().resolve()
    except (OSError, RuntimeError):
        data_root = None
    if data_root is not None and denying_entry(resolved, [str(data_root)]) is not None:
        raise BotManifestError(
            f"watch_folders path may not target Prometheus's shared data directory ({resolved})"
        )

    config_roots: list[Path] = [(home / ".prometheus").resolve()]
    try:
        cfg_root = config_dir_path().expanduser().resolve()
        if cfg_root not in config_roots:
            config_roots.append(cfg_root)
    except (OSError, RuntimeError):
        pass
    for state_root in config_roots:
        if denying_entry(resolved, [str(state_root)]) is not None:
            own_bot_dir = (state_root / "bots" / bot_id).resolve()
            under_own_bot = (
                denying_entry(resolved, [str(own_bot_dir)]) is not None
                and not _same_path(resolved, own_bot_dir)
            )
            if not under_own_bot:
                raise BotManifestError(
                    f"watch_folders under Prometheus state must reside inside the bot's own workspace ({own_bot_dir}/<subdir>)"
                )

    forbidden_entries = {str((home / rel).resolve()): rel for rel in _FORBIDDEN_WORKSPACE_SUBTREES}
    sensitive_hit = denying_entry(resolved, forbidden_entries)
    if sensitive_hit is not None:
        raise BotManifestError(f"watch_folders path may not reside in sensitive directory {sensitive_hit}")

    security_cfg: dict[str, Any] = {}
    if isinstance(config, Mapping):
        raw_sec = config.get("security")
        if isinstance(raw_sec, Mapping):
            security_cfg = dict(raw_sec)
    raw_entries = [*_ALWAYS_DENIED_PATHS, *resolve_denied_paths(security_cfg)]
    resolved_str = str(resolved)
    for raw in raw_entries:
        if denied_entry_matches(resolved_str, raw):
            raise BotManifestError(f"watch_folders path refused: {resolved} is under denied path {raw}")
    entries: dict[str, str] = {}
    for raw in raw_entries:
        entries.setdefault(str(Path(raw).expanduser()), raw)
    hit = denying_entry(resolved, entries)
    if hit is not None:
        raise BotManifestError(
            f"watch_folders path refused: {resolved} is under denied path {entries[hit]}"
        )
    return str(resolved)


def _parse_watch_folders(
    raw: Any,
    *,
    bot_id: str,
    exposure: ExposureMode,
    config: Mapping[str, Any] | None = None,
    lenient_watch_paths: bool = False,
) -> tuple[BotWatchFolderSpec, ...]:
    """Parse ``watch_folders``.

    Saving is always strict. With *lenient_watch_paths* (loading a saved manifest), a folder whose
    path check fails is kept with ``unavailable_reason`` set instead of refusing the whole bot.
    Every other field stays strict: those cannot change after the file was saved.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise BotManifestError("watch_folders must be a list")
    if not raw:
        return ()
    if exposure != "internal":
        raise BotManifestError("internet-facing bots cannot declare watch_folders")
    if len(raw) > MAX_BOT_WATCH_FOLDERS:
        raise BotManifestError(f"watch_folders may contain at most {MAX_BOT_WATCH_FOLDERS} entries")
    out: list[BotWatchFolderSpec] = []
    seen_ids: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise BotManifestError(f"watch_folders[{i}] must be a mapping")
        wid = item.get("id")
        if not isinstance(wid, str) or not BOT_ID_PATTERN.fullmatch(wid.strip()):
            raise BotManifestError(f"watch_folders[{i}].id must be a valid slug")
        wid = wid.strip()
        if wid in seen_ids:
            raise BotManifestError(f"duplicate watch_folders id {wid!r}")
        seen_ids.add(wid)
        unavailable_reason: str | None = None
        try:
            resolved_path = _validate_watch_folder_path(item.get("path"), bot_id=bot_id, config=config)
        except BotManifestError as exc:
            raw_path = item.get("path")
            if not lenient_watch_paths or not isinstance(raw_path, str) or not raw_path.strip():
                raise
            resolved_path = raw_path.strip()
            unavailable_reason = str(exc)
        raw_glob = item.get("glob", "*")
        if raw_glob is None or raw_glob == "":
            glob_clean = "*"
        elif isinstance(raw_glob, str):
            glob_clean = raw_glob.strip()
            if (
                not glob_clean
                or len(glob_clean) > 128
                or "/" in glob_clean
                or "\\" in glob_clean
                or ".." in glob_clean
                or any(ord(c) < 32 or ord(c) == 127 for c in glob_clean)
            ):
                raise BotManifestError(
                    f"watch_folders[{i}].glob must be a filename-only pattern without path separators"
                )
        else:
            raise BotManifestError(f"watch_folders[{i}].glob must be a string")
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise BotManifestError(f"watch_folders[{i}].prompt must be a non-empty string")
        if len(prompt.strip()) > 4000:
            raise BotManifestError(f"watch_folders[{i}].prompt exceeds 4000 characters")
        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise BotManifestError(f"watch_folders[{i}].enabled must be a boolean")
        raw_cd = item.get("cooldown_seconds", DEFAULT_WATCH_COOLDOWN_SECONDS)
        if raw_cd is None:
            cooldown = DEFAULT_WATCH_COOLDOWN_SECONDS
        elif (
            isinstance(raw_cd, int)
            and not isinstance(raw_cd, bool)
            and MIN_WATCH_COOLDOWN_SECONDS <= raw_cd <= MAX_WATCH_COOLDOWN_SECONDS
        ):
            cooldown = raw_cd
        else:
            raise BotManifestError(
                f"watch_folders[{i}].cooldown_seconds must be an integer between "
                f"{MIN_WATCH_COOLDOWN_SECONDS} and {MAX_WATCH_COOLDOWN_SECONDS}"
            )
        out.append(
            BotWatchFolderSpec(
                id=wid,
                path=resolved_path,
                prompt=prompt.strip(),
                glob=glob_clean,
                enabled=enabled,
                cooldown_seconds=cooldown,
                unavailable_reason=unavailable_reason,
            )
        )
    return tuple(out)


def _parse_triggers(raw: Any) -> tuple[BotTriggerSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise BotManifestError("triggers must be a list")
    if len(raw) > MAX_BOT_TRIGGERS:
        raise BotManifestError(f"triggers may contain at most {MAX_BOT_TRIGGERS} entries")
    out: list[BotTriggerSpec] = []
    seen_ids: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise BotManifestError(f"triggers[{i}] must be a mapping")
        kind_raw = item.get("kind")
        if kind_raw not in ("webhook", "channel"):
            raise BotManifestError(f"triggers[{i}].kind must be 'webhook' or 'channel'")
        allowed_keys = _WEBHOOK_TRIGGER_KEYS if kind_raw == "webhook" else _CHANNEL_TRIGGER_KEYS
        unknown = set(item.keys()) - allowed_keys
        if unknown:
            raise BotManifestError(
                f"triggers[{i}] has unknown/disallowed key(s) for kind={kind_raw!r}: "
                f"{', '.join(sorted(str(k) for k in unknown))}"
            )
        tid = item.get("id")
        if not isinstance(tid, str) or not _TRIGGER_ID_RE.fullmatch(tid.strip()):
            raise BotManifestError(
                f"triggers[{i}].id must be a lowercase slug of letters, digits, hyphens, or underscores"
            )
        tid = tid.strip()
        if tid in seen_ids:
            raise BotManifestError(f"duplicate trigger id {tid!r}")
        seen_ids.add(tid)

        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise BotManifestError(f"triggers[{i}].enabled must be a boolean")

        prompt_template = item.get("prompt_template")
        if not isinstance(prompt_template, str) or not prompt_template.strip():
            raise BotManifestError(f"triggers[{i}].prompt_template must be a non-empty string")
        prompt_clean = prompt_template.strip()
        if len(prompt_clean) > MAX_TRIGGER_PROMPT_CHARS:
            raise BotManifestError(
                f"triggers[{i}].prompt_template must be at most {MAX_TRIGGER_PROMPT_CHARS} characters"
            )

        rpm = item.get("rate_limit_per_minute", 10)
        if isinstance(rpm, bool) or not isinstance(rpm, int) or rpm < MIN_TRIGGER_RATE_LIMIT or rpm > MAX_TRIGGER_RATE_LIMIT:
            raise BotManifestError(
                f"triggers[{i}].rate_limit_per_minute must be an integer between "
                f"{MIN_TRIGGER_RATE_LIMIT} and {MAX_TRIGGER_RATE_LIMIT}"
            )

        if kind_raw == "webhook":
            secret_env = item.get("secret_env")
            if not isinstance(secret_env, str) or not _SECRET_ENV_RE.fullmatch(secret_env.strip()):
                raise BotManifestError(
                    f"triggers[{i}].secret_env must be an uppercase environment variable name "
                    "(e.g. GITHUB_WEBHOOK_SECRET) — inline raw secrets are refused"
                )
            secret_env_clean = secret_env.strip()
            if secret_env_clean in _FORBIDDEN_WEBHOOK_SECRET_ENVS:
                raise BotManifestError(
                    f"triggers[{i}].secret_env may not reuse core/provider credential {secret_env_clean!r}; "
                    "use a dedicated webhook signing secret env var"
                )
            sig_header = item.get("signature_header", "X-Prometheus-Signature-256")
            if not isinstance(sig_header, str) or not _SIGNATURE_HEADER_RE.fullmatch(sig_header.strip()):
                raise BotManifestError(
                    f"triggers[{i}].signature_header must be a valid HTTP header name"
                )
            sig_header_clean = sig_header.strip()
            if sig_header_clean.lower() in _FORBIDDEN_SIGNATURE_HEADERS:
                raise BotManifestError(
                    f"triggers[{i}].signature_header may not use reserved header {sig_header_clean!r}"
                )
            replay_window = item.get("replay_window_seconds", 300)
            if (
                isinstance(replay_window, bool)
                or not isinstance(replay_window, int)
                or replay_window < MIN_TRIGGER_REPLAY_WINDOW
                or replay_window > MAX_TRIGGER_REPLAY_WINDOW
            ):
                raise BotManifestError(
                    f"triggers[{i}].replay_window_seconds must be an integer between "
                    f"{MIN_TRIGGER_REPLAY_WINDOW} and {MAX_TRIGGER_REPLAY_WINDOW}"
                )
            require_ts = item.get("require_timestamp", False)
            if not isinstance(require_ts, bool):
                raise BotManifestError(f"triggers[{i}].require_timestamp must be a boolean")
            raw_events = item.get("allowed_events")
            events_out: list[str] = []
            if raw_events is not None:
                if not isinstance(raw_events, list):
                    raise BotManifestError(f"triggers[{i}].allowed_events must be a list of strings")
                if len(raw_events) > MAX_TRIGGER_EVENTS:
                    raise BotManifestError(
                        f"triggers[{i}].allowed_events may contain at most {MAX_TRIGGER_EVENTS} entries"
                    )
                seen_ev: set[str] = set()
                for j, ev in enumerate(raw_events):
                    if not isinstance(ev, str) or not _EVENT_NAME_RE.fullmatch(ev.strip()):
                        raise BotManifestError(
                            f"triggers[{i}].allowed_events[{j}] must be a valid event name"
                        )
                    ev_clean = ev.strip()
                    if ev_clean not in seen_ev:
                        seen_ev.add(ev_clean)
                        events_out.append(ev_clean)
            out.append(
                BotTriggerSpec(
                    id=tid,
                    kind="webhook",
                    prompt_template=prompt_clean,
                    enabled=enabled,
                    secret_env=secret_env_clean,
                    signature_header=sig_header_clean,
                    replay_window_seconds=replay_window,
                    require_timestamp=require_ts,
                    allowed_events=tuple(events_out),
                    rate_limit_per_minute=rpm,
                )
            )
        else:
            platform = item.get("platform")
            if not isinstance(platform, str) or platform.strip().lower() not in _TRIGGER_PLATFORMS:
                raise BotManifestError(
                    f"triggers[{i}].platform must be one of {sorted(_TRIGGER_PLATFORMS)}"
                )
            platform_clean: TriggerPlatform = platform.strip().lower()  # type: ignore[assignment]
            channel_id = item.get("channel_id")
            if (
                not isinstance(channel_id, str)
                or not channel_id.strip()
                or len(channel_id.strip()) > 128
                or any(ord(ch) <= 32 for ch in channel_id.strip())
            ):
                raise BotManifestError(
                    f"triggers[{i}].channel_id must be a non-empty identifier without whitespace"
                )
            channel_clean = channel_id.strip()
            mention_only = item.get("mention_only", True)
            if not isinstance(mention_only, bool):
                raise BotManifestError(f"triggers[{i}].mention_only must be a boolean")
            raw_prefix = item.get("prefix")
            prefix_clean: str | None = None
            if raw_prefix is not None:
                if not isinstance(raw_prefix, str):
                    raise BotManifestError(f"triggers[{i}].prefix must be a string")
                p = raw_prefix.strip()
                if p:
                    if len(p) > 32 or any(ord(ch) < 32 for ch in p):
                        raise BotManifestError(
                            f"triggers[{i}].prefix must be at most 32 printable characters"
                        )
                    prefix_clean = p
            raw_senders = item.get("sender_allowlist")
            senders_out: list[str] = []
            if raw_senders is not None:
                if not isinstance(raw_senders, list):
                    raise BotManifestError(f"triggers[{i}].sender_allowlist must be a list of strings")
                if len(raw_senders) > MAX_TRIGGER_SENDERS:
                    raise BotManifestError(
                        f"triggers[{i}].sender_allowlist may contain at most {MAX_TRIGGER_SENDERS} entries"
                    )
                seen_s: set[str] = set()
                for j, s_item in enumerate(raw_senders):
                    if (
                        not isinstance(s_item, str)
                        or not s_item.strip()
                        or len(s_item.strip()) > 64
                        or any(ord(ch) < 32 for ch in s_item.strip())
                    ):
                        raise BotManifestError(
                            f"triggers[{i}].sender_allowlist[{j}] must be a non-empty sender identifier"
                        )
                    s_clean = s_item.strip()
                    if s_clean not in seen_s:
                        seen_s.add(s_clean)
                        senders_out.append(s_clean)
            out.append(
                BotTriggerSpec(
                    id=tid,
                    kind="channel",
                    prompt_template=prompt_clean,
                    enabled=enabled,
                    platform=platform_clean,
                    channel_id=channel_clean,
                    sender_allowlist=tuple(senders_out),
                    mention_only=mention_only,
                    prefix=prefix_clean,
                    rate_limit_per_minute=rpm,
                )
            )
    return tuple(out)


def _parse_delegates_to(
    raw: Any,
    *,
    self_bot_id: str,
    exposure: ExposureMode,
) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise BotManifestError("delegates_to must be a list of bot IDs")
    out: list[str] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, str) or not BOT_ID_PATTERN.fullmatch(item.strip()):
            raise BotManifestError(
                f"delegates_to[{i}] must be a valid lowercase bot id slug"
            )
        clean = item.strip()
        if clean == self_bot_id:
            raise BotManifestError(f"delegates_to may not include this bot itself ({self_bot_id!r})")
        if clean not in seen:
            seen.add(clean)
            out.append(clean)
    if len(out) > MAX_BOT_DELEGATES:
        raise BotManifestError(f"delegates_to may contain at most {MAX_BOT_DELEGATES} target bots")
    if out and exposure == "internet-facing":
        raise BotManifestError(
            "internet-facing bots may not declare delegates_to "
            "(bot-to-bot handoffs are restricted to internal bots)"
        )
    return tuple(out)


def _parse_notify(raw: Any) -> NotifyMode:
    """``news`` or ``none`` (the default). YAML reads a bare ``off`` or ``no`` as false, so false is ``none`` too; true
    is refused, because it does not say what to send."""
    if raw is None or raw is False:
        return "none"
    clean = raw.strip() if isinstance(raw, str) else raw
    if clean == "news":
        return "news"
    if clean in ("none", "off"):
        return "none"
    raise BotManifestError(f"notify must be one of ['news', 'none'], got {raw!r}")


def _parse_group(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise BotManifestError("group must be a string")
    clean = raw.strip()
    if not clean:
        return None
    if len(clean) > 64:
        raise BotManifestError("group must be at most 64 characters")
    return clean


def _parse_tags(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise BotManifestError("tags must be a list of strings")
    out: list[str] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise BotManifestError(f"tags[{i}] must be a non-empty string")
        clean = item.strip()
        if len(clean) > 48:
            raise BotManifestError(f"tags[{i}] must be at most 48 characters")
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            out.append(clean)
    if len(out) > 20:
        raise BotManifestError("tags may contain at most 20 entries")
    return tuple(out)


def _parse_skills(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise BotManifestError("skills must be a list of skill names")
    if len(raw) > _MAX_BOT_SKILLS:
        raise BotManifestError(f"skills may contain at most {_MAX_BOT_SKILLS} entries")
    out: list[str] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise BotManifestError(f"skills[{i}] must be a non-empty string")
        clean = item.strip()
        if (
            ".." in clean
            or "/" in clean
            or "\\" in clean
            or any(ord(ch) < 32 for ch in clean)
            or not _BOT_SKILL_NAME_RE.fullmatch(clean)
        ):
            raise BotManifestError(
                f"skills[{i}] must be a valid skill name (letters, digits, '.', '_', '-', spaces; no paths): {item!r}"
            )
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            out.append(clean)
    if len(out) > _MAX_BOT_SKILLS:
        raise BotManifestError(f"skills may contain at most {_MAX_BOT_SKILLS} entries")
    return tuple(out)


_KNOWN_BROWSER_KEYS: frozenset[str] = frozenset({"enabled", "persistent", "allowed_domains"})


def _parse_browser(raw: Any, *, exposure: ExposureMode) -> BotBrowserSpec:
    if raw is None:
        return BotBrowserSpec()
    if not isinstance(raw, Mapping):
        raise BotManifestError("browser must be a mapping")
    unknown = set(raw.keys()) - _KNOWN_BROWSER_KEYS
    if unknown:
        raise BotManifestError(
            f"unknown key(s) in browser config: {', '.join(sorted(str(k) for k in unknown))}"
        )
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise BotManifestError("browser.enabled must be a boolean")
    persistent = raw.get("persistent", False)
    if not isinstance(persistent, bool):
        raise BotManifestError("browser.persistent must be a boolean")
    if persistent and not enabled:
        raise BotManifestError("browser.persistent requires browser.enabled: true")
    if enabled and exposure == "internet-facing":
        raise BotManifestError(
            "internet-facing bots may not enable browser automation or persistent browser profiles"
        )

    from prometheus.engine.tool_context import (
        MAX_BOT_BROWSER_DOMAINS,
        normalize_browser_domain,
    )

    raw_domains = raw.get("allowed_domains")
    domains_out: list[str] = []
    seen: set[str] = set()
    if raw_domains is not None:
        if not isinstance(raw_domains, (list, tuple)):
            raise BotManifestError("browser.allowed_domains must be a list of domain names")
        if len(raw_domains) > MAX_BOT_BROWSER_DOMAINS:
            raise BotManifestError(
                f"browser.allowed_domains may contain at most {MAX_BOT_BROWSER_DOMAINS} entries"
            )
        for i, item in enumerate(raw_domains):
            norm = normalize_browser_domain(item) if isinstance(item, str) else None
            if norm is None:
                raise BotManifestError(
                    f"browser.allowed_domains[{i}] must be a valid public domain or '*.domain.tld' "
                    f"(no schemes, paths, IPs, localhost, or private suffixes): {item!r}"
                )
            if norm not in seen:
                seen.add(norm)
                domains_out.append(norm)

    if enabled and not domains_out:
        raise BotManifestError(
            "browser.allowed_domains must be a non-empty list of public domains when browser.enabled is true"
        )
    return BotBrowserSpec(
        enabled=enabled,
        persistent=persistent,
        allowed_domains=tuple(domains_out),
    )


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError, RuntimeError):
        return False


def looks_like_soul_path(soul: str) -> bool:
    """True when *soul* looks like a filesystem path rather than inline persona prose."""
    text = soul.strip()
    if not text or "\n" in text:
        return False
    if text.startswith(("/", "~", "./", "../")):
        return True
    lower = text.lower()
    if lower.endswith((".md", ".txt", ".prompt")):
        return True
    # Single-token relative path like "prompts/soul" (prose like "CI/CD assistant" has spaces).
    if ("/" in text or "\\" in text) and not any(ch.isspace() for ch in text):
        return True
    return False


def resolve_bot_soul(manifest: BotManifest, *, bot_root: Path | None = None) -> str:
    """Resolve a bot's soul text safely.

    If ``manifest.soul`` references a file path, it MUST resolve strictly inside
    the bot's own folder (``bot_root`` or ``manifest.source_path.parent``) and
    STRICTLY OUTSIDE ``manifest.workspace`` (so a bot can never rewrite its own
    persona instructions), with no traversal and no symlinks resolving outside.
    Otherwise, inline persona text is returned directly.
    """
    raw = manifest.soul.strip()
    if not looks_like_soul_path(raw):
        return raw

    if "\x00" in raw or ".." in Path(raw).parts:
        raise BotManifestError(f"bot {manifest.id!r} soul path contains forbidden traversal: {raw!r}")

    effective_root: Path | None = None
    if bot_root is not None:
        effective_root = bot_root.expanduser().resolve()
    elif manifest.source_path is not None:
        src_parent = manifest.source_path.expanduser().resolve().parent
        if manifest.source_path.name in ("bot.yaml", "bot.yml"):
            effective_root = src_parent
        else:
            effective_root = (src_parent / manifest.id).resolve()

    if effective_root is None:
        raise BotManifestError(
            f"bot {manifest.id!r} soul path {raw!r} cannot be resolved without a confined bot folder"
        )

    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = effective_root / candidate

    _assert_no_symlink_in_subpath(candidate, effective_root, "soul")

    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise BotManifestError(f"bot {manifest.id!r} soul file not found: {raw!r}") from exc

    if not _is_within(resolved, effective_root):
        raise BotManifestError(
            f"bot {manifest.id!r} soul path {raw!r} resolves outside the bot's own folder"
        )
    if _is_within(resolved, manifest.workspace):
        raise BotManifestError(
            f"bot {manifest.id!r} soul path {raw!r} may not reside inside the bot's writable workspace"
        )
    if resolved.name in ("bot.yaml", "bot.yml"):
        raise BotManifestError(f"bot {manifest.id!r} soul path {raw!r} may not target a bot manifest")
    if not resolved.is_file():
        raise BotManifestError(f"bot {manifest.id!r} soul path {raw!r} is not a regular file")
    try:
        text = resolved.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise BotManifestError(f"could not read soul file {raw!r}: {exc}") from exc
    if not text:
        raise BotManifestError(f"bot {manifest.id!r} soul file {raw!r} is empty")
    return text


def serialize_manifest_yaml(manifest: BotManifest) -> str:
    """Serialize a validated :class:`BotManifest` to canonical YAML."""
    model_dict: dict[str, Any] = {"backend": manifest.model.backend}
    if manifest.model.plan:
        model_dict["plan"] = manifest.model.plan
    if manifest.model.model:
        model_dict["model"] = manifest.model.model
    if manifest.model.base_url:
        model_dict["base_url"] = manifest.model.base_url

    doc: dict[str, Any] = {
        "id": manifest.id,
        "name": manifest.name,
        "soul": manifest.soul,
        "profile": manifest.profile,
        "workspace": str(manifest.workspace),
        "deployment": manifest.deployment,
        "exposure": manifest.exposure,
        "memory": manifest.memory,
        **({"approval_mode": manifest.approval_mode} if manifest.approval_mode != "fail" else {}),
        # Written only when on: an older Prometheus refuses a manifest with a key it does not know.
        **({"notify": manifest.notify} if manifest.notify != "none" else {}),
        "enabled": manifest.enabled,
        "model": model_dict,
        "limits": {
            "spend_daily_usd": manifest.limits.spend_daily_usd,
            "max_turns_per_run": manifest.limits.max_turns_per_run,
        },
    }
    if manifest.group:
        doc["group"] = manifest.group
    if manifest.tags:
        doc["tags"] = list(manifest.tags)
    if manifest.allowed_tools:
        doc["allowed_tools"] = list(manifest.allowed_tools)
    if manifest.mcp_tools:
        doc["mcp_tools"] = list(manifest.mcp_tools)
    if manifest.skills:
        doc["skills"] = list(manifest.skills)
    if manifest.browser.enabled:
        doc["browser"] = {
            "enabled": True,
            "persistent": bool(manifest.browser.persistent),
            "allowed_domains": list(manifest.browser.allowed_domains),
        }
    if (
        manifest.extra_critical.tools
        or manifest.extra_critical.commands
        or manifest.extra_critical.paths
    ):
        ec: dict[str, list[str]] = {}
        if manifest.extra_critical.tools:
            ec["tools"] = list(manifest.extra_critical.tools)
        if manifest.extra_critical.commands:
            ec["commands"] = list(manifest.extra_critical.commands)
        if manifest.extra_critical.paths:
            ec["paths"] = list(manifest.extra_critical.paths)
        doc["extra_critical"] = ec
    if manifest.routines:
        doc["routines"] = [
            {
                "id": r.id,
                "schedule": r.schedule,
                "prompt": r.prompt,
                "enabled": r.enabled,
                **(
                    {
                        "missed_policy": r.missed_policy,
                        "missed_window_hours": r.missed_window_hours,
                    }
                    # Anything but the default is written out, so an owner's "skip" is explicit in
                    # the YAML and never changes if the default does.
                    if r.missed_policy != DEFAULT_MISSED_POLICY
                    or r.missed_window_hours != DEFAULT_MISSED_WINDOW_HOURS
                    else {}
                ),
            }
            for r in manifest.routines
        ]
    if manifest.watch_folders:
        doc["watch_folders"] = [
            {
                "id": w.id,
                "path": w.path,
                "glob": w.glob,
                "prompt": w.prompt,
                "enabled": w.enabled,
                "cooldown_seconds": w.cooldown_seconds,
            }
            for w in manifest.watch_folders
        ]
    if manifest.triggers:
        doc["triggers"] = [t.to_dict() for t in manifest.triggers]
    if manifest.delegates_to:
        doc["delegates_to"] = list(manifest.delegates_to)
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def parse_bot_manifest(
    data: Mapping[str, Any],
    *,
    source_path: Path | None = None,
    bots_dir: Path | None = None,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    enforce_unattended_plan: bool = True,
    lenient_watch_paths: bool = False,
) -> BotManifest:
    """Validate a raw manifest mapping and return a frozen :class:`BotManifest`.

    *lenient_watch_paths* is for loading a saved manifest only (never for saving): a watch folder
    whose path has become invalid is kept but marked unavailable, so it costs that trigger only.
    """
    if not isinstance(data, Mapping):
        raise BotManifestError("bot manifest must be a YAML mapping")

    # B-4: reject any attempt to weaken critical action rules at the top level.
    bad_top = _FORBIDDEN_CRITICAL_RELAXATION_KEYS.intersection(data.keys())
    if bad_top:
        raise BotManifestError(
            "bot manifests may only add critical actions via extra_critical, never remove them "
            f"(forbidden key(s): {', '.join(sorted(bad_top))})"
        )

    # Reject unknown top-level keys so unvalidated fields can never bypass schema or widening checks.
    unknown_top = set(data.keys()) - KNOWN_MANIFEST_KEYS
    if unknown_top:
        raise BotManifestError(
            f"unknown key(s) in bot manifest: {', '.join(sorted(str(k) for k in unknown_top))}"
        )

    bot_id = data.get("id")
    if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id.strip()):
        raise BotManifestError(
            "id must be a lowercase slug of letters, digits, hyphens, or underscores"
        )
    bot_id = bot_id.strip()

    # Bind manifest path (folder name or flat file stem) strictly to manifest.id so a planted
    # manifest can never hijack another bot's id, remembered grants, or spend ledger.
    if source_path is not None:
        if source_path.is_symlink():
            raise BotManifestError(f"bot manifest path may not be a symlink: {source_path}")
        if source_path.name in ("bot.yaml", "bot.yml"):
            if source_path.parent.name != bot_id:
                raise BotManifestError(
                    f"bot folder name {source_path.parent.name!r} must match manifest id {bot_id!r}"
                )
        elif source_path.suffix in (".yaml", ".yml"):
            if source_path.stem != bot_id:
                raise BotManifestError(
                    f"bot manifest filename {source_path.name!r} must match manifest id {bot_id!r}"
                )

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise BotManifestError("name must be a non-empty string")

    soul = data.get("soul")
    if not isinstance(soul, str) or not soul.strip():
        raise BotManifestError("soul must be a non-empty path or persona prompt")

    profile = data.get("profile", "minimal")
    if not isinstance(profile, str) or not profile.strip():
        raise BotManifestError("profile must be a non-empty string")
    profile_clean = profile.strip()

    memory_raw = str(data.get("memory", "isolated")).strip()
    if memory_raw not in _VALID_MEMORY_MODES:
        raise BotManifestError(
            f"memory must be one of {sorted(_VALID_MEMORY_MODES)}, got {memory_raw!r}"
        )
    memory: MemoryMode = "isolated" if memory_raw == "isolated" else "read_main"

    exposure_raw = str(data.get("exposure", "internal")).strip()
    if exposure_raw not in _VALID_EXPOSURE_MODES:
        raise BotManifestError(
            f"exposure must be one of {sorted(_VALID_EXPOSURE_MODES)}, got {exposure_raw!r}"
        )
    exposure: ExposureMode = "internal" if exposure_raw == "internal" else "internet-facing"

    allowed_tools = _string_tuple(data.get("allowed_tools"), "allowed_tools")
    mcp_tools = _parse_mcp_tools(data.get("mcp_tools"))
    skills = _parse_skills(data.get("skills"))
    browser = _parse_browser(data.get("browser"), exposure=exposure)

    # B-3 + Review #2 #5: internet-facing bots MUST use isolated memory, a restricted profile
    # (never full or owner profiles), and a non-empty explicit allowed_tools allowlist drawn
    # strictly from INTERNET_FACING_SAFE_TOOLS (and never MCP connector tools).
    if exposure == "internet-facing":
        if mcp_tools:
            raise BotManifestError(
                "internet-facing bots may not declare mcp_tools "
                "(MCP connector tools are restricted to internal bots)"
            )
        if memory != "isolated":
            raise BotManifestError(
                "internet-facing bots must use memory: isolated "
                "(main memory read access is refused for internet-facing exposure)"
            )
        if profile_clean not in INTERNET_FACING_ALLOWED_PROFILES:
            raise BotManifestError(
                f"internet-facing bots require a restricted profile "
                f"({', '.join(sorted(INTERNET_FACING_ALLOWED_PROFILES))}), got {profile_clean!r}"
            )
        if not allowed_tools:
            raise BotManifestError(
                "internet-facing bots must declare an explicit non-empty allowed_tools allowlist "
                f"from {sorted(INTERNET_FACING_SAFE_TOOLS)}"
            )
        disallowed = sorted(set(allowed_tools) - INTERNET_FACING_SAFE_TOOLS)
        if disallowed:
            raise BotManifestError(
                f"internet-facing bots may not allow privileged/owner tool(s): {', '.join(disallowed)}"
            )

    deployment_raw = str(data.get("deployment", "light")).strip()
    if deployment_raw not in _VALID_DEPLOYMENT_MODES:
        raise BotManifestError(
            f"deployment must be one of {sorted(_VALID_DEPLOYMENT_MODES)}, got {deployment_raw!r}"
        )
    deployment: DeploymentMode = "light" if deployment_raw == "light" else "heavy"

    approval_mode_raw = str(data.get("approval_mode", "fail")).strip()
    if approval_mode_raw not in _VALID_APPROVAL_MODES:
        raise BotManifestError(
            f"approval_mode must be one of {sorted(_VALID_APPROVAL_MODES)}, got {approval_mode_raw!r}"
        )
    approval_mode: ApprovalMode = "ask" if approval_mode_raw == "ask" else "fail"
    if exposure == "internet-facing" and approval_mode != "fail":
        raise BotManifestError(
            "internet-facing bots must use approval_mode: fail "
            "(unattended approval prompts are restricted to internal bots)"
        )

    notify = _parse_notify(data.get("notify"))

    model = _parse_model(data.get("model"))
    if enforce_unattended_plan:
        check_unattended_plan_eligibility(model, config=config, env=env)

    workspace = _validate_workspace(
        data.get("workspace"),
        bot_id=bot_id,
        config=config,
        source_path=source_path,
        bots_dir=bots_dir,
    )

    # Enforce soul-path confinement at load time too (matching CRUD: never inside workspace,
    # never escaping the bot's own folder, no traversal/symlinks).
    soul_clean = soul.strip()
    if looks_like_soul_path(soul_clean):
        if "\x00" in soul_clean or ".." in Path(soul_clean).parts:
            raise BotManifestError(f"soul path contains forbidden traversal: {soul_clean!r}")
        soul_root: Path | None = None
        if bots_dir is not None:
            soul_root = (bots_dir.expanduser().resolve() / bot_id).resolve()
        elif source_path is not None:
            sp_parent = source_path.expanduser().resolve().parent
            soul_root = sp_parent if source_path.name in ("bot.yaml", "bot.yml") else (sp_parent / bot_id).resolve()
        soul_cand = Path(soul_clean).expanduser()
        if not soul_cand.is_absolute():
            if soul_root is None:
                # Without a folder root, check relative to workspace so "workspace/SOUL.md" is still caught.
                soul_cand = workspace.parent / soul_cand
            else:
                soul_cand = soul_root / soul_cand
        if soul_root is not None:
            _assert_no_symlink_in_subpath(soul_cand, soul_root, "soul")
        try:
            resolved_soul = soul_cand.resolve()
        except (OSError, RuntimeError) as exc:
            raise BotManifestError(f"soul path is invalid: {exc}") from exc
        if _is_within(resolved_soul, workspace):
            raise BotManifestError("soul file may not reside inside the bot's writable workspace")
        if soul_root is not None and not _is_within(resolved_soul, soul_root):
            raise BotManifestError(
                f"soul path {soul_clean!r} must resolve inside the bot's own folder ({soul_root})"
            )
        if resolved_soul.name in ("bot.yaml", "bot.yml"):
            raise BotManifestError("soul may not point at the bot manifest file")

    limits = _parse_limits(data.get("limits"))
    extra_critical = _parse_extra_critical(data.get("extra_critical"))
    routines = _parse_routines(data.get("routines"))
    watch_folders = _parse_watch_folders(
        data.get("watch_folders"),
        bot_id=bot_id,
        exposure=exposure,
        config=config,
        lenient_watch_paths=lenient_watch_paths,
    )
    triggers = _parse_triggers(data.get("triggers"))
    delegates_to = _parse_delegates_to(
        data.get("delegates_to"),
        self_bot_id=bot_id,
        exposure=exposure,
    )

    enabled = data.get("enabled", True)
    if not isinstance(enabled, bool):
        raise BotManifestError("enabled must be a boolean")

    group = _parse_group(data.get("group"))
    tags = _parse_tags(data.get("tags"))

    return BotManifest(
        id=bot_id,
        name=name.strip(),
        soul=soul_clean,
        profile=profile_clean,
        model=model,
        workspace=workspace,
        memory=memory,
        exposure=exposure,
        deployment=deployment,
        approval_mode=approval_mode,
        notify=notify,
        allowed_tools=allowed_tools,
        mcp_tools=mcp_tools,
        skills=skills,
        browser=browser,
        routines=routines,
        watch_folders=watch_folders,
        triggers=triggers,
        delegates_to=delegates_to,
        limits=limits,
        extra_critical=extra_critical,
        enabled=enabled,
        group=group,
        tags=tags,
        source_path=source_path,
    )


def load_bot_manifest(
    path: str | Path,
    *,
    bots_dir: Path | None = None,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    enforce_unattended_plan: bool = True,
    lenient_watch_paths: bool = False,
) -> BotManifest:
    """Load and validate a Bot YAML manifest from *path*."""
    manifest_path = Path(path).expanduser()
    if manifest_path.is_symlink():
        raise BotManifestError(f"bot manifest {manifest_path} may not be a symlink")
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BotManifestError(f"could not read bot manifest {manifest_path}: {exc}") from exc
    try:
        loaded = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise BotManifestError(f"invalid YAML in {manifest_path}: {exc}") from exc
    if not isinstance(loaded, Mapping):
        raise BotManifestError(f"bot manifest {manifest_path} must contain a YAML mapping")
    return parse_bot_manifest(
        loaded,
        source_path=manifest_path,
        bots_dir=bots_dir,
        config=config,
        env=env,
        enforce_unattended_plan=enforce_unattended_plan,
        lenient_watch_paths=lenient_watch_paths,
    )
