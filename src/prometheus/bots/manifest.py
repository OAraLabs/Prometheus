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
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml

from prometheus.memory.session_kind import BOT_ID_PATTERN, bot_session_id
from prometheus.permissions.critical import CriticalRules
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

MemoryMode = Literal["isolated", "read_main"]
ExposureMode = Literal["internal", "internet-facing"]
DeploymentMode = Literal["light", "heavy"]

_VALID_MEMORY_MODES = frozenset({"isolated", "read_main"})
_VALID_EXPOSURE_MODES = frozenset({"internal", "internet-facing"})
_VALID_DEPLOYMENT_MODES = frozenset({"light", "heavy"})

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

#: Sensitive directories a bot workspace may never equal or reside under.
_FORBIDDEN_WORKSPACE_SUBTREES = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".config/prometheus",
)


class BotManifestError(ValueError):
    """Raised when a bot manifest violates schema or security invariants."""


class BotPlanNotAllowedError(BotManifestError):
    """Raised when a bot attempts to use an interactive-only model plan (B-5)."""


@dataclass(frozen=True)
class BotModelSpec:
    """Declared model backend and plan for a bot."""

    backend: str
    plan: str | None = None
    model: str | None = None
    base_url: str | None = None


@dataclass(frozen=True)
class BotRoutineSpec:
    """One scheduled routine belonging to a bot."""

    id: str
    schedule: str
    prompt: str
    enabled: bool = True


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
    allowed_tools: tuple[str, ...] = ()
    routines: tuple[BotRoutineSpec, ...] = ()
    limits: BotLimits = field(default_factory=BotLimits)
    extra_critical: BotExtraCritical = field(default_factory=BotExtraCritical)
    enabled: bool = True
    group: str | None = None
    tags: tuple[str, ...] = ()
    source_path: Path | None = None

    def session_id(self, suffix: str = "main") -> str:
        """Canonical session id ``bot:<id>:<suffix>``."""
        return bot_session_id(self.id, suffix)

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


def assert_provider_unattended_eligible(provider_obj: object | None) -> None:
    """Refuse live provider objects whose endpoint matches an interactive-only plan (B-5)."""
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


def _validate_workspace(
    raw_workspace: Any,
    *,
    config: Mapping[str, Any] | None = None,
    source_path: Path | None = None,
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
            under_bots = (
                denying_entry(resolved, [str(bots_subdir)]) is not None
                and not _same_path(resolved, bots_subdir)
            )
            if not under_bots:
                raise BotManifestError(
                    f"workspace may not target Prometheus's shared state directory ({resolved})"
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
        out.append(
            BotRoutineSpec(
                id=rid,
                schedule=schedule.strip(),
                prompt=prompt.strip(),
                enabled=enabled,
            )
        )
    return tuple(out)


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
    the bot's own folder (``bot_root`` or ``manifest.workspace``) with no
    traversal and no symlinks resolving outside. Otherwise, inline persona text
    is returned directly.
    """
    raw = manifest.soul.strip()
    allowed_roots: list[Path] = []
    if bot_root is not None:
        allowed_roots.append(bot_root)
    elif manifest.source_path is not None and manifest.source_path.name in ("bot.yaml", "bot.yml"):
        allowed_roots.append(manifest.source_path.parent)
    allowed_roots.append(manifest.workspace)

    if not looks_like_soul_path(raw):
        return raw

    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        base = allowed_roots[0]
        candidate = base / candidate

    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise BotManifestError(f"bot {manifest.id!r} soul file not found: {raw!r}") from exc

    if not any(_is_within(resolved, root) for root in allowed_roots):
        raise BotManifestError(
            f"bot {manifest.id!r} soul path {raw!r} resolves outside the bot's own folder"
        )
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
            }
            for r in manifest.routines
        ]
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def parse_bot_manifest(
    data: Mapping[str, Any],
    *,
    source_path: Path | None = None,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    enforce_unattended_plan: bool = True,
) -> BotManifest:
    """Validate a raw manifest mapping and return a frozen :class:`BotManifest`."""
    if not isinstance(data, Mapping):
        raise BotManifestError("bot manifest must be a YAML mapping")

    # B-4: reject any attempt to weaken critical action rules at the top level.
    bad_top = _FORBIDDEN_CRITICAL_RELAXATION_KEYS.intersection(data.keys())
    if bad_top:
        raise BotManifestError(
            "bot manifests may only add critical actions via extra_critical, never remove them "
            f"(forbidden key(s): {', '.join(sorted(bad_top))})"
        )

    bot_id = data.get("id")
    if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id.strip()):
        raise BotManifestError(
            "id must be a lowercase slug of letters, digits, hyphens, or underscores"
        )
    bot_id = bot_id.strip()

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise BotManifestError("name must be a non-empty string")

    soul = data.get("soul")
    if not isinstance(soul, str) or not soul.strip():
        raise BotManifestError("soul must be a non-empty path or persona prompt")

    profile = data.get("profile", "minimal")
    if not isinstance(profile, str) or not profile.strip():
        raise BotManifestError("profile must be a non-empty string")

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

    # B-3: internet-facing bots MUST use completely isolated memory.
    if exposure == "internet-facing" and memory != "isolated":
        raise BotManifestError(
            "internet-facing bots must use memory: isolated "
            "(main memory read access is refused for internet-facing exposure)"
        )

    deployment_raw = str(data.get("deployment", "light")).strip()
    if deployment_raw not in _VALID_DEPLOYMENT_MODES:
        raise BotManifestError(
            f"deployment must be one of {sorted(_VALID_DEPLOYMENT_MODES)}, got {deployment_raw!r}"
        )
    deployment: DeploymentMode = "light" if deployment_raw == "light" else "heavy"

    model = _parse_model(data.get("model"))
    if enforce_unattended_plan:
        check_unattended_plan_eligibility(model, config=config, env=env)

    workspace = _validate_workspace(data.get("workspace"), config=config, source_path=source_path)
    limits = _parse_limits(data.get("limits"))
    extra_critical = _parse_extra_critical(data.get("extra_critical"))
    routines = _parse_routines(data.get("routines"))
    allowed_tools = _string_tuple(data.get("allowed_tools"), "allowed_tools")

    enabled = data.get("enabled", True)
    if not isinstance(enabled, bool):
        raise BotManifestError("enabled must be a boolean")

    group = _parse_group(data.get("group"))
    tags = _parse_tags(data.get("tags"))

    return BotManifest(
        id=bot_id,
        name=name.strip(),
        soul=soul.strip(),
        profile=profile.strip(),
        model=model,
        workspace=workspace,
        memory=memory,
        exposure=exposure,
        deployment=deployment,
        allowed_tools=allowed_tools,
        routines=routines,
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
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    enforce_unattended_plan: bool = True,
) -> BotManifest:
    """Load and validate a Bot YAML manifest from *path*."""
    manifest_path = Path(path).expanduser()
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
        config=config,
        env=env,
        enforce_unattended_plan=enforce_unattended_plan,
    )
