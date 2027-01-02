"""The backend registry — every local inference box this install knows about, probed.

WHY THIS MODULE EXISTS
----------------------
Until it did, "what is serving right now" was answered by curling three
endpoints by hand: the 4090's llama-server for the model and window, its
ollama for what was pulled, the mini's ollama for what was loaded. The
daemon knew ONE backend (``model.base_url``), probed it once at boot, and
every other surface either repeated that single fact or invented its own.

That shape produced the divergence class this codebase keeps meeting: two
consumers holding separate ideas of one fact (the ``24000`` in ``/api/lcm``
while the compactor enforced 32768; ``vision: false`` in the catalog while the
provider had detected true). A registry is the fix at the root: **one owner
of "which backends exist and what each one is serving", read by everything**
— the catalog, the router's override path, the fallback chain, Anatomy, and
``/api/status``. Nothing else may probe a backend or carry a backend URL.

WHAT IT IS, AND IS NOT
----------------------
It is a fact table with a probe. It **reports** what a box serves; it never
changes it. llama-server is one model per process and Prometheus does not
launch it (the same posture ``/api/status`` states for the KV-cache type:
*recorded, not governed*), so "swap the 4090's model" is a restart of that
box's service, outside this harness. Ollama backends swap per request, which
is why a spec may carry a vetted ``models`` list.

SOURCES OF TRUTH
----------------
* The boot primary (``model:``) is registered implicitly under the reserved
  name ``local`` — it is a backend like any other, probed the same way, so the
  ``local`` catalog row's window and vision come from this table too.
* ``backends:`` in ``prometheus.yaml`` — a map of *name* → spec::

      backends:
        4090:
          provider: llama_cpp
          base_url: http://gpu-box:8080
        mini:
          provider: ollama
          base_url: http://localhost:11434
          model: qwen2.5:14b-instruct
          models: [qwen2.5:14b-instruct, qwen2.5:7b-instruct]
          context_limit: 32768        # a HINT for when the probe cannot size it

  Names are slash-command names (``/4090``), so they obey Telegram's grammar
  (``[a-z0-9_]{1,32}``) and may not collide with a cloud preset or a built-in
  command. A bad entry is REFUSED with its reason — recorded on the registry
  as ``config_errors`` and logged — and the rest of the table still loads.
  Refusing the one entry beats refusing the boot, and a silently-dropped entry
  is exactly the config-dark shape the drift guards exist to prevent.

PROBES
------
* llama.cpp: ``GET /props`` (``default_generation_settings.n_ctx``,
  ``modalities.vision``, ``model_path``) and ``GET /v1/models`` (the id).
* ollama: ``GET /api/tags`` (pulled), ``GET /api/ps`` (loaded, and the
  window a loaded model serves: ``context_length``), and
  ``POST /api/show`` for the spec's default model (``capabilities``, and the
  TRAINED ``*.context_length`` in ``model_info``, kept as ``trained_ctx``).
* tensorfold: ``GET /v1/models`` (``context_length`` / ``max_model_len`` and
  ``capabilities``).
* vllm, lm_studio, openai_compatible: identified through
  ``providers.local_probe`` (``/api/v0/models``, ``/version``, ``/v1/models``,
  including parent-window inheritance for vLLM LoRA adapters).

Results are cached per backend with a TTL. A probe that fails records the
error and keeps the last good ``model``/``n_ctx`` visible as *stale*, so a
reader can tell "down" from "never asked". **Change detection:** when a
successful probe reports a different model than the previous one, the
backend's detected window and vision are invalidated, ``changed_at`` is set,
and one line is logged — so a llama-server restarted onto a different GGUF
is known at the next read, not at the next daemon restart.

Nothing here opens a connection at import or construction. The first probe
runs when the daemon asks for it at boot (bounded by ``timeout_s``, never
blocking boot beyond that) or when a reader asks with an expired TTL.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from prometheus.providers.thinking import parse_setting, written_setting
from prometheus.user_agent import with_user_agent
from prometheus.providers.registry import (
    LOCAL_PROVIDERS,
    provider_base_url,
    read_key_variable,
    resolve_model_base_url,
)

log = logging.getLogger(__name__)

#: The boot primary's name in the registry. Reserved: a config entry may not
#: use it, and the ``/local`` command keeps its meaning (clear the override).
PRIMARY_NAME = "local"

#: Telegram's command grammar — a backend name IS a slash command.
NAME_RE = re.compile(r"^[a-z0-9_]{1,32}$")

#: What ``api_key_env`` must look like: the NAME of an environment variable, never the key itself.
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")

#: Providers whose server can be started with a key (llama.cpp and the local OpenAI-compatible servers). Ollama has none of its own.
KEYED_PROVIDERS = LOCAL_PROVIDERS - {"ollama"}

#: Names a backend may not take even when the grammar allows them: the cloud
#: preset commands, their aliases, and the routing commands whose meaning
#: would silently change. Cloud presets are imported lazily (the router module
#: imports providers, not the other way round) and merged in at validation.
_BUILTIN_RESERVED = frozenset({
    PRIMARY_NAME, "grok", "route", "model", "backends", "status", "help",
    "start", "reset", "clear", "workspace", "context", "anatomy", "doctor",
})

# Shipped defaults — the literals in from_config() are kept EQUAL to
# config/prometheus.yaml.default (the defaults-equality guard compares them).
DEFAULT_TTL_S = 60
DEFAULT_TIMEOUT_S = 5.0


class BackendConfigError(ValueError):
    """One backend entry that cannot be used, with the reason."""


@dataclass(frozen=True)
class BackendSpec:
    """A configured backend: where it is and what it is expected to serve."""

    name: str
    provider: str
    base_url: str
    model: str | None = None
    models: tuple[str, ...] = ()
    context_limit: int | None = None   # operator HINT; a probe result outranks it
    is_primary: bool = False
    api_key_env: str | None = None     # the variable holding the server's key, never the key
    saved_models: tuple[str, ...] | None = None  # what the file explicitly set under `models:`, or None
    thinking: str | None = None        # auto, on or off (``providers.thinking``); None where the file has none

    def __post_init__(self) -> None:
        # A machine saved with an address ending in /v1 is asked where its provider asks, whoever wrote the entry.
        object.__setattr__(self, "base_url", provider_base_url(self.provider, self.base_url))

    def saved_dict(self) -> dict[str, Any]:
        """What ``prometheus.yaml`` explicitly sets for this machine (``null`` where omitted)."""
        if self.is_primary:
            return {"model": None, "models": None, "context_limit": None}
        return {
            "model": self.model,
            "models": list(self.saved_models) if self.saved_models is not None else None,
            "context_limit": self.context_limit,
        }

    def provider_config(self, model: str | None = None) -> dict[str, Any]:
        """The provider-config tuple the router/registry build from — the same
        shape ``ProviderRegistry.create`` and ``ModelRouter.set_override`` take,
        plus ``backend`` so downstream knows which box a turn ran on."""
        cfg: dict[str, Any] = {
            "provider": self.provider,
            "base_url": self.base_url,
            "backend": self.name,
        }
        chosen = model or self.model
        if chosen:
            cfg["model"] = chosen
        if self.api_key_env:
            cfg["api_key_env"] = self.api_key_env
        if self.thinking:
            cfg["thinking"] = self.thinking
        return cfg


@dataclass(frozen=True)
class DetectedWindow:
    """A context window a backend REPORTED, and for which model."""

    backend: str
    model: str
    n_ctx: int
    probed_at: float   # monotonic seconds


@dataclass
class BackendStatus:
    """What the last probe found. ``ok`` is the last probe's verdict; the model /
    window / vision fields keep the last GOOD values so a reader can show
    "down since …, was serving X" rather than blanks."""

    name: str
    provider: str
    base_url: str
    ok: bool = False
    probed: bool = False              # False = never asked (distinct from "down")
    model: str | None = None          # served model id (ollama: the spec's default model)
    model_path: str | None = None     # llama.cpp: the GGUF path; ollama: None
    n_ctx: int | None = None
    vision: bool | None = None        # None = unknown / never detected
    latency_ms: float | None = None
    probed_at: float | None = None    # monotonic
    probed_at_iso: str | None = None
    error: str | None = None
    changed_at_iso: str | None = None  # last time the served model changed under us
    loaded_models: tuple[str, ...] = ()     # ollama /api/ps
    available_models: tuple[str, ...] = () # ollama /api/tags
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self, *, stale: bool) -> dict[str, Any]:
        return {
            "name": self.name,
            "provider": self.provider,
            "base_url": self.base_url,
            "ok": self.ok,
            "probed": self.probed,
            "stale": stale,
            "model": self.model,
            "model_path": self.model_path,
            "n_ctx": self.n_ctx,
            "vision": self.vision,
            "latency_ms": self.latency_ms,
            "probed_at": self.probed_at_iso,
            "error": self.error,
            "changed_at": self.changed_at_iso,
            "loaded_models": list(self.loaded_models),
            "available_models": list(self.available_models),
        }


# A probe is `async (spec, timeout_s) -> BackendStatus`. Injectable so the
# registry's caching / change-detection logic is testable without a server,
# and so a test can hand in a recorded payload.
ProbeFn = Callable[[BackendSpec, float], Awaitable[BackendStatus]]


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _reserved_names() -> frozenset[str]:
    try:
        from prometheus.router.model_router import OVERRIDE_PRESETS

        presets = frozenset(OVERRIDE_PRESETS)
    except Exception:  # noqa: BLE001 — validation must not depend on the router importing
        presets = frozenset()
    return _BUILTIN_RESERVED | presets


def reserved_backend_names() -> frozenset[str]:
    """Every name a configured backend may not take (built-in commands, route nouns, and cloud presets)."""
    return _reserved_names()


def _validate_spec(name: object, raw: object, reserved: frozenset[str]) -> BackendSpec:
    sname = str(name)
    if not NAME_RE.match(sname):
        raise BackendConfigError(
            f"backends.{sname}: name must match {NAME_RE.pattern} "
            "(it becomes a slash command, and Telegram's grammar is lowercase "
            "letters, digits and underscore)"
        )
    if sname in reserved:
        raise BackendConfigError(
            f"backends.{sname}: name collides with a built-in command or cloud preset"
        )
    if not isinstance(raw, Mapping):
        raise BackendConfigError(f"backends.{sname}: expected a mapping, got {type(raw).__name__}")
    provider = str(raw.get("provider") or "")
    if provider not in LOCAL_PROVIDERS:
        raise BackendConfigError(
            f"backends.{sname}: provider must be one of {sorted(LOCAL_PROVIDERS)}, got {provider!r} "
            "(cloud providers are slash-command presets, not backends)"
        )
    base_url = str(raw.get("base_url") or "").rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise BackendConfigError(f"backends.{sname}: base_url must be an http(s) URL, got {base_url!r}")
    model = raw.get("model")
    model = str(model).strip() if model else None
    has_saved_models = "models" in raw and raw.get("models") is not None
    models_raw = raw.get("models") or ()
    if isinstance(models_raw, (str, bytes)):
        raise BackendConfigError(f"backends.{sname}: models must be a list, not a string")
    explicit_models = tuple(str(m).strip() for m in models_raw if str(m).strip())
    saved_models: tuple[str, ...] | None = explicit_models if (has_saved_models and explicit_models) else None
    models = explicit_models
    if model and model not in models:
        models = (model, *models)
    ctx_raw = raw.get("context_limit")
    context_limit: int | None = None
    if ctx_raw is not None:
        try:
            context_limit = int(ctx_raw)
        except (TypeError, ValueError):
            raise BackendConfigError(f"backends.{sname}: context_limit must be an integer") from None
        if context_limit <= 0:
            raise BackendConfigError(f"backends.{sname}: context_limit must be positive")
    api_key_env = _key_env(raw.get("api_key_env"), provider, f"backends.{sname}")
    try:
        thinking = parse_setting(raw.get("thinking"))
    except ValueError as exc:
        raise BackendConfigError(f"backends.{sname}: {exc}") from None
    return BackendSpec(
        name=sname, provider=provider, base_url=base_url, model=model,
        models=models, context_limit=context_limit, api_key_env=api_key_env,
        saved_models=saved_models, thinking=thinking,
    )


def _key_env(raw: Any, provider: str, where: str) -> str | None:
    """``api_key_env`` checked: empty is no key; a name for a provider that sends none, or something that is not
    a variable's name (a pasted key, say), is refused. The refusal never repeats the value."""
    if raw is None or raw == "":
        return None
    if provider not in KEYED_PROVIDERS:
        raise BackendConfigError(f"{where}: api_key_env is not read for provider {provider} (its server takes no key)")
    if not isinstance(raw, str) or not ENV_NAME_RE.match(raw):
        raise BackendConfigError(
            f"{where}: api_key_env must be the name of an environment variable (letters, digits, underscore), "
            "not the key itself"
        )
    return raw


class BackendRegistry:
    """The table. Construct with :meth:`from_config`; probe on demand."""

    def __init__(
        self,
        specs: list[BackendSpec],
        *,
        ttl_s: float = DEFAULT_TTL_S,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        config_errors: list[str] | None = None,
        probe: ProbeFn | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._specs: dict[str, BackendSpec] = {s.name: s for s in specs}
        self._status: dict[str, BackendStatus] = {
            s.name: BackendStatus(name=s.name, provider=s.provider, base_url=s.base_url)
            for s in specs
        }
        self.ttl_s = float(ttl_s)
        self.timeout_s = float(timeout_s)
        self.config_errors: list[str] = list(config_errors or [])
        self._probe: ProbeFn = probe or probe_backend
        self._clock = clock
        self._locks: dict[str, asyncio.Lock] = {}
        self._boot_names: frozenset[str] = frozenset(
            s.name for s in specs if not s.is_primary
        )

    # ── construction ────────────────────────────────────────────────────

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        probe: ProbeFn | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> "BackendRegistry":
        """Build from ``prometheus.yaml``: the primary (``model:``) as ``local``
        plus every valid ``backends.<name>``. Invalid entries are refused one by
        one with their reason; the registry still loads."""
        specs: list[BackendSpec] = []
        errors: list[str] = []

        model_cfg = config.get("model") or {}
        primary_provider = str(model_cfg.get("provider") or "llama_cpp")
        if primary_provider in LOCAL_PROVIDERS:
            primary_url = resolve_model_base_url(model_cfg)
            if primary_url:
                specs.append(BackendSpec(
                    name=PRIMARY_NAME,
                    provider=primary_provider,
                    base_url=primary_url,
                    model=(str(model_cfg.get("model")).strip() or None) if model_cfg.get("model") else None,
                    is_primary=True,
                    # The primary's key variable rides along, so switching a session back to `local` keeps it. A bad
                    # name here is the provider's to refuse at boot; the registry just does not carry it.
                    api_key_env=_primary_key_env(model_cfg, primary_provider),
                    thinking=written_setting(model_cfg),
                ))
        # A cloud primary has no local backend to probe; the registry then holds
        # only the configured backends. `local` stays reserved either way.

        raw_backends = config.get("backends") or {}
        if not isinstance(raw_backends, Mapping):
            errors.append(f"backends: expected a mapping of name → spec, got {type(raw_backends).__name__}")
            raw_backends = {}
        reserved = _reserved_names()
        for name, raw in raw_backends.items():
            try:
                specs.append(_validate_spec(name, raw, reserved))
            except BackendConfigError as exc:
                errors.append(str(exc))
                log.error("backend registry: %s — entry refused", exc)

        probe_cfg = config.get("backend_probe") or {}
        if not isinstance(probe_cfg, Mapping):
            probe_cfg = {}
        return cls(
            specs,
            ttl_s=probe_cfg.get("ttl_s", 60),
            timeout_s=probe_cfg.get("timeout_s", 5.0),
            config_errors=errors,
            probe=probe,
            clock=clock,
        )

    # ── reads (no I/O) ──────────────────────────────────────────────────

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def get(self, name: str) -> BackendSpec | None:
        return self._specs.get(name)

    def specs(self) -> tuple[BackendSpec, ...]:
        return tuple(self._specs.values())

    def status(self, name: str) -> BackendStatus | None:
        return self._status.get(name)

    def is_boot_backend(self, name: str) -> bool:
        """True when *name* existed when this registry was constructed (chat gateways already wired ``/<name>``)."""
        return name in self._boot_names

    def upsert(self, spec: BackendSpec, status: BackendStatus | None = None) -> None:
        """Add or replace one non-primary backend in place on this registry instance."""
        if spec.is_primary or spec.name == PRIMARY_NAME:
            raise ValueError("the primary backend cannot be replaced through upsert()")
        prev = self._status.get(spec.name)
        self._specs[spec.name] = spec
        if status is not None:
            self._status[spec.name] = status
        elif prev is not None and (prev.provider, prev.base_url) == (spec.provider, spec.base_url):
            self._status[spec.name] = prev
        else:
            self._status[spec.name] = BackendStatus(
                name=spec.name, provider=spec.provider, base_url=spec.base_url,
            )
        prefix = f"backends.{spec.name}:"
        self.config_errors = [e for e in self.config_errors if not e.startswith(prefix)]

    def remove(self, name: str) -> BackendSpec | None:
        """Remove one non-primary backend in place; returns the removed spec, or ``None`` if absent."""
        existing = self._specs.get(name)
        if existing is not None and existing.is_primary or name == PRIMARY_NAME:
            raise ValueError("the primary backend cannot be removed")
        removed = self._specs.pop(name, None)
        self._status.pop(name, None)
        self._locks.pop(name, None)
        prefix = f"backends.{name}:"
        self.config_errors = [e for e in self.config_errors if not e.startswith(prefix)]
        return removed

    def is_stale(self, name: str) -> bool:
        st = self._status.get(name)
        if st is None or st.probed_at is None:
            return True
        return (self._clock() - st.probed_at) > self.ttl_s

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """JSON-ready view of every backend from the CACHE — no I/O, so a
        status endpoint never blocks on a dead box. ``stale`` says whether the
        TTL has lapsed; ``probed=false`` says nothing was ever asked."""
        return {
            name: st.as_dict(stale=self.is_stale(name))
            for name, st in self._status.items()
        }

    def detected_windows(self) -> dict[str, DetectedWindow]:
        """The windows backends REPORTED — the input the context resolver takes
        (one entry per backend, keyed by name). A backend whose model changed
        since its last good probe is absent until re-probed."""
        out: dict[str, DetectedWindow] = {}
        for name, st in self._status.items():
            if st.ok and st.n_ctx and st.model and st.probed_at is not None:
                out[name] = DetectedWindow(
                    backend=name, model=st.model, n_ctx=int(st.n_ctx), probed_at=st.probed_at,
                )
        return out

    def context_hints(self) -> dict[str, int]:
        """Configured ``context_limit`` hints across all backends, read live by ``ContextCompactor``."""
        return {
            s.name: int(s.context_limit)
            for s in self._specs.values()
            if s.context_limit
        }

    # ── probes ──────────────────────────────────────────────────────────

    def _lock(self, name: str) -> asyncio.Lock:
        lock = self._locks.get(name)
        if lock is None:
            lock = self._locks[name] = asyncio.Lock()
        return lock

    async def probe(self, name: str, *, force: bool = False) -> BackendStatus:
        """Probe one backend, honouring the TTL unless ``force``. Concurrent
        callers for the same backend share one probe. Unknown name → KeyError."""
        spec = self._specs[name]
        async with self._lock(name):
            if not force and not self.is_stale(name):
                return self._status[name]
            previous = self._status[name]
            started = self._clock()
            try:
                fresh = await asyncio.wait_for(
                    self._probe(spec, self.timeout_s), timeout=self.timeout_s + 1.0,
                )
            except asyncio.TimeoutError:
                fresh = BackendStatus(
                    name=spec.name, provider=spec.provider, base_url=spec.base_url,
                    ok=False, error=f"probe timed out after {self.timeout_s:g}s",
                )
            except Exception as exc:  # noqa: BLE001 — a probe failure is a recorded state
                fresh = BackendStatus(
                    name=spec.name, provider=spec.provider, base_url=spec.base_url,
                    ok=False, error=f"{type(exc).__name__}: {exc}",
                )
            fresh.probed = True
            fresh.probed_at = self._clock()
            fresh.probed_at_iso = _iso_now()
            if fresh.latency_ms is None and fresh.ok:
                fresh.latency_ms = round((fresh.probed_at - started) * 1000.0, 1)
            merged = self._merge(previous, fresh)
            if self._specs.get(name) is spec:  # else it was removed or changed while this probe was out
                self._status[name] = merged
            return merged

    async def probe_all(self, *, force: bool = False) -> dict[str, BackendStatus]:
        names = list(self._specs)  # one may be added or removed while these run
        results = await asyncio.gather(*(self.probe(n, force=force) for n in names), return_exceptions=True)
        out: dict[str, BackendStatus] = {}
        for name, res in zip(names, results):
            known = res if isinstance(res, BackendStatus) else self._status.get(name)
            if known is not None and name in self._specs:
                out[name] = known
        return out

    def _merge(self, previous: BackendStatus, fresh: BackendStatus) -> BackendStatus:
        """Change detection + keep-last-good.

        * A successful probe that reports a different model than the previous
          successful one marks ``changed_at`` and logs — the served model
          changed underneath the daemon.
        * A failed probe keeps the previous model/window/vision (so the
          operator sees what WAS there) but flips ``ok`` and records the error.
        """
        if fresh.ok:
            prev_identity = previous.model_path or previous.model
            new_identity = fresh.model_path or fresh.model
            if previous.ok and prev_identity and new_identity and prev_identity != new_identity:
                fresh.changed_at_iso = fresh.probed_at_iso
                log.warning(
                    "backend %s changed what it serves: %s → %s (window %s → %s, vision %s → %s)",
                    fresh.name, prev_identity, new_identity,
                    previous.n_ctx, fresh.n_ctx, previous.vision, fresh.vision,
                )
            else:
                fresh.changed_at_iso = previous.changed_at_iso
            return fresh
        # failed: carry the last good facts forward, mark down
        return BackendStatus(
            name=fresh.name, provider=fresh.provider, base_url=fresh.base_url,
            ok=False, probed=True,
            model=previous.model, model_path=previous.model_path,
            n_ctx=previous.n_ctx, vision=previous.vision,
            latency_ms=None,
            probed_at=fresh.probed_at, probed_at_iso=fresh.probed_at_iso,
            error=fresh.error, changed_at_iso=previous.changed_at_iso,
            loaded_models=(), available_models=previous.available_models,
        )

    # ── rendering (shared by /backends and the boot log) ─────────────────

    def render_table(self) -> str:
        """Plain-text table for chat surfaces and the boot log."""
        lines = ["Backends"]
        for name, st in self._status.items():
            spec = self._specs[name]
            tag = " (primary)" if spec.is_primary else ""
            if not st.probed:
                state = "not probed"
            elif st.ok:
                state = "up"
            else:
                state = f"DOWN — {st.error}"
            stale = "  [stale]" if st.probed and self.is_stale(name) else ""
            model = _short_model(st.model_path or st.model) or "?"
            window = f"{st.n_ctx // 1024}k" if st.n_ctx else "window ?"
            vision = "vision" if st.vision else ("no vision" if st.vision is False else "vision ?")
            lat = f"  {st.latency_ms:.0f} ms" if st.latency_ms is not None else ""
            lines.append(
                f"  {name}{tag}: {state}{stale} — {spec.provider} @ {spec.base_url}"
            )
            if st.probed:
                lines.append(f"      {model}, {window}, {vision}{lat}")
                if st.changed_at_iso:
                    lines.append(f"      served model changed at {st.changed_at_iso}")
            if spec.provider == "ollama" and st.available_models:
                loaded = set(st.loaded_models)
                pulled = ", ".join(
                    f"{m}*" if m in loaded else m for m in st.available_models[:8]
                )
                more = f" (+{len(st.available_models) - 8})" if len(st.available_models) > 8 else ""
                lines.append(f"      pulled: {pulled}{more}" + ("  (* = loaded)" if loaded else ""))
        if self.config_errors:
            lines.append("Refused config entries:")
            lines.extend(f"  - {e}" for e in self.config_errors)
        if len(self._specs) <= 1 and not self.config_errors:
            lines.append("  (only the primary; add named boxes under `backends:` in prometheus.yaml)")
        return "\n".join(lines)


# ── the process-wide handle ─────────────────────────────────────────────────
#
# The daemon builds ONE registry at boot and every consumer reads it: the web
# app (via create_app(backend_registry=…) / app.state), the chat commands (via
# get_registry()), Anatomy and the router in later PRs. Same pattern as the
# anatomy components — a module handle set once, read many times — so a
# gateway command needs no plumbing through three adapters to reach it.
_REGISTRY: BackendRegistry | None = None


def set_registry(registry: BackendRegistry | None) -> None:
    global _REGISTRY
    _REGISTRY = registry


def get_registry() -> BackendRegistry | None:
    return _REGISTRY


#: Local engines by the name a person knows them by, for a row's label ("llama.cpp · Qwen3.8-27B").
ENGINE_NAMES = {
    "llama_cpp": "llama.cpp",
    "ollama": "Ollama",
    "lm_studio": "LM Studio",
    "vllm": "vLLM",
    "tensorfold": "TensorFold",
    "openai_compatible": "OpenAI-compatible",
}


def _short_model(identity: str | None) -> str | None:
    """`/home/x/models/Qwen3.8-27B-UD-Q4_K_XL.gguf` → `Qwen3.8-27B-UD-Q4_K_XL`."""
    if not identity:
        return None
    tail = identity.rsplit("/", 1)[-1]
    return tail[:-5] if tail.endswith(".gguf") else tail


# ── the default probe ───────────────────────────────────────────────────────


def _primary_key_env(model_cfg: Mapping[str, Any], provider: str) -> str | None:
    try:
        return _key_env(model_cfg.get("api_key_env"), provider, "model")
    except BackendConfigError:
        return None


async def probe_backend(spec: BackendSpec, timeout_s: float) -> BackendStatus:
    """Ask the box what it serves. HTTP only — no SSH. A server started with a key gets it as a bearer token; a
    key variable that is not set is reported, and the box is not asked without it."""
    import httpx

    st = BackendStatus(name=spec.name, provider=spec.provider, base_url=spec.base_url)
    headers: dict[str, str] = {}
    if spec.api_key_env:
        key = read_key_variable(spec.api_key_env).strip()
        if not key:
            from prometheus.providers.registry import HIDDEN_KEY_VARIABLE, key_variable_name

            name = key_variable_name(spec.api_key_env)
            if spec.api_key_env.startswith("PROMETHEUS_BACKEND_KEY_"):
                st.error = "the API key for this server is not set"
            elif name is None:
                st.error = f"the API key for this server is not set ({HIDDEN_KEY_VARIABLE})"
            else:
                st.error = f"{name} is not set (the key for this server)"
            return st
        headers["Authorization"] = f"Bearer {key}"
    from prometheus.providers.openrouter_attribution import with_openrouter_attribution

    headers = with_openrouter_attribution(spec.base_url, headers)
    started = time.monotonic()
    async with httpx.AsyncClient(timeout=timeout_s, headers=with_user_agent(headers), follow_redirects=False) as client:
        # A machine already in the settings file is asked where the file says, as its chats are: the address rules are
        # for saving one. Right after a save or during a test the addresses just checked are used.
        from prometheus.providers.backend_settings import maybe_pin_async_client

        maybe_pin_async_client(client)
        if spec.provider == "llama_cpp":
            await _probe_llama_cpp(client, spec, st)
        elif spec.provider == "ollama":
            await _probe_ollama(client, spec, st)
        elif spec.provider == "tensorfold":
            await _probe_tensorfold(client, spec, st)
        elif spec.provider in ("vllm", "lm_studio", "openai_compatible"):
            await _probe_local_identified(client, spec, st)
        else:  # pragma: no cover - refused at validation
            st.error = f"no probe for provider {spec.provider!r}"
            return st
    st.latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    return st


async def _probe_llama_cpp(client: Any, spec: BackendSpec, st: BackendStatus) -> None:
    props_resp = await client.get(f"{spec.base_url}/props")
    props_resp.raise_for_status()
    props = props_resp.json()
    dgs = props.get("default_generation_settings") or {}
    n_ctx = dgs.get("n_ctx")
    st.n_ctx = int(n_ctx) if n_ctx else None
    modalities = props.get("modalities") or {}
    # Vision is DETECTED here or unknown — never assumed. An older server with no
    # `modalities` key leaves it None rather than False.
    st.vision = bool(modalities.get("vision")) if isinstance(modalities, Mapping) and "vision" in modalities else None
    st.model_path = props.get("model_path") or None
    st.extra["total_slots"] = props.get("total_slots")
    try:
        models_resp = await client.get(f"{spec.base_url}/v1/models")
        if models_resp.status_code == 200:
            data = (models_resp.json() or {}).get("data") or []
            if data:
                st.model = str(data[0].get("id") or "") or None
    except Exception as exc:  # noqa: BLE001 — /props already answered; the id is a nicety
        log.debug("backend %s: /v1/models failed (%s); using model_path", spec.name, exc)
    if not st.model:
        st.model = st.model_path
    # What the served chat template does with tools, from the payload already
    # in hand — the same reading the provider's detect_tool_template makes, so
    # the catalog, /doctor and the boot primary cannot disagree about a box.
    from prometheus.adapter.tier import classify_template

    st.extra["tool_template"] = classify_template(
        chat_template=props.get("chat_template"), caps=props.get("chat_template_caps"),
    ).as_dict()
    st.ok = True


async def _probe_ollama(client: Any, spec: BackendSpec, st: BackendStatus) -> None:
    tags_resp = await client.get(f"{spec.base_url}/api/tags")
    tags_resp.raise_for_status()
    tags = (tags_resp.json() or {}).get("models") or []
    st.available_models = tuple(str(m.get("name") or "") for m in tags if m.get("name"))
    loaded_ctx: dict[str, int] = {}
    try:
        ps_resp = await client.get(f"{spec.base_url}/api/ps")
        if ps_resp.status_code == 200:
            loaded = (ps_resp.json() or {}).get("models") or []
            st.loaded_models = tuple(str(m.get("name") or "") for m in loaded if m.get("name"))
            for m in loaded:
                value = m.get("context_length")
                if m.get("name") and isinstance(value, int) and value > 0:
                    loaded_ctx[str(m["name"])] = value
    except Exception as exc:  # noqa: BLE001
        log.debug("backend %s: /api/ps failed (%s)", spec.name, exc)
    # The model this backend will serve for us: the spec's default, else the
    # one currently loaded, else the first pulled. Only then can /api/show size it.
    target = spec.model or (st.loaded_models[0] if st.loaded_models else None) \
        or (st.available_models[0] if st.available_models else None)
    st.model = target
    if target:
        if target not in st.available_models and not any(
            a.split(":")[0] == target.split(":")[0] for a in st.available_models
        ):
            st.error = f"configured model {target!r} is not pulled on this ollama"
        try:
            show_resp = await client.post(f"{spec.base_url}/api/show", json={"model": target})
            if show_resp.status_code == 200:
                show = show_resp.json() or {}
                info = show.get("model_info") or {}
                for key, value in info.items():
                    if str(key).endswith(".context_length"):
                        # The TRAINED length: the most num_ctx can ask, not the
                        # window served (audit 2026-10-16). Kept for /backends.
                        try:
                            st.extra["trained_ctx"] = int(value)
                        except (TypeError, ValueError):
                            pass
                        break
                caps = show.get("capabilities")
                if isinstance(caps, list):
                    st.vision = "vision" in caps
                st.extra["capabilities"] = caps
                # Same reading as OllamaProvider.detect_tool_template, from the
                # payload already in hand (see _probe_llama_cpp).
                from prometheus.adapter.tier import classify_template

                st.extra["tool_template"] = classify_template(
                    ollama_capabilities=caps if isinstance(caps, list) else None,
                    ollama_template=show.get("template"),
                ).as_dict()
        except Exception as exc:  # noqa: BLE001
            log.debug("backend %s: /api/show failed (%s)", spec.name, exc)
    # The window SERVED is the loaded model's num_ctx (/api/ps context_length).
    # Not loaded: unknown here, so the budget comes from the backend's
    # context_limit or the configured window, and the provider sends that as
    # num_ctx, which is what Ollama then loads.
    st.n_ctx = loaded_ctx.get(target) if target else None
    # `ok` = the server answered. A missing model is reported in `error` but the
    # box is up — the distinction /backends needs to show.
    st.ok = True


async def _probe_tensorfold(client: Any, spec: BackendSpec, st: BackendStatus) -> None:
    """Probe a TensorFold server via ``GET /v1/models``.

    TensorFold serves ``id``, ``owned_by: "tensorfold"``, ``context_length`` /
    ``max_model_len``, and ``capabilities`` (including ``vision``) on every
    model entry. Both bare origins (``http://host:8080``) and ``/v1`` URLs
    (``http://host:8080/v1``) are accepted via :func:`models_url`.
    """
    from prometheus.providers.openai_compat import models_url

    models_resp = await client.get(models_url(spec.base_url))
    models_resp.raise_for_status()
    raw_data = (models_resp.json() or {}).get("data") or []
    entries = [m for m in raw_data if isinstance(m, Mapping)]
    ids = tuple(str(m.get("id") or "") for m in entries if m.get("id"))
    st.available_models = ids
    st.loaded_models = ids

    target = spec.model or (ids[0] if ids else None)
    st.model = target
    entry: Mapping[str, Any] | None = None
    if target:
        for m in entries:
            if str(m.get("id") or "") == target:
                entry = m
                break
        if entry is None and ids:
            st.error = f"configured model {target!r} is not served on this TensorFold server"
    if entry is None and entries:
        entry = entries[0]

    if entry is not None:
        raw_ctx = entry.get("context_length") or entry.get("max_model_len")
        if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0:
            st.n_ctx = raw_ctx
        caps = entry.get("capabilities")
        if isinstance(caps, Mapping):
            if "vision" in caps:
                st.vision = bool(caps.get("vision"))
            st.extra["capabilities"] = dict(caps)

    st.ok = True


async def _probe_local_identified(client: Any, spec: BackendSpec, st: BackendStatus) -> None:
    """Probe ``vllm``, ``lm_studio``, and ``openai_compatible`` through :func:`local_probe.async_identify`."""
    from prometheus.providers import local_probe
    from prometheus.providers.openai_compat import models_url, server_root_url

    root_url = server_root_url(spec.base_url)
    auth_status: int | None = None

    async def ask(path: str, body: dict[str, Any] | None = None) -> local_probe.ProbeReply | None:
        nonlocal auth_status
        url = models_url(spec.base_url) if path == "/v1/models" else f"{root_url}{path}"
        method = "POST" if body is not None else "GET"
        req_kw: dict[str, Any] = {"json": body} if body is not None else {}
        async with client.stream(method, url, **req_kw) as resp:
            status = resp.status_code
            if status in (401, 403):
                auth_status = status
                return local_probe.ProbeReply(status=status, json=None)
            chunks: list[bytes] = []
            total = 0
            limit = local_probe.MAX_ANSWER_BYTES
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total <= limit + 1:
                    chunks.append(chunk)
                if total > limit:
                    break
        parsed: Any = None
        if status == 200 and total <= local_probe.MAX_ANSWER_BYTES:
            try:
                parsed = json.loads(b"".join(chunks).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed = None
        return local_probe.ProbeReply(status=status, json=parsed)

    found = await local_probe.async_identify(ask, base_url=spec.base_url, max_models=None)
    if found is None:
        st.ok = False
        if auth_status in (401, 403):
            st.error = (
                f"server rejected API key (HTTP {auth_status})"
                if spec.api_key_env
                else f"server requires an API key (HTTP {auth_status})"
            )
        else:
            label = ENGINE_NAMES.get(spec.provider, spec.provider)
            st.error = f"no {label} server answered at {spec.base_url}"
        return

    ids = tuple(m.id for m in found.models if m.id)
    loaded = tuple(m.id for m in found.models if m.id and m.loaded is True)
    st.available_models = ids
    st.loaded_models = loaded
    st.extra["detected_app"] = found.app
    if found.version:
        st.extra["version"] = found.version

    if spec.model:
        target: str | None = spec.model
        if target not in ids:
            label = ENGINE_NAMES.get(spec.provider, spec.provider)
            st.error = f"configured model {target!r} is not served on this {label} server"
    else:
        target = (
            next((m.id for m in found.models if m.usable and m.loaded is True), None)
            or next((m.id for m in found.models if m.usable), None)
            or (loaded[0] if loaded else None)
            or (ids[0] if ids else None)
        )

    st.model = target
    matched = next((m for m in found.models if m.id == target), None) if target else None
    st.n_ctx = matched.window if matched is not None else None
    st.ok = True
