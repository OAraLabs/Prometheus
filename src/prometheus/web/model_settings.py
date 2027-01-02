"""Change the main model's provider, model and API key AFTER setup (Beacon v0.4, P8 item 7; Home Machines PR 3).

Setup picks a provider once. A person who picked wrong (the wrong vendor, a mistyped key, an account with no credit)
or who added a home machine in ``backends:`` has to be able to switch the main model without reinstalling or editing
YAML by hand. This module is the logic behind ``GET``/``PUT /api/model`` and ``POST /api/model/check-key``
(``web/model_routes.py``); it knows nothing of HTTP.

What a change is, and what it is not:

* **Saved, not applied.** The provider is built once, at start, so a change is written to the config file (and any
  cloud key to the env file) and takes effect when the daemon restarts (``POST /api/restart``). The routes say so.
* **Cloud providers OR a saved home machine.** ``PUT /api/model`` accepts either a cloud company from setup's table
  (``{"provider", "model"?, "api_key"?, "check"?}``) or a saved machine from ``backends:``
  (``{"backend": "<name>", "model"?}``), taking provider, address, key variable and model from that saved entry.
* **Always a way back to own hardware.** Switching away from an own-hardware ``model:`` that is not already in
  ``backends:`` first saves the current one under ``backends:`` as ``home`` (or ``home_2``, ``home_3``, …) before
  overwriting ``model.base_url``.
* **The file is edited as text**, comments and all (``web/network.py`` and ``providers/backend_settings.py``), and
  the edit is verified before anything is written: the document must read back as the old one plus exactly the
  intended keys.
* **The key lives in the env file** (0600), never the yaml, an answer or a log line. A cloud key is checked first,
  with the same check ``/api/setup/check-key`` runs (``providers/key_check.py``): a key the provider refuses is not
  saved.

What a provider switch must NOT carry over, because each is a way for "fix my setup" to make it worse. In ``model:``
an inline ``api_key`` outranks the env var, ``base_url`` outranks the provider's own endpoint, and ``base_url_env``
names an environment variable for the OLD vendor's endpoint. Left behind, they would send the old key to the new
vendor, or the new vendor's requests to the old one's server. A cloud switch blanks all three; a backend switch sets
the saved machine's ``base_url`` and ``api_key_env`` (or clears ``api_key_env`` when the machine uses no key) and
blanks ``api_key`` and ``base_url_env``. A new key for the SAME cloud provider blanks only the inline key (it would
otherwise keep outranking the one just saved); the owner's own endpoint stays.

Source: novel code for Prometheus, 2026-10-11.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from pathlib import Path
from typing import Any

import yaml

from prometheus.providers.thinking import written_setting
from prometheus.web.network import (
    PersistError,
    _edit_text,
    _set_nested,
    read_config_text,
    verify_edit,
)

logger = logging.getLogger("prometheus.model")

#: The environment variables that outrank the file for these settings (``config/env_override.py``).
PIN_PROVIDER = "PROMETHEUS_PROVIDER"
PIN_MODEL = "PROMETHEUS_MODEL"

#: Stable error and warning codes. A code is a promise: it does not change when the wording does, and a new situation
#: gets a new code. A client writes its own copy from the code; the English ``detail`` is for logs and clients that
#: have no copy yet.
INVALID_REQUEST = "invalid_request"
UNEXPECTED_BASE_URL = "unexpected_base_url"
UNSUPPORTED_PROVIDER = "unsupported_provider"
UNKNOWN_BACKEND = "unknown_backend"
BAD_MODEL = "bad_model"
INVALID_KEY = "invalid_key"
CLOUD_KEY_MISSING = "cloud_key_missing"
KEY_REJECTED = "key_rejected"
MODEL_OVERRIDDEN = "model_overridden"
NO_CONFIG_FILE = "no_config_file"
PERSIST_FAILED = "persist_failed"
KEY_NO_CREDIT = "key_no_credit"
KEY_UNCHECKED = "key_unchecked"

#: A model id as every cloud provider here writes one: ``claude-sonnet-5``, ``anthropic/claude-sonnet-5``,
#: ``qwen3.8-max``, ``llama-4:free``. No whitespace, quote, ``#`` or newline: it goes into a YAML scalar.
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}")
#: Local servers (e.g. vLLM started from a local directory without ``--served-model-name``) may also serve a
#: leading-slash path id such as ``/models/Qwen2.5-14B``, matching ``backend_settings._MODEL_ID_RE``.
_BACKEND_MODEL_ID = re.compile(r"[A-Za-z0-9/][A-Za-z0-9._:/@+-]{0,199}")

#: Sanity cap on a pasted key, as ``PUT /api/providers/keys`` has it; real keys are far shorter.
KEY_MAX_CHARS = 4096


class ModelRefusal(Exception):
    """A request this module will not act on: the HTTP *status*, a stable *code* and an English *detail*."""

    def __init__(self, status: int, code: str, detail: str, **extra: Any) -> None:
        super().__init__(detail)
        self.status, self.code, self.detail, self.extra = status, code, detail, extra

    def as_json(self) -> dict[str, Any]:
        return {"error": self.code, "detail": self.detail, **self.extra}


# ── the providers and saved machines a person can choose ─────────────────────

def cloud_table() -> dict[str, tuple[str, str, int]]:
    """provider → (key env var, default model, context budget): setup's table, the one source of truth."""
    from prometheus.cli.init import _CLOUD_FAST_PROVIDERS

    return _CLOUD_FAST_PROVIDERS


def checkable_providers() -> tuple[str, ...]:
    from prometheus.providers.key_check import CHECKABLE_PROVIDERS

    return CHECKABLE_PROVIDERS


def _is_cloud(provider: str) -> bool:
    from prometheus.providers.registry import ProviderRegistry

    return ProviderRegistry.is_cloud(provider)


def _default_env(provider: str) -> str:
    from prometheus.providers.registry import CLOUD_DEFAULTS

    return str(CLOUD_DEFAULTS.get(provider, {}).get("default_env") or "")


def saved_backends(document: Mapping[str, Any] | None) -> dict[str, Any]:
    """Valid saved home machines from ``document['backends']``, in config order (never ``local``)."""
    from prometheus.providers.backends import (
        PRIMARY_NAME,
        BackendConfigError,
        BackendSpec,
        _validate_spec,
        reserved_backend_names,
    )

    raw_backends = document.get("backends") if isinstance(document, Mapping) else None
    if not isinstance(raw_backends, Mapping) or not raw_backends:
        return {}
    reserved = reserved_backend_names()
    out: dict[str, BackendSpec] = {}
    for raw_name, raw_entry in raw_backends.items():
        if isinstance(raw_name, bool):
            continue
        try:
            spec = _validate_spec(raw_name, raw_entry, reserved)
        except BackendConfigError:
            continue
        if spec.name != PRIMARY_NAME:
            out[spec.name] = spec
    return out


def _default_backend_model(spec: Any) -> str:
    """The model id *spec* selects for ``model.model`` when none was explicitly overridden."""
    if spec.provider in _SERVER_NAMES_THE_MODEL:
        return spec.model or ""
    if spec.model:
        return str(spec.model)
    if spec.saved_models:
        return str(spec.saved_models[0])
    return ""


def backend_choices(specs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Saved machines formatted for ``GET /api/model`` (names and capabilities only: no key, no env var, no URL)."""
    from prometheus.providers.backends import ENGINE_NAMES

    return [
        {
            "name": spec.name,
            "provider": spec.provider,
            "engine": ENGINE_NAMES.get(spec.provider, spec.provider),
            "model": _default_backend_model(spec),
            "models": list(spec.models),
            "key_present": bool(spec.api_key_env and stored_key(spec.api_key_env)),
        }
        for spec in specs.values()
    ]


def _canonical_url(url: str) -> str:
    from prometheus.providers.backend_settings import BackendSettingsRefused, normalize_backend_url

    trimmed = url.strip().rstrip("/")
    if not trimmed:
        return ""
    try:
        return normalize_backend_url(trimmed).rstrip("/")
    except BackendSettingsRefused:
        return trimmed


def matching_backend_name(
    section: Mapping[str, Any] | None,
    specs: Mapping[str, Any],
    *,
    after_restart_addr: bool = False,
) -> str | None:
    """The name of the saved machine in *specs* that *section* points to, or ``None``."""
    if not specs or not isinstance(section, Mapping):
        return None
    desc = describe(section)
    if desc["kind"] != "local":
        return None
    provider = desc["provider"]
    raw_addr = after_restart_address(section) if after_restart_addr else running_address(section)
    addr = _canonical_url(raw_addr)
    if not addr:
        return None
    sec_env = desc["api_key_env"] or None
    sec_model = desc["model"].strip()

    # Pass 1: exact match on provider, address, key variable, and saved model.
    for spec in specs.values():
        if spec.provider != provider:
            continue
        if _canonical_url(spec.base_url) != addr:
            continue
        if (spec.api_key_env or None) != sec_env:
            continue
        if provider in _SERVER_NAMES_THE_MODEL:
            return str(spec.name)
        spec_default = _default_backend_model(spec)
        if sec_model == spec_default or (sec_model and sec_model in spec.models):
            return str(spec.name)

    # Pass 2: a blank-model saved machine ("ask the server") matches after boot detection populated running.model.
    for spec in specs.values():
        if (
            spec.provider == provider
            and _canonical_url(spec.base_url) == addr
            and (spec.api_key_env or None) == sec_env
            and not _default_backend_model(spec)
        ):
            return str(spec.name)

    # Pass 3: custom model override on a saved machine at the same provider, address, and key variable.
    for spec in specs.values():
        if (
            spec.provider == provider
            and _canonical_url(spec.base_url) == addr
            and (spec.api_key_env or None) == sec_env
        ):
            return str(spec.name)

    return None


# ── describing a ``model:`` section ──────────────────────────────────────────

def describe(section: Mapping[str, Any] | None) -> dict[str, Any]:
    """The four facts a client shows about a ``model:`` section. Names only: no key, no URL."""
    from prometheus.config.defaults import DEFAULT_MODEL_PROVIDER

    section = section if isinstance(section, Mapping) else {}
    provider = str(section.get("provider") or DEFAULT_MODEL_PROVIDER)
    cloud = _is_cloud(provider)
    env = str(section.get("api_key_env") or "") or (_default_env(provider) if cloud else "")
    return {
        "provider": provider,
        "model": str(section.get("model") or ""),
        "api_key_env": env or None,
        "kind": "cloud" if cloud else "local",
    }


def pins() -> dict[str, str]:
    """The settings an environment variable fixes, outranking the file: ``{"provider"|"model": value}``."""
    found = {}
    for name, field in ((PIN_PROVIDER, "provider"), (PIN_MODEL, "model")):
        value = os.environ.get(name, "").strip()
        if value:
            found[field] = value
    return found


def after_restart(section: Mapping[str, Any] | None) -> dict[str, Any]:
    """What a restart with this file comes back as: the file, with whatever the environment pins laid over it."""
    merged = dict(section) if isinstance(section, Mapping) else {}
    merged.update(pins())
    return describe(merged)


def running_address(section: Mapping[str, Any] | None) -> str:
    """The endpoint address a booted *section* is currently using."""
    from prometheus.providers.registry import resolve_model_base_url

    return resolve_model_base_url(section if isinstance(section, Mapping) else {})


def after_restart_address(section: Mapping[str, Any] | None) -> str:
    """The endpoint address *section* will resolve to after a restart (with environment overrides applied)."""
    from prometheus.config.defaults import DEFAULT_MODEL_PROVIDER
    from prometheus.config.env_override import MODEL_URL_VARS
    from prometheus.providers.registry import resolve_model_base_url

    merged = dict(section) if isinstance(section, Mapping) else {}
    merged.update(pins())
    active = str(merged.get("provider") or DEFAULT_MODEL_PROVIDER)
    for env_var, provider in MODEL_URL_VARS.items():
        if active == provider and (val := os.environ.get(env_var, "").strip()):
            merged["base_url"] = val
    return resolve_model_base_url(merged)


#: One model per process: the daemon takes the server's answer at start and the file's name is only a hint, so a
#: name that differs from what is running is not something a restart would change.
_SERVER_NAMES_THE_MODEL = frozenset({"llama_cpp", "tensorfold"})


def is_pending(running_section: Mapping[str, Any] | None, saved_section: Mapping[str, Any] | None) -> bool:
    """True when restarting from *saved_section* (plus environment pins) would change what is running.

    A blank saved ``model`` on a local provider means "ask the server", so nothing is pending when provider,
    key variable and address are unchanged — even after boot detection populated the running model. The same goes
    for any name saved for llama.cpp or TensorFold, where it is a hint.
    """
    if saved_section is None:
        return False
    running = describe(running_section)
    saved = after_restart(saved_section)
    if saved["provider"] != running["provider"]:
        return True
    if saved["api_key_env"] != running["api_key_env"]:
        return True
    if after_restart_address(saved_section) != running_address(running_section):
        return True
    if saved["kind"] == "local" and (not saved["model"].strip() or saved["provider"] in _SERVER_NAMES_THE_MODEL):
        return False
    return saved["model"] != running["model"]


# ── keys ─────────────────────────────────────────────────────────────────────

def key_env_for(provider: str, section: Mapping[str, Any] | None) -> str:
    """The environment variable that holds *provider*'s key once the file is saved for that provider.

    The provider the file already names keeps the variable the file names (an owner's own choice); any other
    provider uses setup's standard one.
    """
    section = section if isinstance(section, Mapping) else {}
    if describe(section)["provider"] == provider and section.get("api_key_env"):
        return str(section["api_key_env"])
    row = cloud_table().get(provider)
    return row[0] if row else _default_env(provider)


def stored_key(env: str) -> str:
    """The key under *env* as the process holds it, else as the env file does. ``""`` when there is none."""
    from prometheus.config.env_file import parse_env_file

    value = os.environ.get(env, "")
    if not value:
        try:
            value = parse_env_file().get(env, "")
        except OSError:
            value = ""
    return value.strip()


def held_key(provider: str, section: Mapping[str, Any] | None) -> str:
    """The key the daemon would use for *provider* if the file stayed as it is: an inline one (which outranks the
    variable) for the provider the file names, else whatever the variable holds."""
    section = section if isinstance(section, Mapping) else {}
    if describe(section)["provider"] == provider:
        inline = section.get("api_key")
        if isinstance(inline, str) and inline.strip():
            return inline.strip()
    env = key_env_for(provider, section)
    return stored_key(env) if env else ""


def key_present(env: str) -> bool:
    return bool(stored_key(env))


# ── reading a request ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ChangeRequest:
    provider: str | None
    model: str | None
    api_key: str | None
    check: bool
    backend: str | None = None


def clean_key(value: Any) -> str:
    """A pasted key, trimmed. Anything that is not one is an ``invalid_key`` refusal: the env file is line-based, so a
    control character (a newline above all) could inject a second assignment."""
    if not isinstance(value, str):
        raise ModelRefusal(400, INVALID_REQUEST, "api_key must be a string")
    key = value.strip()
    if not key:
        raise ModelRefusal(400, INVALID_KEY, "api_key is empty; leave it out to keep the key already saved")
    if len(key) > KEY_MAX_CHARS:
        raise ModelRefusal(400, INVALID_KEY, "that is too long to be an API key")
    from prometheus.config.env_file import env_value_problem

    if problem := env_value_problem(key):
        raise ModelRefusal(400, INVALID_KEY, f"that API key {problem}")
    return key


def _clean_provider(value: Any, *, among: tuple[str, ...], what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelRefusal(400, INVALID_REQUEST, "provider is required (a string)")
    provider = value.strip()
    if provider not in among:
        raise ModelRefusal(400, UNSUPPORTED_PROVIDER, f"{what} knows {', '.join(among)}")
    return provider


def _object(body: Any, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ModelRefusal(400, INVALID_REQUEST, "expected a JSON object")
    if "base_url" in body:
        raise ModelRefusal(400, UNEXPECTED_BASE_URL,
                           "each provider is called at its own address; this takes no base_url")
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise ModelRefusal(400, INVALID_REQUEST,
                           f"unknown field(s) {', '.join(unknown)}; send {', '.join(sorted(allowed))}")
    return body


def parse_change(body: Any) -> ChangeRequest:
    """``{"provider", "model"?, "api_key"?, "check"?}`` or ``{"backend", "model"?}``.

    Raises :class:`ModelRefusal`; touches nothing.
    """
    if not isinstance(body, dict):
        raise ModelRefusal(400, INVALID_REQUEST, "expected a JSON object")
    if "base_url" in body:
        raise ModelRefusal(400, UNEXPECTED_BASE_URL,
                           "each provider is called at its own address; this takes no base_url")
    if "backend" in body and "provider" in body:
        raise ModelRefusal(400, INVALID_REQUEST, "send either provider or backend, not both")

    if "backend" in body:
        body = _object(body, {"backend", "model"})
        raw_backend = body.get("backend")
        if not isinstance(raw_backend, str) or not raw_backend.strip():
            raise ModelRefusal(400, INVALID_REQUEST, "backend is required (a string)")
        backend = raw_backend.strip()
        backend_model: str | None = None
        if "model" in body:
            raw_model = body.get("model")
            if not isinstance(raw_model, str):
                raise ModelRefusal(400, INVALID_REQUEST, "model must be a string")
            backend_model = raw_model.strip()
            if backend_model and (
                not _BACKEND_MODEL_ID.fullmatch(backend_model) or ".." in backend_model.split("/")
            ):
                raise ModelRefusal(400, BAD_MODEL,
                                   "a model id has letters, digits and . _ : / @ + - only, and no spaces")
        return ChangeRequest(provider=None, model=backend_model, api_key=None, check=False, backend=backend)

    body = _object(body, {"provider", "model", "api_key", "check"})
    provider = _clean_provider(body.get("provider"), among=tuple(cloud_table()), what="this route")
    model = body.get("model")
    if "model" in body:
        if not isinstance(model, str):
            raise ModelRefusal(400, INVALID_REQUEST, "model must be a string")
        model = model.strip()
        if not _MODEL_ID.fullmatch(model):
            raise ModelRefusal(400, BAD_MODEL,
                               "a model id has letters, digits and . _ : / @ + - only, and no spaces")
    key = clean_key(body["api_key"]) if "api_key" in body else None
    check = body.get("check", True)
    if not isinstance(check, bool):
        raise ModelRefusal(400, INVALID_REQUEST, "check must be true or false")
    return ChangeRequest(provider, model if "model" in body else None, key, check, backend=None)


@dataclass(frozen=True)
class CheckRequest:
    provider: str
    api_key: str | None


def parse_check(body: Any) -> CheckRequest:
    """``{"provider", "api_key"?}``: without a key, the one the daemon already holds is checked."""
    body = _object(body, {"provider", "api_key"})
    provider = _clean_provider(body.get("provider"), among=checkable_providers(), what="the key check")
    return CheckRequest(provider, clean_key(body["api_key"]) if "api_key" in body else None)


# ── planning the edit ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Plan:
    """A verified edit of the config file, not yet written."""

    target: Path
    original: str
    updated: str
    section: Mapping[str, Any]        # the file's ``model:`` section BEFORE the edit
    saved: dict[str, Any]             # ``describe`` of the section AFTER it
    key_env: str                      # the variable the key is held under once saved
    provider_changed: bool
    model_written: str | None         # the model id the edit sets, or None when it leaves the model alone
    custom_endpoint: bool             # the provider is kept at an address the owner set: a key for THAT, not the vendor's
    target_address: str = ""          # target endpoint URL when switching to a saved home machine
    selected_backend: str | None = None
    auto_saved_backend: Any = None    # ``BackendSpec`` added to ``backends:`` (or given its limit) on the way out, or None
    carried_key: tuple[str, str] | None = dc_field(default=None, repr=False)  # an inline ``model.api_key`` moved to the env file

    @property
    def changed(self) -> bool:
        return self.updated != self.original


def _literal(value: Any) -> str:
    return str(value) if isinstance(value, int) and not isinstance(value, bool) else json.dumps(value)


def _next_free_home_name(raw_backends: Any, *, avoid: str | None = None) -> str:
    from prometheus.providers.backend_settings import _ROUTE_WORDS
    from prometheus.providers.backends import reserved_backend_names

    taken: set[str] = set(reserved_backend_names()) | set(_ROUTE_WORDS)
    if avoid:
        taken.add(avoid)
    if isinstance(raw_backends, Mapping):
        for k in raw_backends:
            if not isinstance(k, bool):
                taken.add(str(k))
    if "home" not in taken:
        return "home"
    idx = 2
    while f"home_{idx}" in taken:
        idx += 1
    return f"home_{idx}"


def _carry_inline_key(
    entry: dict[str, Any], inline_key: str, specs: Mapping[str, Any], raw_backends: Any, text: str, *, avoid: str | None,
) -> tuple[str, tuple[str, str] | None]:
    """Give *entry* a variable for a key that was written into the file: ``(machine name, (variable, key) or None)``.

    A saved machine at the same address that already holds this key is reused. Otherwise the name is one whose variable
    the file mentions nowhere, so another machine's saved key is never written over. A key the env file cannot hold
    names no variable at all."""
    from prometheus.config.env_file import env_value_problem
    from prometheus.providers.backend_settings import daemon_key_env

    for spec in specs.values():
        if (
            spec.api_key_env
            and _already_in_backends({**entry, "api_key_env": spec.api_key_env}, {spec.name: spec}) is not None
            and stored_key(spec.api_key_env) == inline_key
        ):
            entry["api_key_env"] = spec.api_key_env
            return _next_free_home_name(raw_backends, avoid=avoid), None
    if len(inline_key) > KEY_MAX_CHARS or env_value_problem(inline_key):
        return _next_free_home_name(raw_backends, avoid=avoid), None
    taken = dict(raw_backends) if isinstance(raw_backends, Mapping) else {}
    while True:
        name = _next_free_home_name(taken, avoid=avoid)
        variable = daemon_key_env(name)
        if re.search(rf"\b{variable}\b", text) is None:
            entry["api_key_env"] = variable
            return name, (variable, inline_key)
        taken[name] = None


def _static_local_address(section: Mapping[str, Any], provider: str) -> str:
    """The non-env-derived local address for *section*, or ``""`` when an environment variable supplies it.

    Environment variables (``base_url_env``, ``VLLM_BASE_URL``, ``PROMETHEUS_LLAMA_CPP_URL``, …) intentionally hold
    addresses outside ``prometheus.yaml``; never copy an env-held URL into ``backends:``.
    """
    from prometheus.config.env_override import MODEL_URL_VARS
    from prometheus.providers.registry import LOCAL_OPENAI_COMPAT_DEFAULTS

    direct = str(section.get("base_url") or "").strip()
    if direct:
        return direct
    if str(section.get("base_url_env") or "").strip():
        return ""
    for env_var, target_prov in MODEL_URL_VARS.items():
        if target_prov == provider and os.environ.get(env_var, "").strip():
            return ""
    defaults = LOCAL_OPENAI_COMPAT_DEFAULTS.get(provider) or {}
    default_url_env = str(defaults.get("default_base_url_env") or "")
    if default_url_env and os.environ.get(default_url_env, "").strip():
        return ""
    if provider == "llama_cpp":
        return "http://localhost:8080"
    if provider == "ollama":
        return "http://localhost:11434"
    return str(defaults.get("base_url") or "")


def _build_auto_save_entry(section: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build a ``backends:`` entry from an own-hardware ``model:`` section, or ``None`` if not local/saveable."""
    from prometheus.providers.backend_settings import (
         SINGLE_MODEL_PROVIDERS,
        BackendSettingsRefused,
        normalize_backend_url,
    )
    from prometheus.providers.backends import ENV_NAME_RE, KEYED_PROVIDERS, LOCAL_PROVIDERS
    from prometheus.providers.registry import provider_base_url

    provider = describe(section)["provider"]
    if _is_cloud(provider) or provider not in LOCAL_PROVIDERS:
        return None
    raw_url = _static_local_address(section, provider)
    if not raw_url:
        return None
    try:
        base_url = provider_base_url(provider, normalize_backend_url(raw_url))
    except BackendSettingsRefused:
        return None
    entry: dict[str, Any] = {
        "provider": provider,
        "base_url": base_url,
    }
    raw_model = str(section.get("model") or "").strip()
    if provider not in SINGLE_MODEL_PROVIDERS and raw_model and raw_model != "auto":
        entry["model"] = raw_model
    raw_env = str(section.get("api_key_env") or "").strip()
    if provider in KEYED_PROVIDERS and raw_env and ENV_NAME_RE.match(raw_env):
        entry["api_key_env"] = raw_env
    if (thinking := written_setting(section)) is not None:
        entry["thinking"] = thinking
    return entry


def _own_limit(document: Mapping[str, Any]) -> int | None:
    """``context.effective_limit`` as the file has it, when it is a usable number."""
    context = document.get("context")
    value = context.get("effective_limit") if isinstance(context, Mapping) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _raw_backend(raw_backends: Any, name: str) -> Mapping[str, Any]:
    """The file's own entry for *name* (a bare number is a name too)."""
    entries = raw_backends.items() if isinstance(raw_backends, Mapping) else ()
    return next((v for k, v in entries if not isinstance(k, bool) and str(k) == name and isinstance(v, Mapping)), {})


def _already_in_backends(entry: Mapping[str, Any], specs: Mapping[str, Any]) -> Any | None:
    """The saved machine in *specs* that *entry* describes, or ``None``."""
    provider = str(entry["provider"])
    canon_url = _canonical_url(str(entry["base_url"]))
    key_env = entry.get("api_key_env") or None
    wanted_model = str(entry.get("model") or "")
    for spec in specs.values():
        if spec.provider != provider:
            continue
        if _canonical_url(spec.base_url) != canon_url:
            continue
        if (spec.api_key_env or None) != key_env:
            continue
        if provider in _SERVER_NAMES_THE_MODEL:
            return spec
        spec_default = _default_backend_model(spec)
        if wanted_model == spec_default or (wanted_model and wanted_model in spec.models):
            return spec
    return None


def plan_change(
    path: str | os.PathLike[str],
    asked: ChangeRequest,
    *,
    running_section: Mapping[str, Any] | None = None,
) -> Plan:
    """The edit *asked* needs, verified against the file. Raises :class:`~prometheus.web.network.PersistError`
    (and, for a missing file, its subclass ``NoConfigFile``); the file is not touched."""
    from prometheus.context.budget import LEGACY_FALLBACK_LIMIT
    from prometheus.providers.backend_settings import edit_backends_yaml
    from prometheus.providers.backends import KEYED_PROVIDERS, BackendSpec
    from prometheus.providers.registry import provider_base_url

    table = cloud_table()
    target, original, document = read_config_text(path)
    section = document.get("model")
    if section is None:
        section = {}
    if not isinstance(section, dict):
        raise PersistError(f"{target} has a model section that is not a mapping; not touching it")

    raw_backends = document.get("backends")
    if raw_backends is not None and not isinstance(raw_backends, Mapping):
        raise PersistError(f"{target} has a backends section that is not a mapping; not touching it")

    specs = saved_backends(document)
    current = describe(section)["provider"]

    # First: if switching away from own hardware that is not yet in `backends:`, save it as `home` (or `home_2`, …)
    # so there is always a way back.
    working_text = original
    working_doc: dict[str, Any] = copy.deepcopy(document)
    auto_saved_spec: BackendSpec | None = None
    carried_key: tuple[str, str] | None = None

    candidate_source: Mapping[str, Any] | None = None
    if not _is_cloud(current):
        candidate_source = section
    elif running_section is not None and not _is_cloud(describe(running_section)["provider"]):
        candidate_source = running_section

    if candidate_source is not None:
        auto_entry = _build_auto_save_entry(candidate_source)
        auto_name = _next_free_home_name(raw_backends, avoid=asked.backend)
        inline_key = str(candidate_source.get("api_key") or "").strip()
        if auto_entry is not None and inline_key and auto_entry["provider"] in KEYED_PROVIDERS:
            # A key written into the file itself is blanked by the switch: it moves to the env file with the machine.
            auto_name, carried_key = _carry_inline_key(
                auto_entry, inline_key, specs, raw_backends, original, avoid=asked.backend)
        # The window its owner set goes with it: ``context.effective_limit`` is about to hold the next model's.
        limit = _own_limit(document) if not _is_cloud(current) else None
        known = _already_in_backends(auto_entry, specs) if auto_entry is not None else None
        if known is not None and limit and not known.context_limit and known.name != asked.backend:
            entry = {k: v for k, v in _raw_backend(raw_backends, known.name).items() if v is not None}
            try:
                working_text, _ = edit_backends_yaml(
                    original, document, known.name, {**entry, "context_limit": limit}, target)
            except PersistError:
                # An entry this editor cannot rewrite (one shared through a YAML anchor): the switch matters more.
                logger.info("model: the window of saved machine %s was not written: its entry cannot be edited", known.name)
            else:
                working_doc = yaml.safe_load(working_text)
                auto_saved_spec = replace(known, context_limit=limit)
        if auto_entry is not None and known is None:
            if limit:
                auto_entry["context_limit"] = limit
            # Only auto-save if this request actually switches away from that own-hardware endpoint.
            switching_away = True
            if asked.backend is not None:
                target_spec = specs.get(asked.backend)
                if (
                    target_spec is not None
                    and target_spec.provider == auto_entry["provider"]
                    and _canonical_url(target_spec.base_url) == _canonical_url(str(auto_entry["base_url"]))
                    and (target_spec.api_key_env or None) == (auto_entry.get("api_key_env") or None)
                ):
                    switching_away = False
            if switching_away:
                working_text, _ = edit_backends_yaml(original, document, auto_name, auto_entry, target)
                reparsed = yaml.safe_load(working_text)
                if not isinstance(reparsed, dict):
                    raise PersistError(f"{target}: backends edit did not reparse as a mapping")
                working_doc = reparsed
                auto_model = auto_entry.get("model")
                auto_saved_spec = BackendSpec(
                    name=auto_name,
                    provider=str(auto_entry["provider"]),
                    base_url=str(auto_entry["base_url"]),
                    model=auto_model,
                    models=(auto_model,) if auto_model else (),
                    context_limit=auto_entry.get("context_limit"),
                    is_primary=False,
                    api_key_env=auto_entry.get("api_key_env"),
                    saved_models=None,
                    thinking=auto_entry.get("thinking"),
                )

    edits: list[tuple[tuple[str, ...], Any]] = []

    if asked.backend is not None:
        spec = specs.get(asked.backend)
        if spec is None:
            raise ModelRefusal(
                400,
                UNKNOWN_BACKEND,
                f"no saved machine is named {asked.backend!r}; check GET /api/backends",
            )
        target_provider = spec.provider
        target_url = spec.base_url
        target_key_env = spec.api_key_env or ""
        if target_provider in _SERVER_NAMES_THE_MODEL:
            target_model = asked.model if asked.model is not None else (spec.model or "")
        else:
            target_model = asked.model if asked.model is not None else _default_backend_model(spec)

        switched = (
            target_provider != current
            or provider_base_url(current, section.get("base_url")) != target_url
            or str(section.get("api_key_env") or "") != target_key_env
        )
        if section.get("provider") != target_provider:
            edits.append((("model", "provider"), target_provider))
        if section.get("base_url") != target_url:
            edits.append((("model", "base_url"), target_url))
        if target_key_env:
            if section.get("api_key_env") != target_key_env:
                edits.append((("model", "api_key_env"), target_key_env))
        elif section.get("api_key_env") not in (None, ""):
            edits.append((("model", "api_key_env"), ""))

        current_model_val = section.get("model")
        if target_model:
            if current_model_val != target_model:
                edits.append((("model", "model"), target_model))
        elif current_model_val not in (None, ""):
            edits.append((("model", "model"), ""))

        for stale_key in ("api_key", "base_url_env"):
            if section.get(stale_key) not in (None, ""):
                edits.append((("model", stale_key), ""))
        # The machine's own setting, not the one of whatever ran before.
        if spec.thinking != written_setting(section):
            edits.append((("model", "thinking"), spec.thinking or "auto"))

        # Context budget: use the machine's explicit `context_limit` when configured; otherwise reset a cloud
        # provider's untouched default budget (or a previous machine's explicit `context_limit`) back to setup's
        # local fallback hint so an unreachable/unsized server never inherits a 100k+ cloud budget.
        raw_context = working_doc.get("context")
        old_limit = (raw_context if isinstance(raw_context, dict) else {}).get("effective_limit")
        if spec.context_limit is not None:
            if old_limit != spec.context_limit:
                edits.append((("context", "effective_limit"), spec.context_limit))
        elif switched:
            follows = False
            if _is_cloud(current):
                prior_cloud = table.get(current)
                follows = prior_cloud is not None and old_limit == prior_cloud[2]
            else:
                cur_addr = _canonical_url(running_address(section))
                follows = any(
                    s.context_limit is not None
                    and old_limit == s.context_limit
                    and s.provider == current
                    and _canonical_url(s.base_url) == cur_addr
                    for s in specs.values()
                )
            if follows and old_limit != LEGACY_FALLBACK_LIMIT:
                edits.append((("context", "effective_limit"), LEGACY_FALLBACK_LIMIT))

        expected = copy.deepcopy(working_doc)
        for keys, value in edits:
            _set_nested(expected, list(keys), value)
        updated = (
            _edit_text(working_text, [(list(keys), _literal(value)) for keys, value in edits])
            if edits
            else working_text
        )
        verify_edit(original, updated, expected, target, "model settings")

        after = expected.get("model") if isinstance(expected.get("model"), dict) else {}
        model_written = target_model if target_model != (current_model_val or "") else None
        return Plan(
            target=target,
            original=original,
            updated=updated,
            section=section,
            saved=describe(after),
            key_env=target_key_env,
            provider_changed=switched,
            model_written=model_written,
            custom_endpoint=False,
            target_address=target_url,
            selected_backend=spec.name,
            auto_saved_backend=auto_saved_spec,
            carried_key=carried_key if auto_saved_spec is not None else None,
        )

    assert asked.provider is not None
    switched = asked.provider != current
    standard_env, default_model, default_limit = table[asked.provider]

    if switched:
        edits.append((("model", "provider"), asked.provider))
        edits.append((("model", "api_key_env"), standard_env))
    model = asked.model if asked.model is not None else (default_model if switched else None)
    if model is not None and model != section.get("model"):
        edits.append((("model", "model"), model))

    # What the previous provider left that would be read as the new one's.
    stale = (("api_key", "base_url", "base_url_env", "thinking") if switched
             else (("api_key",) if asked.api_key else ()))
    for name in stale:
        if section.get(name) not in (None, ""):
            edits.append((("model", name), ""))

    if switched:                                       # the budget follows the provider, unless the owner tuned it
        raw_context = working_doc.get("context")
        old = (raw_context if isinstance(raw_context, dict) else {}).get("effective_limit")
        if _is_cloud(current):
            prior = table.get(current)
            follows = prior is not None and old == prior[2]
        else:
            follows = True                             # a local server's window is not a cloud provider's budget
        if follows and old != default_limit:
            edits.append((("context", "effective_limit"), default_limit))

    expected = copy.deepcopy(working_doc)
    for keys, value in edits:
        _set_nested(expected, list(keys), value)
    updated = (
        _edit_text(working_text, [(list(keys), _literal(value)) for keys, value in edits])
        if edits
        else working_text
    )
    verify_edit(original, updated, expected, target, "model settings")

    after = expected.get("model") if isinstance(expected.get("model"), dict) else {}
    return Plan(
        target=target,
        original=original,
        updated=updated,
        section=section,
        saved=describe(after),
        key_env=key_env_for(asked.provider, after) if not switched else standard_env,
        provider_changed=switched,
        model_written=model if (model is not None and model != section.get("model")) else None,
        custom_endpoint=not switched and bool(section.get("base_url") or section.get("base_url_env")),
        auto_saved_backend=auto_saved_spec,
        carried_key=carried_key if auto_saved_spec is not None else None,
    )


def pinned_refusal(asked: ChangeRequest, plan: Plan) -> ModelRefusal | None:
    """A refusal when saving this would be a lie because an environment variable outranks the file."""
    from prometheus.config.env_override import MODEL_URL_VARS

    pinned = pins()
    target_provider = plan.saved["provider"]
    if "provider" in pinned and pinned["provider"] != target_provider:
        return _overridden(PIN_PROVIDER, "provider")
    if "model" in pinned and plan.model_written is not None and plan.model_written != pinned["model"]:
        return _overridden(PIN_MODEL, "model")
    if asked.backend is not None and plan.target_address:
        for env_var, prov in MODEL_URL_VARS.items():
            if prov == target_provider and (env_url := os.environ.get(env_var, "").strip()):
                if _canonical_url(env_url) != _canonical_url(plan.target_address):
                    return _overridden(env_var, "address")
    return None


def _overridden(variable: str, what: str) -> ModelRefusal:
    return ModelRefusal(
        409, MODEL_OVERRIDDEN,
        f"the {what} is set by {variable} in the daemon's environment, which outranks the config file, so saving "
        "this would not change it. Change or remove it there and restart the daemon. Nothing was written",
        source=variable)
