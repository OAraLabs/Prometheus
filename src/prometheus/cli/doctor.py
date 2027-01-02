"""``oara doctor`` — first-line diagnostics for a Prometheus install.

Onboarding Phase 0, item 4: the :class:`prometheus.infra.doctor.Doctor`
class existed (daemon startup check + /doctor Telegram command) but had
no CLI entry point. This module gives it one, and adds the onboarding
checks a fresh install actually trips over:

- config found + parses (and WHICH config, per the documented search order)
- inference server reachable + model detected
- web port free / already served by Prometheus
- API token set (auth ENABLED vs OPEN)
- ~/.prometheus data dirs writable
- whisper available when voice is enabled
- a configured remote voice server (``stt.url`` / ``tts.url``) reachable

Output is human-readable ✓/✗ lines; the exit code is nonzero when any
check errors — "run oara doctor" is the eternal support answer.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import yaml

from prometheus.user_agent import with_user_agent
from prometheus.api.turn_errors import redact_url
from prometheus.config.api_token import TOKEN_FILE_ENV_VAR, ApiTokenFileError, resolve_api_token
from prometheus.config.defaults import config_search_paths
from prometheus.config.env_file import get_env_file_path, parse_env_file
from prometheus.config.paths import (
    get_config_dir,
    get_data_dir,
    get_logs_dir,
    get_workspace_dir,
)
from prometheus.infra.doctor import (
    ADVERTISED_TOOLS_ROW,
    DiagnosticCheck,
    always_loaded_case,
    check_pause,
    check_router,
    check_video_ingest,
    yaml_error_summary,
)
from prometheus.web.bind import (
    BindError,
    app_install_lan_guard,
    format_host_port,
    is_all_interfaces,
    resolve_bind,
)
from prometheus.web.loopback import is_loopback_address

import logging

log = logging.getLogger(__name__)

_SYMBOLS = {"ok": "✓", "error": "✗", "warning": "!", "info": "·"}


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------

def resolve_config_path(explicit: str | None = None) -> tuple[Path | None, list[Path]]:
    """Return ``(found_path_or_None, searched_paths)``.

    The candidate list comes from :func:`prometheus.config.defaults.config_search_paths`
    — the search order documented in the README and prometheus.yaml.default.
    This function keeps doctor's own contract on top of it: a ``None`` when
    nothing was found (doctor REPORTS absence rather than falling back), and
    the paths actually probed so the failure message can name them.

    ⚠ It used to inline its own ``parents[3]``. That was correct, and the
    identical expression in ``config/defaults.py`` was not — five hops instead
    of four, naming a file one directory above the repo root. Two independent
    hop counts is the shape that lets one of them be wrong for months; there is
    now one.
    """
    searched: list[Path] = []
    for candidate in config_search_paths(explicit):
        searched.append(candidate)
        if candidate.is_file():
            return candidate, searched
    return None, searched


# ---------------------------------------------------------------------------
# Individual checks (each returns a DiagnosticCheck)
# ---------------------------------------------------------------------------

def check_config(explicit: str | None = None) -> tuple[DiagnosticCheck, dict[str, Any]]:
    """Config exists and parses. Returns (check, parsed_config_or_{})."""
    path, searched = resolve_config_path(explicit)
    if path is None:
        return DiagnosticCheck(
            name="Config", category="platform", status="error",
            message="no prometheus.yaml found (searched: "
                    + ", ".join(str(p) for p in searched) + ")",
            fix="Run `oara setup` to create one.",
        ), {}
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        return DiagnosticCheck(
            name="Config", category="platform", status="error",
            message=f"{path} has a YAML parse error: {yaml_error_summary(exc)}",
            fix=f"Fix the syntax in {path}, or re-run `oara setup`.",
        ), {}
    if not isinstance(config, dict):
        return DiagnosticCheck(
            name="Config", category="platform", status="error",
            message=f"{path} does not contain a YAML mapping",
            fix="Re-run `oara setup` to regenerate it.",
        ), {}
    return DiagnosticCheck(
        name="Config", category="platform", status="ok",
        message=f"loaded {path}",
    ), config


#: What an ``api_key_env`` VALUE must look like to be printable: an
#: environment-variable NAME. Letters, digits and underscores, starting with a
#: letter or underscore, at most 31 characters.
#:
#: The bound is chosen from the tree, not from taste: of the 71 env-var names
#: this codebase actually reads, the longest is 30
#: (``PROMETHEUS_TELEGRAM_TOKEN_FILE``), so 31 accepts every one of them — while
#: rejecting the credential shapes it exists to catch. Most are separated by a
#: length gap or by a character the class does not allow at all (``AIza…`` 39,
#: ``ghp_…`` 40, ``sk-…`` 51, the dot in Google's newer ``AQ.…`` keys, a JWT's
#: dots), but a 32-character alphanumeric key
#: — Mistral's shape, no prefix, no separator — is made ENTIRELY of characters
#: that are legal in a variable name, so length is the only thing standing
#: between it and the output. That is why the cap is 31 and not 32.
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,30}")

#: Printed INSTEAD of a value that failed the shape test. It names the field so
#: the row is still actionable, and says what to do about it, because the
#: operator's next question is "then what do I put there".
_API_KEY_ENV_NOT_A_NAME = (
    "api_key_env (value not shown: it doesn't look like a variable name; "
    "put the variable's NAME here, not the key)"
)


def _api_key_env_fix(provider: str, env_path: Any) -> str:
    """The unset-branch fix line for a REFUSED ``api_key_env`` value.

    Its own imperative sentence, not the refusal string dropped into the normal
    ``Export {name} or add it to …`` template. Substituting there produced
    "Export api_key_env (value not shown: it doesn't look like a variable name;
    put the variable's NAME here, not the key) or add it to …" — an instruction
    to export a sentence, on the line an already-confused operator reads first.

    It names a correct example for the provider in question rather than a
    generic one, because "put the NAME here" is much easier to act on next to a
    name that belongs to the provider you actually configured.
    """
    from prometheus.providers.registry import CLOUD_DEFAULTS
    example = CLOUD_DEFAULTS.get(provider, {}).get("default_env") or "PROVIDER_API_KEY"
    return (f"Set api_key_env to the NAME of the environment variable that holds "
            f"the key (for example {example}), then export that variable or add "
            f"it to {env_path}.")


def _display_api_key_env(key_env: str) -> str:
    """How ``api_key_env`` may be shown — the name, or an explanation.

    The field holds a variable NAME, and the cloud rows print it in two places
    (the message and, when no key was found, the fix). Nothing validates which
    of ``api_key`` and ``api_key_env`` a config meant, and they sit next to each
    other in the file, so pasting the KEY into ``api_key_env`` is an easy slip —
    and doctor then published the credential twice, to stdout, which
    ``install_log_redaction`` does not cover.

    This is a SHAPE test, not a secret test: it cannot tell a key from a name,
    only whether a string is plausible as a name. That leaves one known false
    negative — an AWS access-key ID (``AKIA`` + 16 alphanumerics, 20 chars)
    passes, since it is indistinguishable from a short variable name. Accepted
    deliberately: tightening until that fails would also start rejecting real
    names, and the value this row protects is a provider API key.

    Returns ``""`` for an empty value so callers keep their own unset fallbacks,
    which are already worded per site.
    """
    if not key_env:
        return ""
    if _ENV_NAME_RE.fullmatch(key_env):
        return key_env
    return _API_KEY_ENV_NOT_A_NAME


def _cloud_key_source(
    model_cfg: dict[str, Any],
    provider: str,
    cloud_defaults: dict[str, Any],
) -> tuple[str, str | None]:
    """Which variable holds the key, and where it was actually found.

    Answers the SAME question `providers.registry._resolve_api_key` answers at
    boot, in the same order, because a doctor that disagrees with the daemon is
    worse than no doctor. Two disagreements existed:

    * the daemon reads the env file (systemd loads it via ``EnvironmentFile=``,
      and ``oara daemon`` calls ``load_env_file()``); doctor read only
      ``os.environ``, so a correctly-installed key reported as "not set" to
      anyone running ``oara doctor`` from a plain shell — the exact first-run
      moment this command exists for;
    * ``api_key_env`` is optional — absent, the registry falls back to the
      provider's ``default_env``. Doctor required it, so a config written by
      the cloud fast path reported ``<api_key_env unset>`` while the daemon
      started fine.

    Returns ``(variable_name, source)`` where source is ``"environment"``,
    ``"env file"``, ``"config"`` or ``None`` when the key is nowhere.
    """
    if model_cfg.get("api_key", ""):
        return model_cfg.get("api_key_env", "") or "api_key", "config"
    key_env = str(
        model_cfg.get("api_key_env", "")
        or cloud_defaults.get(provider, {}).get("default_env", "")
    )
    if not key_env:
        return "", None
    if os.environ.get(key_env):
        return key_env, "environment"
    if parse_env_file().get(key_env):
        return key_env, "env file"
    return key_env, None


def check_inference(config: dict[str, Any], timeout: float = 5.0) -> tuple[DiagnosticCheck, DiagnosticCheck]:
    """Inference server reachable + a model detected. Returns two checks."""
    model_cfg = config.get("model", {}) or {}
    provider = model_cfg.get("provider", "llama_cpp")

    from prometheus.providers.registry import CLOUD_DEFAULTS, ProviderRegistry
    if ProviderRegistry.is_cloud(provider):
        key_env, source = _cloud_key_source(model_cfg, provider, CLOUD_DEFAULTS)
        has_key = source is not None
        # Display-only gate: key_env is a NAME field, and a key pasted into it
        # must not be echoed back (see _display_api_key_env). The lookups inside
        # _cloud_key_source already used the real value, so this changes what is
        # SHOWN and nothing about whether a key was found.
        shown_key_env = _display_api_key_env(key_env)
        # "$" is a variable REFERENCE, so it goes in front of a name only. On
        # the refusal string it would read "$api_key_env (value not shown…)" —
        # the shape of a variable that does not exist, which is the opposite of
        # the point. The refusal is the whole display unit, and it is too long to
        # sit inside the "(key … set)" clause without nesting parentheses around
        # the word "set", so a refused value moves it to the end instead.
        refused = shown_key_env == _API_KEY_ENV_NOT_A_NAME
        if has_key:
            msg = (f"cloud provider {provider} (key set — {source}; "
                   f"{_API_KEY_ENV_NOT_A_NAME})" if refused else
                   f"cloud provider {provider} (key ${shown_key_env} set — {source})")
        else:
            where = _API_KEY_ENV_NOT_A_NAME if refused else (
                f"${shown_key_env}" if shown_key_env else "<api_key_env unset>")
            msg = (f"cloud provider {provider} but {where} is set neither in "
                   f"the environment nor in {get_env_file_path()}")
        if has_key:
            fix = None
        elif refused:
            # Not the normal "Export <name>" template with the refusal dropped
            # into it — that reads as an instruction to export a sentence.
            fix = _api_key_env_fix(provider, get_env_file_path())
        else:
            fix = (f"Export {shown_key_env or 'the provider API key'} "
                   f"or add it to {get_env_file_path()}.")
        reach = DiagnosticCheck(
            name="Inference", category="connectivity",
            status="ok" if has_key else "error",
            message=msg,
            fix=fix,
        )
        model = DiagnosticCheck(
            name="Model", category="model", status="ok" if model_cfg.get("model") else "warning",
            message=f"configured: {model_cfg.get('model') or '(none)'}",
            fix=None if model_cfg.get("model") else "Set model.model in prometheus.yaml.",
        )
        return reach, model

    # base_url is used for the REQUEST as written — userinfo included, since
    # httpx turns ``user:pass@`` into a Basic auth header. Only what is
    # DISPLAYED goes through redact_url below.
    from prometheus.providers.openai_compat import models_url
    from prometheus.providers.registry import local_server_headers, resolve_model_base_url

    base_url = resolve_model_base_url(model_cfg)
    try:
        # A server started with a key (llama.cpp's --api-key) answers only with it.
        headers = local_server_headers(model_cfg)
    except ValueError as exc:
        reach = DiagnosticCheck(
            name="Inference", category="connectivity", status="error",
            message=f"{provider} at {redact_url(base_url)}: {exc}",
            fix=f"Add the key to {get_env_file_path()}, or clear model.api_key_env if the server takes none.",
        )
        model = DiagnosticCheck(
            name="Model", category="model", status="error",
            message="no model detected (the server's key is not set)",
            fix=None,
        )
        return reach, model
    detected: list[str] = []
    error: str | None = None
    try:
        from prometheus.providers.openrouter_attribution import with_openrouter_attribution

        resp = httpx.get(models_url(base_url), timeout=timeout, headers=with_user_agent(with_openrouter_attribution(base_url, headers)))
        resp.raise_for_status()
        detected = [str(m.get("id", "")) for m in resp.json().get("data", [])]
    except Exception as exc:
        error = str(exc)
        if provider == "ollama":
            try:
                resp = httpx.get(f"{base_url}/api/tags", timeout=timeout, headers=with_user_agent())
                resp.raise_for_status()
                detected = [str(m.get("name", "")) for m in resp.json().get("models", [])]
                error = None
            except Exception as exc2:
                error = str(exc2)

    if error is not None:
        reach = DiagnosticCheck(
            name="Inference", category="connectivity", status="error",
            message=f"{provider} not responding at {redact_url(base_url)}",
            fix="Start the inference server (or fix model.base_url), "
                "then re-run `oara doctor`.",
        )
        model = DiagnosticCheck(
            name="Model", category="model", status="error",
            message="no model detected (server unreachable)",
            fix="Load a model in llama.cpp / ollama.",
        )
        return reach, model

    reach = DiagnosticCheck(
        name="Inference", category="connectivity", status="ok",
        message=f"{provider} reachable at {redact_url(base_url)}",
    )
    if detected and detected[0]:
        model = DiagnosticCheck(
            name="Model", category="model", status="ok",
            message=f"detected: {detected[0]}"
                    + (f" (+{len(detected) - 1} more)" if len(detected) > 1 else ""),
        )
    else:
        model = DiagnosticCheck(
            name="Model", category="model", status="error",
            message="server reachable but no model loaded",
            fix="Load a model (e.g. `ollama pull <model>` or restart "
                "llama-server with -m <model>.gguf).",
        )
    return reach, model


def check_web_port(config: dict[str, Any], timeout: float = 3.0) -> DiagnosticCheck:
    """Web enabled → is the API port free, or already served by Prometheus?"""
    web_cfg = config.get("web", {}) or {}
    if not web_cfg.get("enabled", False):
        return DiagnosticCheck(
            name="Web", category="connectivity", status="warning",
            message="web.enabled is false — Beacon/REST API is OFF",
            fix="Set web.enabled: true (the setup wizard now does this by default).",
        )
    port = int(web_cfg.get("api_port", 8005))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        listening = sock.connect_ex(("127.0.0.1", port)) == 0
    if not listening:
        return DiagnosticCheck(
            name="Web", category="connectivity", status="ok",
            message=f"port {port} free (daemon not running — web API will bind on start)",
        )
    try:
        resp = httpx.get(f"http://127.0.0.1:{port}/api/status", timeout=timeout)
        if resp.status_code in (200, 401):
            suffix = " (auth required)" if resp.status_code == 401 else ""
            return DiagnosticCheck(
                name="Web", category="connectivity", status="ok",
                message=f"Prometheus web API serving on :{port}{suffix}",
            )
    except Exception:
        pass
    return DiagnosticCheck(
        name="Web", category="connectivity", status="error",
        message=f"port {port} is in use by something that isn't Prometheus",
        fix=f"Free port {port} or change web.api_port in prometheus.yaml.",
    )


def _lan_at_next_boot(config: Mapping[str, Any], address: str) -> Any:
    """What the daemon's next boot does with the home network on *address*: ``web/tls.decide_lan``, the call
    the boot makes, with the certificate predicted the way the boot makes it. The boot makes the instance key if
    there is none, then the certificate over it; only a key that is there and cannot be read leaves no
    certificate. The Web bind and Home network rows both read this, so they cannot disagree about TLS.
    """
    from prometheus.config.instance_key import INSTANCE_KEY_FILENAME
    from prometheus.config.paths import node_dir_path
    from prometheus.web.tls import decide_lan, tls_ready

    key = node_dir_path() / INSTANCE_KEY_FILENAME
    return decide_lan(config, address, cert_ok=tls_ready() or not key.exists())


def check_web_bind(
    config: dict[str, Any], *, env: Mapping[str, str] | None = None,
) -> DiagnosticCheck | None:
    """Which interface will the web API listen on, and is that plain HTTP on all of them?

    Resolves ``PROMETHEUS_WEB_BIND`` > ``web.bind`` > the default exactly as the
    daemon does (:func:`prometheus.web.bind.resolve_bind`, then the Mac app's
    :func:`~prometheus.web.bind.app_install_lan_guard`). It cannot see a
    ``--bind`` flag given to a daemon that is already running, so the warning
    says what the CONFIGURATION asks for and notes that a flag overrides it.
    Returns ``None`` when the web API is off (the Web row already says so).
    """
    web_cfg = config.get("web", {}) or {}
    if not web_cfg.get("enabled", False):
        return None
    try:
        resolved = resolve_bind(config, env=env)
    except BindError as exc:
        return DiagnosticCheck(
            name="Web bind", category="connectivity", status="error",
            message=f"{exc} The daemon will refuse to start.",
            fix="Set web.bind to an IPv4/IPv6 address or localhost, or remove it "
                "(and check PROMETHEUS_WEB_BIND).",
        )
    guarded = app_install_lan_guard(resolved, config, env=env, quiet=True)
    if guarded != resolved:
        return DiagnosticCheck(
            name="Web bind", category="connectivity", status="ok",
            message=f"web API listens on {guarded.address} — this machine only: {resolved.describe()} asks for "
                    "the network, and on the Mac app plain HTTP stays on this Mac unless network.home_network "
                    "(TLS on the home network) or network.allow_plaintext_lan (plain HTTP, by choice) is on",
        )
    from prometheus.web.tls import LOOPBACK

    lan = _lan_at_next_boot(config, resolved.address)
    if lan.plan is not None:
        return DiagnosticCheck(
            name="Web bind", category="connectivity", status="ok",
            message=f"home network over TLS: the web API listens on "
                    f"{format_host_port(lan.plan.host, lan.plan.api_port)} (WebSocket port {lan.plan.ws_port}) "
                    f"over TLS, {resolved.describe()}; plain HTTP stays on {LOOPBACK} (this machine only)",
        )
    if lan.loopback_only:
        return DiagnosticCheck(
            name="Web bind", category="connectivity", status="ok",
            message=f"web API listens on {LOOPBACK} only — this machine only: network.home_network asks for "
                    f"{resolved.describe()}, and with no TLS nothing is served there (see the Home network row)",
        )
    address = resolved.address
    if is_all_interfaces(address):
        if resolved.source == "default":
            # Nobody chose this: web.bind is unset (a deployment that predates the
            # loopback default for new installs) and --bind/the environment did not ask.
            return DiagnosticCheck(
                name="Web bind", category="connectivity", status="warning",
                message=f"web.bind is not set, so the web API will listen on all interfaces "
                        f"({address}) over plain HTTP (no TLS) — anyone who can reach this "
                        "machine's network address can reach it; the bearer token is the only "
                        "access control (a daemon started with --bind overrides this)",
                fix="Set web.bind: 127.0.0.1 in prometheus.yaml to listen on this machine "
                    "only, or a specific interface address (a tailnet address, say) to narrow "
                    "it; set web.bind: 0.0.0.0 to keep every interface on purpose.",
            )
        # Somebody asked for every interface: that is a decision, not a finding. Still say
        # what it is, so the row never reads as if the exposure were smaller than it is.
        return DiagnosticCheck(
            name="Web bind", category="connectivity", status="ok",
            message=f"web API listens on all interfaces, {resolved.describe()}, over plain "
                    "HTTP (no TLS) — anyone who can reach this machine's network address "
                    "can reach it; the bearer token is the only access control",
        )
    if is_loopback_address(address):
        return DiagnosticCheck(
            name="Web bind", category="connectivity", status="ok",
            message=f"web API listens on {address} — this machine only "
                    f"(from {resolved.source})",
        )
    return DiagnosticCheck(
        name="Web bind", category="connectivity", status="ok",
        message=f"web API listens on {address} only, over plain HTTP (no TLS) "
                f"(from {resolved.source})",
    )


def check_token(config: dict[str, Any]) -> DiagnosticCheck:
    """API token configured?"""
    try:
        token, source = resolve_api_token(config)
    except ApiTokenFileError as exc:
        return DiagnosticCheck(
            name="API token", category="connectivity", status="error",
            message=str(exc),
            fix=f"Put the token in the file {TOKEN_FILE_ENV_VAR} names, or unset it.",
        )
    if token:
        return DiagnosticCheck(
            name="API token", category="connectivity", status="ok",
            message=f"web auth ENABLED (token from {source})",
        )
    return DiagnosticCheck(
        name="API token", category="connectivity", status="warning",
        message="web auth OPEN — no PROMETHEUS_API_TOKEN set",
        fix="Run `oara token rotate` (the daemon also mints one "
            "automatically on first start with web enabled).",
    )


def check_token_location(config: dict[str, Any]) -> DiagnosticCheck:
    """Is the API token somewhere a floored shell can still read it?

    ``check_token`` says whether there is a token; this says where it sits. ``web.api_token`` in prometheus.yaml,
    a ``PROMETHEUS_API_TOKEN_FILE`` outside ``~/.config/*/*env`` and a moved env file all leave it readable by
    the agent's shell even with the read floor on — and the token reaches every authenticated route. Without
    an active read floor every place is readable alike, so the row says that instead of judging.
    """
    from prometheus.config.api_token import read_floor_is_active, token_location_fix, token_location_warning

    name = "API token location"
    try:
        active = read_floor_is_active(config)
    except Exception as exc:  # noqa: BLE001 — a doctor row, never a doctor crash
        return DiagnosticCheck(name=name, category="connectivity", status="info",
                               message=f"not checked: the bash read floor could not be probed ({exc})")
    if not active:
        return DiagnosticCheck(
            name=name, category="connectivity", status="info",
            message="not judged: the bash read floor is not active, so the shell can read every place a token "
                    "could be (see the Bash read floor row)",
        )
    message = token_location_warning(config, read_floor_active=True)
    if message:
        return DiagnosticCheck(name=name, category="connectivity", status="warning", message=message,
                               fix=token_location_fix())
    return DiagnosticCheck(name=name, category="connectivity", status="ok",
                           message="the token is only where the bash read floor keeps the shell out")


def check_dirs_writable() -> DiagnosticCheck:
    """~/.prometheus (or $PROMETHEUS_CONFIG_DIR) data dirs writable?"""
    failures: list[str] = []
    for label, path in (
        ("config", get_config_dir()),
        ("data", get_data_dir()),
        ("logs", get_logs_dir()),
        ("workspace", get_workspace_dir()),
    ):
        probe = path / f".doctor-probe-{uuid.uuid4().hex[:8]}"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError:
            failures.append(f"{label} ({path})")
    if failures:
        return DiagnosticCheck(
            name="Data dirs", category="platform", status="error",
            message="not writable: " + ", ".join(failures),
            fix="Fix ownership/permissions on the listed directories.",
        )
    return DiagnosticCheck(
        name="Data dirs", category="platform", status="ok",
        message=f"writable ({get_config_dir()})",
    )


def _env_or_env_file(name: str) -> str:
    """A gateway secret the daemon would see: process env, then env file.

    ``oara doctor`` usually runs in a shell that has NOT sourced
    ``~/.config/prometheus/env`` — but the daemon loads it, so a token
    that lives only there still counts as present.
    """
    value = os.environ.get(name, "")
    if value:
        return value
    try:
        from prometheus.config.env_file import get_env_file_path, parse_env_file
        return parse_env_file(get_env_file_path()).get(name, "")
    except Exception:
        return ""


def _library_installed(module: str) -> bool:
    """Importability probe without importing (no side effects)."""
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _gateway_check(
    label: str,
    *,
    enabled: bool,
    token_ok: bool,
    token_missing_msg: str,
    token_fix: str,
    library_module: str,
    library_label: str,
    library_fix: str,
) -> DiagnosticCheck:
    """One gateway's doctor line — the whisper-if-voice-enabled pattern:
    enabled-without-token = error with a fix hint; enabled-without-library
    = error suggesting the pip extra; disabled = info."""
    if not enabled:
        return DiagnosticCheck(
            name=label, category="connectivity", status="info",
            message="not enabled",
        )
    if not token_ok:
        return DiagnosticCheck(
            name=label, category="connectivity", status="error",
            message=token_missing_msg,
            fix=token_fix,
        )
    if not _library_installed(library_module):
        return DiagnosticCheck(
            name=label, category="connectivity", status="error",
            message=f"enabled with token(s) present, but {library_label} "
                    "is not installed",
            fix=library_fix,
        )
    return DiagnosticCheck(
        name=label, category="connectivity", status="ok",
        message=f"enabled — token present, {library_label} installed",
    )


def check_gateways(config: dict[str, Any]) -> list[DiagnosticCheck]:
    """SPRINT G3: per-gateway checks for Telegram, Slack, and Discord.

    Mirrors the daemon's construction blocks (daemon.py): the same
    config keys, the same env fallbacks, so what doctor reports is what
    the daemon would actually do.
    """
    gw = config.get("gateway", {}) or {}

    # Telegram — flat keys. This check is a DELIBERATE MIRROR of the daemon's
    # construction block, not an independent opinion: doctor exists to report
    # what the daemon would actually do, so when that default changes this one
    # changes with it. It read `default True` for the same reason it now reads
    # False — the daemon did.
    #
    # The daemon additionally REFUSES to start an enabled gateway whose
    # allowed_chat_ids is empty, so "enabled" here means enabled AND
    # allowlisted; reporting a gateway as up when the daemon would refuse it
    # is the failure this mirror exists to prevent (CROSS-CUTTING §12 — fix
    # the actor, then fix whatever writes down what it did).
    from prometheus.config.shipped_defaults import (
        resolve_allowed_chat_ids,
        resolve_telegram_enabled,
    )

    tg_token = gw.get("telegram_token", "") or _env_or_env_file(
        "PROMETHEUS_TELEGRAM_TOKEN")
    tg_flag = resolve_telegram_enabled(gw)
    tg_chat_ids = resolve_allowed_chat_ids(gw)
    telegram = _gateway_check(
        "Telegram gateway",
        # `enabled` is the operator's INTENT, deliberately — not "will it come
        # up". Folding the allowlist check in here would report an enabled
        # gateway as merely "not enabled", which is under-reporting: the
        # operator who turned it on and gets nothing needs to be told why, and
        # "not enabled" tells them the opposite of what they did. The
        # allowlist refusal is its own error line below.
        enabled=tg_flag,
        token_ok=bool(tg_token),
        token_missing_msg="enabled but no bot token (gateway.telegram_token "
                          "or PROMETHEUS_TELEGRAM_TOKEN)",
        token_fix="Get a token from @BotFather and add "
                  "PROMETHEUS_TELEGRAM_TOKEN to the env file — or run "
                  "`oara setup --gateway-only`.",
        library_module="telegram",
        library_label="python-telegram-bot",
        library_fix="pip install python-telegram-bot (a core dependency — "
                    "reinstall with `pip install oara-prometheus`).",
    )

    # The allowlist refusal, reported as its own failure rather than folded
    # into `enabled`. The daemon will NOT start an enabled Telegram gateway
    # whose allowed_chat_ids is empty — an empty allowlist used to mean "allow
    # every chat", which exposed an agent with shell access to anyone who
    # found the bot. Doctor exists to report what the daemon would actually
    # do, so it has to name this case; a gateway that is on, tokened, and
    # still refused is exactly the state an operator cannot diagnose alone.
    if tg_flag and tg_token and not tg_chat_ids and telegram.status == "ok":
        telegram = DiagnosticCheck(
            name="Telegram gateway", category="connectivity", status="error",
            message="enabled with a token, but gateway.allowed_chat_ids is "
                    "empty — the daemon refuses to start an unrestricted "
                    "Telegram gateway",
            fix="Add your chat id to gateway.allowed_chat_ids (get it from "
                "@userinfobot), or set gateway.telegram_enabled: false.",
        )

    # Slack — flat keys win over the nested gateway.slack.* form; needs
    # BOTH tokens (bot xoxb-... + app xapp-...).
    slack_nested = gw.get("slack") if isinstance(gw.get("slack"), dict) else {}
    slack_enabled = bool(
        gw.get("slack_enabled", False) or (slack_nested or {}).get("enabled", False)
    )
    slack_bot = (
        gw.get("slack_bot_token", "")
        or (slack_nested or {}).get("bot_token", "")
        or _env_or_env_file("PROMETHEUS_SLACK_BOT_TOKEN")
    )
    slack_app = (
        gw.get("slack_app_token", "")
        or (slack_nested or {}).get("app_token", "")
        or _env_or_env_file("PROMETHEUS_SLACK_APP_TOKEN")
    )
    missing_slack = [
        name for name, val in
        (("bot token (PROMETHEUS_SLACK_BOT_TOKEN)", slack_bot),
         ("app token (PROMETHEUS_SLACK_APP_TOKEN)", slack_app))
        if not val
    ]
    slack = _gateway_check(
        "Slack gateway",
        enabled=slack_enabled,
        token_ok=not missing_slack,
        token_missing_msg="enabled but missing " + " and ".join(
            missing_slack or ["tokens"]),
        token_fix="Slack needs BOTH tokens — create the app at "
                  "https://api.slack.com/apps (Socket Mode), then add "
                  "PROMETHEUS_SLACK_BOT_TOKEN and PROMETHEUS_SLACK_APP_TOKEN "
                  "to the env file.",
        library_module="slack_bolt",
        library_label="slack-bolt",
        library_fix="pip install 'oara-prometheus[slack]'",
    )

    # Discord — nested gateway.discord.* only (the shape the daemon reads).
    discord_nested = gw.get("discord") if isinstance(gw.get("discord"), dict) else {}
    discord_token = (
        (discord_nested or {}).get("token", "")
        or _env_or_env_file("PROMETHEUS_DISCORD_TOKEN")
    )
    discord = _gateway_check(
        "Discord gateway",
        enabled=bool((discord_nested or {}).get("enabled", False)),
        token_ok=bool(discord_token),
        token_missing_msg="enabled but no bot token (gateway.discord.token "
                          "or PROMETHEUS_DISCORD_TOKEN)",
        token_fix="Create a bot at https://discord.com/developers/applications "
                  "(enable the Message Content Intent) and add "
                  "PROMETHEUS_DISCORD_TOKEN to the env file.",
        library_module="discord",
        library_label="discord.py",
        library_fix="pip install 'oara-prometheus[discord]'",
    )
    return [telegram, slack, discord]


def check_approval_channel(config: dict[str, Any]) -> DiagnosticCheck:
    """Can anything answer an approval prompt? The same answer as the daemon's startup warning
    (permissions/approval_channel.py): ``approval_queue.enabled`` ships false, and without a queue every call that
    needs an approval is refused in seconds."""
    from prometheus.permissions.approval_channel import approval_channel_gap

    name = "Approval prompts"
    gap = approval_channel_gap(config)
    if gap is None:
        return DiagnosticCheck(name=name, category="connectivity", status="ok",
                               message="an approval can be answered (or this mode asks nothing)")
    return DiagnosticCheck(name=name, category="connectivity", status="warning", message=gap.message, fix=gap.fix)


def check_gateway_owners(config: dict[str, Any]) -> list[DiagnosticCheck]:
    """One row per enabled chat gateway with no owner named, saying what that means and which key to set.

    The owner is the only person who may approve tool calls or teach Prometheus from a chat; everyone else in an
    allowed chat may still chat. Same answer as the daemon's startup warning (gateway/owners.py).
    """
    from prometheus.gateway.owners import ownerless_gateways

    return [
        DiagnosticCheck(
            name=f"{gap.gateway} owner", category="connectivity", status="warning",
            message=gap.message, fix=gap.fix,
        )
        for gap in ownerless_gateways(config)
    ]


def check_advertised_tools(config: dict[str, Any]) -> DiagnosticCheck:
    """How many tools the model is actually OFFERED (FIRSTLIGHT FL-2u / A).

    Registered is not advertised (Standing-Principles §2d): the model
    receives ``schemas_for_run()``, not the registry. FL-2u's fix makes an
    absent ``always_loaded`` fall back to the shipped set, so this row
    should never read zero by accident — but an operator who writes
    ``always_loaded: []`` on purpose gets exactly what they asked for, and
    this is where that stays VISIBLE rather than being discovered as "the
    agent can't do anything".

    It also says whether that set FOLLOWS the shipped default or is PINNED by
    the config (``infra.doctor.always_loaded_case``, the same row the chat
    ``/doctor`` shows), and warns when a pinned list leaves out a shipped tool.
    """
    try:
        from prometheus.__main__ import create_tool_registry
        from prometheus.context.dynamic_tools import DynamicToolLoader

        deferred = (config.get("tools", {}) or {}).get("deferred_loading")
        # The REAL security section, not {}: create_tool_registry also wires
        # the process-wide shell floor (security/shell_floor.py), and a
        # registry built from an empty section would wire the shipped defaults
        # over the operator's in any process that later runs a model shell.
        from prometheus.memory.learning_switch import extraction_enabled

        registry = create_tool_registry(
            config.get("security") or {}, memory_extraction=extraction_enabled(config))
        loader = DynamicToolLoader(registry, deferred)
        # What a local (deferred) run offers: under local_catalog "stubs"
        # every tool, some as stubs; under "names" the always_loaded set.
        full, stubs = loader.offered_for_run(True)
        advertised = sorted(full + stubs)
        total = len(registry.list_tools())
    except Exception as exc:  # diagnostics must never crash the doctor
        return DiagnosticCheck(
            name=ADVERTISED_TOOLS_ROW, category="resources", status="warning",
            message=f"could not resolve the advertised set ({exc})",
            fix="Run `oara doctor --debug` and report this — the "
                "advertised set is what the model can actually call.",
        )

    if not advertised:
        return DiagnosticCheck(
            name=ADVERTISED_TOOLS_ROW, category="resources", status="error",
            message=f"NONE — 0 of {total} registered tools are offered to "
                    f"the model, so it cannot call anything",
            fix="Remove `tools.deferred_loading.always_loaded: []` from your "
                "config to get the shipped set, or list the tools you want "
                "advertised.",
        )
    case_status, case_text, case_fix = always_loaded_case(config)
    if stubs:
        return DiagnosticCheck(
            name=ADVERTISED_TOOLS_ROW, category="resources", status=case_status,
            message=f"{len(advertised)} of {total} registered offered to a local model "
                    f"({len(full)} with their full schema, {len(stubs)} as stubs) — {case_text}",
            fix=case_fix,
        )
    preview = ", ".join(advertised[:6])
    more = f" (+{len(advertised) - 6} more)" if len(advertised) > 6 else ""
    return DiagnosticCheck(
        name=ADVERTISED_TOOLS_ROW, category="resources", status=case_status,
        message=f"{len(advertised)} of {total} registered offered to the "
                f"model: {preview}{more} — {case_text}",
        fix=case_fix,
    )


#: The value types check_config_pins will print. Anything else — a mapping, a
#: list — is a SECTION, and a section can carry a credential under a key the
#: pin's own name never mentions.
_SCALAR_PIN_TYPES = (str, int, float, bool, type(None))


#: Credential-bearing config paths whose name is not a secret WORD at all.
#: ``authorization`` carries ``Bearer <key>`` and ``cookie`` a whole session
#: credential — neither word is secret-shaped on its own, because it means
#: nothing until you know what the header is for. Named explicitly rather than
#: inferred, so the addition is visible at review.
#:
#: ``proxy-authorization`` is NOT listed here: it is caught by the suffix rule
#: in _pinned_key_holds_a_secret, which is the right mechanism — it carries the
#: same credential as ``authorization`` under a prefix, and enumerating every
#: prefix a proxy vendor might choose would be a list that is wrong the day
#: someone writes a new one.
_EXTRA_SECRET_SEGMENTS = frozenset({"AUTHORIZATION", "COOKIE"})


def _pinned_key_holds_a_secret(dotted: str) -> bool:
    """Is this pinned config path a credential?

    Delegates to ``security.env_scrub.is_secret_name`` rather than writing a
    third opinion about what looks like a secret — that module's patterns are
    already built from the variable names this codebase ACTUALLY reads.

    It has to be applied PER SEGMENT, not to the whole dotted path.
    ``is_secret_name`` anchors TOKEN at ``^`` or ``_`` (deliberately: a bare
    substring took TOKENIZERS_PARALLELISM), and a DOT satisfies neither, so
    ``gateway.discord.token`` — the shape the Discord gateway actually uses —
    returns False as one string and True only when its segments are tested
    individually.

    Each segment is also NORMALISED before it is tested: hyphens to
    underscores, then upper-cased. ``is_secret_name``'s patterns are written
    for ENVIRONMENT-VARIABLE names, which are ``UPPER_SNAKE`` and use ``_`` as
    their only separator, so a pinned HTTP HEADER — ``gateway.headers.x-api-key``,
    the shape a reverse proxy or an Anthropic-style backend is configured with —
    did not match ``API_KEY``: a hyphen satisfies neither of the anchors that
    keep ``KEYBOARD`` out. Normalising is the same fix as splitting per segment,
    one level down: it converts the caller's spelling into the spelling the
    patterns were written for, WITHOUT widening the patterns themselves.

    That last part is deliberate. ``env_scrub.is_secret_name`` decides what to
    strip from a subprocess environment, where every input really is an
    upper-snake name — teaching it about hyphens there would change what every
    tool call inherits, to fix a leak that only exists in this row. So the
    normalisation lives HERE, at the caller that has hyphenated input.

    ``_EXTRA_SECRET_SEGMENTS`` covers the one shape normalisation cannot: a
    credential under a name that is not a secret word.
    """
    from prometheus.security.env_scrub import is_secret_name
    for seg in dotted.split("."):
        normalised = seg.replace("-", "_").upper()
        if normalised in _EXTRA_SECRET_SEGMENTS:
            return True
        # SUFFIX, not equality: proxy-authorization carries the same Basic
        # credential as authorization under a prefix, and any prefix a proxy or
        # a gateway chooses is still that header. Matching on the suffix is
        # fail-closed in the only direction that matters here — the cost of a
        # false positive is that the row withholds a value it could have shown,
        # while still naming the key and reporting the override, whereas a false
        # negative prints a credential to stdout. Plain endswith rather than
        # "_AUTHORIZATION" for the same reason: it also takes a hypothetical
        # unseparated spelling, which no real key uses but no real key is harmed
        # by either.
        if normalised.endswith("AUTHORIZATION"):
            return True
        if is_secret_name(normalised):
            return True
    return False


def check_config_pins() -> DiagnosticCheck:
    """Is anything pinned, and did it override the config file at boot?

    This check exists because the mechanism previously had NO operator
    surface: a pin silently restored `model.model: gemma4-26b` on every boot
    for six weeks while the backend served Qwen, and the only evidence was one
    WARNING in the journal. An operator asking "is anything pinned?" had to
    know the file existed in order to look for it.

    Always `config_pins`, never bare "pins" — Beacon uses "pin" for SKILL pins
    on an adjacent screen.
    """
    from prometheus.config.paths import get_config_dir
    from prometheus.daemon import (
        CONFIG_PIN_EFFECT, CONFIG_PINS_FILENAME, read_config_pins)

    pins_path = get_config_dir() / CONFIG_PINS_FILENAME
    pins = read_config_pins(pins_path)
    if not pins:
        return DiagnosticCheck(
            name="config_pins", category="platform", status="ok",
            message=f"none active (no {pins_path})",
        )

    # Compare against the config ON DISK. A pinned key whose file value
    # differs is the state that silently overrides an operator's edit, and it
    # is the state worth being loud about.
    cfg_path, _ = resolve_config_path()
    on_disk: dict[str, Any] = {}
    if cfg_path and cfg_path.is_file():
        try:
            import yaml
            with cfg_path.open(encoding="utf-8") as fh:
                on_disk = yaml.safe_load(fh) or {}
        except (OSError, yaml.YAMLError) as exc:
            # doctor's whole job is to report the truth about this file. An
            # unreadable config reported as an empty one makes every pin below
            # look un-overridden.
            #
            # yaml_error_summary, never the exception itself: str(YAMLError)
            # quotes the document (see yaml_error_summary), this is the file
            # that holds credentials inline, and log redaction matches whole
            # tokens, so a value quoted back as a tag passes straight through.
            # For an OSError the summary is its class name.
            log.error(
                "doctor: UNREADABLE — cannot read %s (%s); pin comparison "
                "below treats the on-disk config as EMPTY and is not reliable",
                cfg_path, yaml_error_summary(exc),
            )
            on_disk = {}

    overriding = []
    for dotted, expected in pins.items():
        val: Any = on_disk
        for part in str(dotted).split("."):
            val = val.get(part, {}) if isinstance(val, dict) else None
        if val and str(val) != str(expected):
            # Values are printed ONLY when both are plain scalars and the key
            # is not secret-named. A secret-named key's values ARE the secret:
            # both were rendered with !r, which printed a credential IN FULL
            # to stdout. And a mapping or a list is a SECTION: a pin file
            # written as nested YAML — `model:` with keys under it — pins the
            # whole `model` mapping, whose name is not secret-shaped while the
            # values on both sides carry api_key. Either way the operator
            # still learns the actionable part: WHICH pinned key is overriding
            # their edit, and that it is. Both files hold the values and they
            # can read either.
            if (isinstance(val, _SCALAR_PIN_TYPES)
                    and isinstance(expected, _SCALAR_PIN_TYPES)
                    and not _pinned_key_holds_a_secret(str(dotted))):
                overriding.append(f"{dotted}: file={val!r} pinned={expected!r}")
            else:
                overriding.append(f"{dotted}: file value differs (not shown)")

    listing = ", ".join(sorted(pins))
    if overriding:
        return DiagnosticCheck(
            name="config_pins", category="platform", status="warning",
            message=(
                f"{len(pins)} active ({listing}); "
                f"{len(overriding)} overriding the config file — "
                + "; ".join(overriding)
                + f". {CONFIG_PIN_EFFECT}"
            ),
            fix=(
                f"The running value comes from {pins_path}, not the config "
                "file. Edit the pin, or delete it to let the config win."
            ),
        )
    return DiagnosticCheck(
        name="config_pins", category="platform", status="ok",
        message=f"{len(pins)} active ({listing}); config file agrees",
    )


def check_coding_sandbox(config: dict[str, Any]) -> DiagnosticCheck:
    """Which sandbox backend coding runs use, and whether it can start.

    ``create_sandbox()`` RAISES rather than silently degrading when the
    requested backend is unavailable, which is the right behaviour — but it
    raises at the moment a coding run starts, so an operator who selects
    ``bwrap`` or ``docker`` learns it is unusable only once they try to use
    it. Both carry a system dependency nothing else announces: bubblewrap is
    not a Python package, and Docker needs a reachable daemon.

    This reports the backend AND its availability, so the answer arrives at
    ``doctor`` time rather than mid-run.
    """
    coding = config.get("coding", {}) or {}
    backend = str(coding.get("sandbox_type", "process")).strip().lower()

    # Severity deliberately does NOT consult `coding.enabled`. That key is
    # documented in prometheus.yaml.default and defaults to false, but NOTHING
    # READS IT — `run_coding_task()` builds a sandbox regardless, so a coding
    # run can start whatever the flag says. Gating this row on it would report
    # "nothing invokes this yet" about a backend that is one command away from
    # failing, which is the sort of reassuring-but-false line doctor exists to
    # prevent.
    if backend == "process":
        # Available everywhere — but "available" is not "contains". Stating
        # the limit here is the whole point: ProcessSandbox confines the file
        # tools and nothing else, and a one-line shell redirect leaves it.
        return DiagnosticCheck(
            name="Coding sandbox", category="resources", status="ok",
            message="backend 'process' — confines file tools only, "
                    "a shell redirect escapes it",
        )

    detail: str
    available: bool
    if backend == "bwrap":
        try:
            from prometheus.coding.sandbox import BwrapSandbox

            if not BwrapSandbox.is_available():
                available, detail = False, (
                    "the bwrap binary is not on PATH (install bubblewrap)"
                )
            else:
                chk = BwrapSandbox.self_check()
                available = bool(chk.ok)
                detail = "namespace check passed" if chk.ok else chk.detail
        except Exception as exc:
            available, detail = False, f"could not be checked ({exc})"
    elif backend == "docker":
        try:
            from prometheus.coding.sandbox import docker_available

            available = docker_available()
            detail = ("Docker daemon reachable" if available
                      else "no reachable Docker daemon")
        except Exception as exc:
            available, detail = False, f"could not be checked ({exc})"
    else:
        return DiagnosticCheck(
            name="Coding sandbox", category="resources", status="error",
            message=f"unknown backend {backend!r}",
            fix="Set coding.sandbox_type to one of: process, bwrap, docker.",
        )

    if available:
        return DiagnosticCheck(
            name="Coding sandbox", category="resources", status="ok",
            message=f"backend {backend!r} — {detail}",
        )

    return DiagnosticCheck(
        name="Coding sandbox", category="resources", status="error",
        message=f"backend {backend!r} is NOT available — {detail}; "
                f"coding runs will fail to start",
        fix=f"Install/start the {backend} backend, or set "
            f"coding.sandbox_type: process — which starts anywhere but "
            f"confines file tools only.",
    )


def check_mounts_over_denied(home: str | None = None) -> DiagnosticCheck:
    """A folder the Mac shell floor denies writing that is a mount point. Seatbelt's denies are by path, so a
    volume mounted there replaces what they protect without a write under it (the floor refuses mounting from the
    agent's shell; this is the check that nothing got there another way)."""
    from prometheus.permissions import confinement as C

    found = C.mounts_over_denied(home)
    if found:
        # A warning, not an error: a folder kept on its own volume on purpose is a mount point too, and this process
        # has no record of how things were when the daemon started (the daemon logs a change since then at ERROR).
        return DiagnosticCheck(
            name="Mounts over denied folders", category="platform", status="warning",
            message=f"{len(found)} folder(s) the shell floor denies writing are a mount point: "
                    + ", ".join(found[:5]) + ". What is mounted there replaces what the floor protects; expected "
                    "only if you keep the folder on its own volume on purpose.",
            fix="If you did not put it there: unmount it (diskutil unmount <folder>, or hdiutil detach), then check "
                "what the folder holds, and look in the daemon log for 'became a MOUNT POINT'.",
        )
    return DiagnosticCheck(name="Mounts over denied folders", category="platform", status="ok",
                           message="no folder the shell floor denies writing is a mount point")


def check_bash_floors(config: dict[str, Any]) -> list[DiagnosticCheck]:
    """The two kernel floors around bash: asked for, and actually happening.

    ``check_coding_sandbox`` above reports the sandbox around CODING RUNS.
    Nothing reported the floor around the bash TOOL — the surface the model
    reaches on every turn — so an operator could read a clean doctor run and
    a config saying ``required`` while bash ran with no floor at all.

    Two rows rather than one, because they fail independently and the fixes
    are different: the read floor needs a root-loaded AppArmor profile, the
    write floor needs bubblewrap and a kernel that grants an unprivileged
    namespace.

    ``dark`` is the row that matters. "required but unavailable" announces
    itself — every bash call fails — but the write floor's ``auto`` running
    unconfined is silent by design, and this is where that gets said.
    """
    import sys
    from prometheus.config.shipped_defaults import resolve_workspace_root
    from prometheus.permissions import confinement as C

    sec = config.get("security", {}) or {}
    # resolve_workspace_root NEVER returns empty — it falls back to the
    # shipped root — so has_workspace is True on every real config and the
    # no-workspace row below is defensive, not expected. Passed anyway so
    # this does not silently become wrong if that resolver ever grows a
    # None path, which is the defect it was written to close.
    roots = resolve_workspace_root(sec)
    rep = C.floor_report(
        read_mode=sec.get("bash_confinement", "auto"),
        write_mode=sec.get("bash_write_confinement", "auto"),
        has_workspace=bool(roots),
    )

    def _row(name: str, block: dict, off_message: str, fix_when_missing: str
             ) -> DiagnosticCheck:
        state = block["state"]
        mode = block["mode"]
        detail = block["detail"]
        if state == C.STATE_OFF:
            # Not an error: off is a legitimate, documented choice. It is
            # still worth a line, because "no row" and "no floor" look
            # identical on a report and only one of them is true.
            return DiagnosticCheck(
                name=name, category="platform", status="info",
                message=f"mode 'off' — {off_message}",
            )
        if state == C.STATE_UNSUPPORTED:
            # "auto" on a platform with neither AppArmor nor sandbox-exec. INFO, not a
            # warning, and no fix: there is nothing to load, and a row nobody
            # can clear is how a report gets ignored. Said, not alarmed.
            return DiagnosticCheck(
                name=name, category="platform", status="info",
                message=f"mode {mode!r} — unsupported on this platform (neither "
                        f"AppArmor nor sandbox-exec). {off_message}",
            )
        if state == C.STATE_NO_WORKSPACE:
            return DiagnosticCheck(
                name=name, category="platform", status="warning",
                message=f"mode {mode!r} but no workspace root is configured — "
                        "there is no boundary to enforce",
                fix="Set security.workspace_root, or set the floor to 'off' "
                    "so the config stops implying a boundary that is absent.",
            )
        if state == C.STATE_ACTIVE:
            return DiagnosticCheck(
                name=name, category="platform", status="ok",
                message=f"mode {mode!r} — ACTIVE ({detail})",
            )
        if state == C.STATE_REFUSING:
            return DiagnosticCheck(
                name=name, category="platform", status="error",
                message=f"mode 'required' but UNAVAILABLE — {detail}. "
                        "Every bash call is being refused.",
                fix=fix_when_missing,
            )
        if state == C.STATE_DARK:
            # WARNING, not error, and the distinction is the mode's own
            # promise rather than the outcome. `auto` is documented as
            # "confine where the mechanism exists, run where it does not" —
            # a host that cannot provide it is that mode working as written,
            # not a broken install. `required` is the mode that promises
            # enforcement, and it fails loudly above.
            #
            # Erroring here made `doctor` exit nonzero on every host without
            # bubblewrap — macOS has no equivalent at all, and CI caught it
            # on a config that had opted into nothing: the SHIPPED default
            # asked for the floor, not the operator. A permanent red row
            # nobody can clear is how a report gets ignored, which costs
            # more than this row is worth.
            return DiagnosticCheck(
                name=name, category="platform", status="warning",
                message=f"mode {mode!r} but UNAVAILABLE — {detail}. "
                        "bash is running WITHOUT this floor.",
                fix=fix_when_missing,
            )
        return DiagnosticCheck(
            name=name, category="platform", status="warning",
            message=f"mode {mode!r} — state could not be determined ({detail})",
        )

    read_row = _row(
        "Bash read floor", rep["bash_read_floor"],
        "bash may read ~/.ssh, ~/.gnupg and credential env files; the "
        "denied_paths list covers the path-declaring tools only",
        f"Load the profile: sudo apparmor_parser -r -W "
        f"/etc/apparmor.d/{C.PROFILE} — or set security.bash_confinement: "
        f"off to run without it knowingly.",
    )
    write_fix = (
        "macOS has no bubblewrap equivalent — set "
        "security.bash_write_confinement: off to run without it knowingly."
        if sys.platform == "darwin"
        else "Install bubblewrap (sudo apt install bubblewrap) — or set "
        "security.bash_write_confinement: off to run without it knowingly."
    )
    write_row = _row(
        "Bash write floor", rep["bash_write_floor"],
        "bash may write anywhere on the filesystem with no approval — the "
        "outside-workspace check reads a tool's file_path, and bash has none",
        write_fix,
    )

    rows = [read_row, write_row]
    # Said once, on its own row, because it is the limit most likely to be
    # over-read from two green lines above. The floors reach every shell a
    # MODEL writes; the operator's own shells are deliberately left alone.
    if any(r.status == "ok" for r in rows):
        rows.append(DiagnosticCheck(
            name="Bash floor scope", category="platform", status="info",
            message="the floors wrap every shell a model writes — the bash "
                    "tool, background shell tasks and poll predicates, cron "
                    "jobs the model created, and coding runs. Not your own "
                    "cron jobs (no origin, or created through /api/cron) "
                    "and not command hooks: those run as before",
        ))
    if sys.platform == "darwin":
        rows.append(check_mounts_over_denied())
    return rows


def check_operator_hooks(config: dict[str, Any]) -> list[DiagnosticCheck]:
    """One row per hook under ``hooks:``, with what its command may see.

    Command hooks no longer inherit the daemon's environment: they get a
    minimal set plus the names in their ``env_allowlist``. A hook that relied
    on an inherited variable now runs without it, and this is where the
    operator sees exactly which names each hook still gets. No rows when no
    hooks are configured.
    """
    from prometheus.hooks.events import HookEvent
    from prometheus.hooks.executor import BASE_ENV_NAMES, BASE_ENV_PREFIXES, hook_label
    from prometheus.hooks.loader import load_hook_registry
    from prometheus.hooks.schemas import CommandHookDefinition

    try:
        registry = load_hook_registry(config.get("hooks", {}) or {})
    except Exception as exc:
        return [DiagnosticCheck(
            name="Hooks", category="platform", status="warning",
            message=f"could not read the hooks: section ({exc})",
        )]
    base = ", ".join([*BASE_ENV_NAMES, *(f"{p}*" for p in BASE_ENV_PREFIXES)])
    rows: list[DiagnosticCheck] = []
    for event in HookEvent:
        for position, hook in enumerate(registry.get(event), start=1):
            parts = [
                f"block_on_failure={str(hook.block_on_failure).lower()}",
                f"timeout {hook.timeout_seconds}s",
            ]
            if isinstance(hook, CommandHookDefinition):
                allow = ", ".join(hook.env_allowlist) or "none"
                parts.append(f"env: {base} + allowlist: {allow}")
            rows.append(DiagnosticCheck(
                name=f"Hook {hook_label(event, position, hook)}",
                category="platform", status="info",
                message="; ".join(parts),
            ))
    return rows


def check_trajectory_export(config: dict[str, Any]) -> DiagnosticCheck:
    """Is golden-trace capture actually accumulating anything?

    A subsystem that is off ON PURPOSE and one that is off BY ACCIDENT look
    identical from outside, and the only thing distinguishing them is a
    comment in a yaml file that nobody greps. This is the row that tells
    them apart — and it does so by reporting the CONSEQUENCE rather than the
    flag, because the flag alone cannot: "disabled" next to 0 stranded
    traces is a deliberate choice, "disabled" next to 1400 is a leak.

    Silence here is the failure mode worth catching. Nothing breaks when
    export is off; the traces simply never accumulate, and the cost is only
    visible much later as an absent training corpus.
    """
    cfg = config.get("trajectory_export", {}) or {}
    enabled = bool(cfg.get("enabled", True))
    out_dir = Path(
        str(cfg.get("output_dir", "~/.prometheus/trajectories/"))
    ).expanduser()

    # How many golden rows sit past the export cursor. Best-effort: this is
    # a diagnostic, so a missing DB reports "unknown" rather than failing.
    stranded: int | None = None
    import sqlite3  # module-scope so the handler below can name sqlite3.Error

    try:
        from prometheus.sentinel.golden_trace_exporter import WATERMARK_FILENAME

        watermark = 0
        wm_path = out_dir / WATERMARK_FILENAME
        if wm_path.exists():
            watermark = int(json.loads(wm_path.read_text())["last_rowid"])

        db = Path("~/.prometheus/telemetry.db").expanduser()
        if db.exists():
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                stranded = conn.execute(
                    "SELECT COUNT(*) FROM tool_calls"
                    " WHERE is_golden = 1 AND rowid > ?",
                    (watermark,),
                ).fetchone()[0]
            finally:
                conn.close()
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        # `None` renders as "unknown" downstream, which is already the honest
        # answer — but WHY it is unknown was unreadable. Narrowed and named:
        # an unexpected exception type now propagates instead of quietly
        # becoming a diagnostic that says "unknown" forever.
        log.warning(
            "doctor: stranded-trace count unavailable (%s: %s); reporting "
            "unknown", type(exc).__name__, exc,
        )
        stranded = None

    if not enabled:
        waiting = (
            "an unknown number of" if stranded is None else f"{stranded}"
        )
        # Deliberate and harmless vs deliberate and forgotten differ only by
        # this count, so it leads the message.
        status = "ok" if stranded == 0 else "warning"
        return DiagnosticCheck(
            name="Trajectory export", category="resources", status=status,
            message=f"DISABLED — {waiting} golden trace(s) recorded and not "
                    f"being exported",
            fix="Set `trajectory_export.enabled: true` to resume writing "
                "fine-tuning JSONL. Ignore this row if you do not intend to "
                "fine-tune — the traces stay in telemetry.db either way.",
        )

    files = len(list(out_dir.glob("*.jsonl"))) if out_dir.is_dir() else 0
    return DiagnosticCheck(
        name="Trajectory export", category="resources", status="ok",
        message=f"enabled — {files} export file(s) in {out_dir}, "
                f"{'unknown' if stranded is None else stranded} trace(s) "
                f"awaiting the next cycle",
    )


def check_memory_extraction(config: dict[str, Any]) -> DiagnosticCheck:
    """Is memory learned from chats? (``memory.extraction.enabled``)

    Either answer is a choice, so both are ``ok``; the row exists so the choice
    is visible without reading the config.
    """
    from prometheus.memory.learning_switch import extraction_enabled

    if extraction_enabled(config):
        return DiagnosticCheck(
            name="Memory extraction", category="resources", status="ok",
            message="on — facts are learned from chats into memory.db and the wiki, "
                    "and the model has the memory tool",
        )
    return DiagnosticCheck(
        name="Memory extraction", category="resources", status="ok",
        message="off (memory.extraction.enabled: false) — nothing is learned from "
                "chats; recall, /note and the memory editor still work",
    )


DEFAULT_ZERO_FACT_RUN_THRESHOLD = 10
DEFAULT_PARSE_FAILURE_ERROR_THRESHOLD = 2


def check_memory_extraction_yield(
    config: dict[str, Any],
    *,
    min_runs: int = DEFAULT_ZERO_FACT_RUN_THRESHOLD,
    min_parse_failures: int = DEFAULT_PARSE_FAILURE_ERROR_THRESHOLD,
    telemetry_db: Path | None = None,
    memory_db: Path | None = None,
    lcm_db: Path | None = None,
    junk_archive: Path | None = None,
) -> DiagnosticCheck:
    """Alarm when memory extraction has run N+ times with 0 new/refreshed facts.

    Catches silent extraction failures (e.g. a constrained grammar forcing
    tool-call JSON or a schema mismatch) where ``extract_memory_batch`` logs
    ``success`` in ``telemetry.db`` while ``memory.db`` receives zero new or
    re-mentioned rows.

    False-positive guards:
      - Counts both ``timestamp`` and ``last_mentioned`` (dedup re-mentions).
      - Stays quiet during legitimately quiet stretches (no new non-tombstoned
        user messages in ``lcm.db`` since the last fact activity).
      - Escalates to ``error`` only on repeated parse failures (``>= 2``) or
        a skipped poisoned batch, not a single transient parse hiccup.
      - Always reports the count of junk-filtered facts archived in
        ``memory-quarantine-archive.jsonl``.
    """
    import sqlite3

    from prometheus.config.paths import lcm_db_path
    from prometheus.memory.entity_validation import count_archived_junk_facts
    from prometheus.memory.learning_switch import extraction_enabled

    if not extraction_enabled(config):
        return DiagnosticCheck(
            name="Memory extraction yield", category="resources", status="info",
            message="memory extraction disabled — yield check skipped",
        )

    cfg_dir = get_config_dir()
    tdb = telemetry_db or (cfg_dir / "telemetry.db")
    mdb = memory_db or (cfg_dir / "memory.db")
    ldb = lcm_db if lcm_db is not None else lcm_db_path()
    jarch = junk_archive or (cfg_dir / "memory-quarantine-archive.jsonl")
    archived_junk = count_archived_junk_facts(jarch)
    junk_suffix = f"; {archived_junk} dropped fact(s) archived"

    if not tdb.exists():
        return DiagnosticCheck(
            name="Memory extraction yield", category="resources", status="ok",
            message=f"no extraction history yet{junk_suffix}",
        )

    try:
        tconn = sqlite3.connect(f"file:{tdb}?mode=ro", uri=True)
        try:
            has_runs = tconn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='subsystem_runs'"
            ).fetchone()
            if not has_runs:
                return DiagnosticCheck(
                    name="Memory extraction yield", category="resources", status="ok",
                    message=f"no extraction history yet{junk_suffix}",
                )
            runs = tconn.execute(
                "SELECT timestamp FROM subsystem_runs "
                "WHERE subsystem = 'memory_extractor' AND operation = 'extract_memory_batch' "
                "ORDER BY timestamp DESC LIMIT ?",
                (min_runs,),
            ).fetchall()
            window_floor = float(runs[-1][0]) if runs else 0.0
            pf_rows = tconn.execute(
                "SELECT summary_json FROM subsystem_runs "
                "WHERE subsystem = 'memory_extractor' "
                "  AND operation = 'parse_memory_batch' "
                "  AND outcome = 'failed' "
                "  AND timestamp >= ?",
                (window_floor,),
            ).fetchall()
            parse_failures = len(pf_rows)
            skipped_batches = 0
            systemic_holds = 0
            for (sj,) in pf_rows:
                if not sj:
                    continue
                try:
                    data = json.loads(sj)
                    if isinstance(data, dict):
                        if data.get("skipped"):
                            skipped_batches += 1
                        if data.get("systemic"):
                            systemic_holds += 1
                except ValueError:
                    pass
        finally:
            tconn.close()
    except (OSError, ValueError, sqlite3.Error) as exc:
        return DiagnosticCheck(
            name="Memory extraction yield", category="resources", status="warning",
            message=f"could not read telemetry.db ({type(exc).__name__}: {exc}){junk_suffix}",
        )

    if (
        len(runs) < min_runs
        and parse_failures < min_parse_failures
        and skipped_batches == 0
        and systemic_holds == 0
    ):
        transient = f"; {parse_failures} transient parse failure" if parse_failures else ""
        return DiagnosticCheck(
            name="Memory extraction yield", category="resources", status="ok",
            message=f"{len(runs)} extraction run(s) recorded (< {min_runs} threshold){transient}{junk_suffix}",
        )

    latest_activity_ts: float | None = None
    if mdb.exists():
        try:
            mconn = sqlite3.connect(f"file:{mdb}?mode=ro", uri=True)
            try:
                cols = {r[1] for r in mconn.execute("PRAGMA table_info(memories)")}
                if "timestamp" in cols:
                    ts_expr = (
                        "MAX(MAX(timestamp), MAX(COALESCE(last_mentioned, timestamp)))"
                        if "last_mentioned" in cols
                        else "MAX(timestamp)"
                    )
                    where = " WHERE COALESCE(manual, 0) = 0" if "manual" in cols else ""
                    row = mconn.execute(f"SELECT {ts_expr} FROM memories{where}").fetchone()  # noqa: S608
                    if row and row[0] is not None:
                        latest_activity_ts = float(row[0])
            finally:
                mconn.close()
        except (OSError, ValueError, sqlite3.Error) as exc:
            return DiagnosticCheck(
                name="Memory extraction yield", category="resources", status="warning",
                message=f"could not read memory.db ({type(exc).__name__}: {exc}){junk_suffix}",
            )

    # Check whether any non-tombstoned user messages actually arrived since the
    # last fact activity (a legitimately quiet stretch must not alarm).
    new_user_messages: int | None = None
    if ldb is not None and ldb.exists() and latest_activity_ts is not None:
        try:
            lconn = sqlite3.connect(f"file:{ldb}?mode=ro", uri=True)
            try:
                has_msgs = lconn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_messages'"
                ).fetchone()
                if has_msgs:
                    has_tomb = lconn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_tombstones'"
                    ).fetchone()
                    sql = "SELECT COUNT(*) FROM lcm_messages WHERE role = 'user' AND timestamp > ?"
                    if has_tomb:
                        sql += (
                            " AND NOT EXISTS (SELECT 1 FROM session_tombstones t "
                            "WHERE t.session_id = lcm_messages.session_id "
                            "AND t.deleted_at >= lcm_messages.timestamp)"
                        )
                    new_user_messages = int(lconn.execute(sql, (latest_activity_ts,)).fetchone()[0])
            finally:
                lconn.close()
        except (OSError, ValueError, sqlite3.Error):
            new_user_messages = None

    repeated_parse_failure = (
        parse_failures >= min_parse_failures or skipped_batches > 0 or systemic_holds > 0
    )
    zero_yield = (
        len(runs) >= min_runs
        and (latest_activity_ts is None or latest_activity_ts < window_floor)
        and (new_user_messages is None or new_user_messages > 0)
    )
    if zero_yield or repeated_parse_failure:
        status = "error" if repeated_parse_failure else "warning"
        parts: list[str] = []
        if zero_yield:
            parts.append(f"0 facts persisted or refreshed across the last {len(runs)} extraction run(s)")
        if systemic_holds > 0:
            parts.append(f"systemic JSON parse failure holding cursor ({systemic_holds} hold event(s))")
        elif skipped_batches > 0:
            parts.append(f"{skipped_batches} batch(es) skipped after repeated parse failures")
        elif parse_failures > 0:
            parts.append(f"{parse_failures} JSON parse failure(s) in recent window")
        return DiagnosticCheck(
            name="Memory extraction yield", category="resources", status=status,
            message="; ".join(parts) + junk_suffix,
            fix="Check MemoryExtractor logs for parse warnings or grammar constraints, "
                "then stop the daemon and run `oara memory-repair` (dry run first) to rewind and recover.",
        )

    if new_user_messages == 0 and len(runs) >= min_runs and (
        latest_activity_ts is not None and latest_activity_ts < window_floor
    ):
        return DiagnosticCheck(
            name="Memory extraction yield", category="resources", status="ok",
            message=f"quiet stretch — no new user messages since last memory update{junk_suffix}",
        )

    transient = f"; {parse_failures} transient parse failure" if parse_failures else ""
    return DiagnosticCheck(
        name="Memory extraction yield", category="resources", status="ok",
        message=f"healthy — facts active within the last {len(runs)} extraction run(s){transient}{junk_suffix}",
    )


def check_whisper(config: dict[str, Any]) -> DiagnosticCheck:
    """Whisper available when voice is enabled?"""
    whisper_cfg = config.get("whisper", {}) or {}
    voice_cfg = (config.get("gateway", {}) or {}).get("voice", {}) or {}
    voice_enabled = bool(whisper_cfg.get("enabled")) or bool(voice_cfg.get("enabled"))
    if not voice_enabled:
        return DiagnosticCheck(
            name="Whisper STT", category="resources", status="info",
            message="voice disabled — check skipped",
        )
    from prometheus.tools.builtin.whisper_stt import _detect_whisper_engine
    engine = _detect_whisper_engine()
    if engine:
        return DiagnosticCheck(
            name="Whisper STT", category="resources", status="ok",
            message=f"engine available: {engine}",
        )
    return DiagnosticCheck(
        name="Whisper STT", category="resources", status="error",
        message="voice is enabled but no Whisper engine was found",
        fix="Install one: `pip install 'oara-prometheus[voice]'` "
            "(faster-whisper) or the `whisper` CLI.",
    )


def _daemon_path() -> tuple[str, str]:
    """The PATH the daemon resolves language-server binaries on, and whose it is.

    A systemd user unit sets its own PATH. An install that works in this
    shell can be invisible to the daemon, so read the unit's PATH when there
    is one, and say which PATH was checked either way.
    """
    from prometheus.cli.service import UNIT_NAME

    try:
        out = subprocess.run(
            ["systemctl", "--user", "show", UNIT_NAME, "-p", "Environment", "--value"],
            capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0:
            for assignment in shlex.split(out.stdout):
                if assignment.startswith("PATH="):
                    return assignment[len("PATH="):], f"the {UNIT_NAME} unit's PATH"
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return os.environ.get("PATH", ""), "this shell's PATH"


def check_language_servers(config: dict[str, Any]) -> list[DiagnosticCheck]:
    """One row per language the ``lsp`` tool supports: is its server installed?

    A missing server used to be invisible everywhere. The tool answered
    "none found" for every lookup, and nothing else recorded it. A warning,
    not an error: a missing server costs code intelligence for that language,
    not the daemon.
    """
    from prometheus.lsp.languages import install_hint, merged_servers

    lsp_cfg = config.get("lsp", {}) or {}
    if not lsp_cfg.get("enabled", False):
        return [DiagnosticCheck(
            name="Language servers", category="resources", status="info",
            message="lsp is disabled (lsp.enabled is not true), so nothing uses them",
        )]

    path, whose = _daemon_path()
    rows: list[DiagnosticCheck] = []
    for sdef in merged_servers(lsp_cfg.get("servers") or {}).values():
        name = f"LSP {sdef.language_id}"
        covers = " ".join(sdef.extensions)
        binary = sdef.command[0] if sdef.command else ""
        if not binary:
            rows.append(DiagnosticCheck(
                name=name, category="resources", status="warning",
                message=f"no command configured, so {covers} files can't be checked",
                fix=f"Set lsp.servers.{sdef.language_id}.command in the config.",
            ))
            continue
        found = shutil.which(binary, path=path)
        if found:
            rows.append(DiagnosticCheck(
                name=name, category="resources", status="ok",
                message=f"{binary} found at {found} on {whose} (found, not started)",
            ))
        else:
            rows.append(DiagnosticCheck(
                name=name, category="resources", status="warning",
                message=f"{binary} is not on {whose}; lsp can't check {covers} files",
                fix=f"{install_hint(sdef)}, into a directory on {whose}.",
            ))
    return rows


def check_voice_remotes(
    config: dict[str, Any], timeout: float = 5.0,
) -> list[DiagnosticCheck]:
    """One row per configured remote voice server: does it answer?

    No row when ``stt.url`` / ``tts.url`` are unset — local voice is the
    default, not a missing piece. An unreachable server is a warning because
    voice still works on the local engines; a refused key is an error because
    it will not fix itself, matching the ERROR the daemon logs for it.
    """
    from prometheus.infra.voice_remote import KINDS, probe, remote_settings

    rows: list[DiagnosticCheck] = []
    for kind in KINDS:
        settings = remote_settings(kind, config)
        if settings is None:
            continue
        name = f"Remote {kind.upper()}"
        shown = settings.shown_url()
        state, status = probe(settings, timeout=timeout)
        if state == "ok":
            rows.append(DiagnosticCheck(
                name=name, category="connectivity", status="ok",
                message=f"reachable at {shown}",
            ))
        elif state == "refused":
            rows.append(DiagnosticCheck(
                name=name, category="connectivity", status="error",
                message=f"{shown} refused the key (HTTP {status}) — "
                        f"{settings.label} falls back to the local engine",
                fix=(f"Save a new key for speech backend {settings.backend_id} from the app (Voice settings)."
                     if settings.backend_id else
                     f"Check ${settings.api_key_env} in the environment or {get_env_file_path()}."),
            ))
        else:
            why = f"HTTP {status}" if status else "no answer"
            rows.append(DiagnosticCheck(
                name=name, category="connectivity", status="warning",
                message=f"not reachable at {shown} ({why}) — "
                        f"{settings.label} falls back to the local engine",
                fix=(f"Start the voice server, or change speech backend {settings.backend_id} from the app."
                     if settings.backend_id else
                     f"Start the voice server, or fix {kind}.url in prometheus.yaml (empty = local only)."),
            ))
    return rows


def check_pairing_telegram(config: dict[str, Any]) -> DiagnosticCheck | None:
    """Telegram prompts for pairing requests are opt-in; say so when they are on but nothing could get one.

    ``None`` (no row) while ``pairing.telegram_prompts`` is off, which is the default: a feature that is
    off needs no line. On, the daemon would send nothing when the Telegram gateway is off or no private chat
    (a positive id; a group is never used) is in ``gateway.allowed_chat_ids``, and the owner who asked for
    prompts needs to be told that rather than discover it when a device is waiting.
    """
    from prometheus.config.pair_requests import PairingSettings
    from prometheus.config.shipped_defaults import resolve_allowed_chat_ids, resolve_telegram_enabled

    if not PairingSettings.from_config(config).telegram_prompts:       # the one reader of the key
        return None

    gw = config.get("gateway", {}) or {}
    name = "Pairing prompts (Telegram)"
    if not resolve_telegram_enabled(gw):
        return DiagnosticCheck(
            name=name, category="connectivity", status="warning",
            message="pairing.telegram_prompts is on, but the Telegram gateway is not enabled, so no pairing "
                    "prompt will be sent",
            fix="Set gateway.telegram_enabled: true (and a bot token), or set pairing.telegram_prompts: false.",
        )
    private = [chat for chat in resolve_allowed_chat_ids(gw) if chat > 0]
    if not private:
        return DiagnosticCheck(
            name=name, category="connectivity", status="warning",
            message="pairing.telegram_prompts is on, but gateway.allowed_chat_ids has no private chat (a "
                    "positive id; a group is never used), so no pairing prompt will be sent",
            fix="Add your own chat id to gateway.allowed_chat_ids (get it from @userinfobot).",
        )
    return DiagnosticCheck(
        name=name, category="connectivity", status="ok",
        message=f"a device asking to join is sent to {len(private)} private chat"
                f"{'' if len(private) == 1 else 's'}, as plain text with Approve / Deny buttons",
    )


def check_network_discovery(
    config: dict[str, Any], *, env: Mapping[str, str] | None = None,
) -> DiagnosticCheck | None:
    """Home network mode: can it work, is it safe, and will the daemon announce itself?

    ``None`` (no row) unless the owner asked for it with ``network.home_network``: a machine that never did
    has nothing to report beyond the Web bind row. Resolves the bind the way the daemon does, so it cannot
    disagree with the Web bind row, and TLS the way the daemon's next boot will (pairing PR 5): a LAN bind with
    an instance key it can read, or none yet (the daemon makes it, then the certificate over it), is TLS. Only a
    key that is there and cannot be read leaves no TLS; plain HTTP on the LAN is then the owner's own say-so.
    """
    import importlib.util

    from prometheus.config.instance_key import INSTANCE_KEY_FILENAME
    from prometheus.config.paths import node_dir_path
    from prometheus.web.network import HOME, THIS_MAC, NetworkSettings, describe

    settings = NetworkSettings.from_config(config)             # the one reader of these keys
    if not settings.home_network:
        return None
    try:
        resolved = resolve_bind(config, env=env)
    except BindError:
        return None                                            # the Web bind row already says the daemon will not start
    plan = _lan_at_next_boot(config, resolved.address).plan
    key = node_dir_path() / INSTANCE_KEY_FILENAME
    state = describe(resolved.address, resolved.source, settings, tls=plan is not None)
    name = "Home network"
    if state.mode == THIS_MAC:
        return DiagnosticCheck(
            name=name, category="connectivity", status="warning",
            message=f"network.home_network is on, but the daemon listens on {resolved.address} (this machine "
                    "only), so nothing on the home network can reach it",
            fix="Choose home network in Beacon (it also widens web.bind), set web.bind: 0.0.0.0 or a LAN "
                "address, or set network.home_network: false.",
        )
    if state.mode != HOME:
        return DiagnosticCheck(
            name=name, category="connectivity", status="warning",
            message=f"network.home_network is on, but the instance key ({key}) cannot be read, so there is no "
                    "TLS, and network.allow_plaintext_lan is off: nothing is served on the home network (plain "
                    "HTTP stays on this machine only) and it will not announce itself",
            fix="The daemon's log says why the key cannot be read. To accept plain HTTP on a network you trust, "
                "set network.allow_plaintext_lan: true; or set network.home_network: false.",
        )
    if plan is not None and state.tls_enabled:
        notes = [f"home network mode over TLS (REST on port {plan.api_port}, WebSocket on {plan.ws_port}); "
                 "plain HTTP stays on this machine only"]
    else:
        notes = ["home network mode over plain HTTP (no TLS): a device's token and everything it sends cross the "
                 "Wi-Fi unencrypted"]
    fix: str | None = None
    if not settings.mdns:
        notes.append("discovery.mdns is off, so it will not announce itself")
    elif importlib.util.find_spec("zeroconf") is None:
        notes.append("the zeroconf library is not installed, so it will not announce itself")
        fix = "pip install 'oara-prometheus[discovery]' (the [discovery] extra), then restart the daemon."
    else:
        notes.append("it announces itself as _prometheus._tcp on private addresses")
    status = "ok" if state.tls_enabled and fix is None else "warning"
    return DiagnosticCheck(name=name, category="connectivity", status=status, message="; ".join(notes), fix=fix)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def tailscale_doctor_rows(config: dict[str, Any], timeout: float = 5.0) -> list[DiagnosticCheck]:
    """The "Tailscale HTTPS" rows (cli/tailscale.py): none without ``web.tailscale``."""
    from prometheus.cli.tailscale import doctor_rows

    return doctor_rows(config, timeout=timeout)


def check_tool_calls(config: dict[str, Any], timeout: float = 20.0) -> DiagnosticCheck | None:
    """Try one test tool call on the main model's server, for the servers that can only be asked that way (vLLM,
    LM Studio, TensorFold, ``openai_compatible`` at home). None for every other provider: nothing is sent to it."""
    from prometheus.adapter.tier import ToolTemplate
    from prometheus.infra.doctor import tool_calls_row
    from prometheus.providers.openai_compat import OpenAICompatProvider
    from prometheus.providers.registry import LOCAL_OPENAI_COMPAT_DEFAULTS, ProviderRegistry

    model_cfg = config.get("model", {}) or {}
    if model_cfg.get("provider") not in LOCAL_OPENAI_COMPAT_DEFAULTS:
        return None

    async def _ask() -> Any:
        provider = ProviderRegistry.create(model_cfg)
        if not isinstance(provider, OpenAICompatProvider) or not provider.is_own_server():
            return None
        name = str(model_cfg.get("model") or "") or await provider.model_in_use()
        if not name:
            return ToolTemplate(native=None, call_format=None, evidence="the server has no model loaded")
        return await provider.detect_tool_template(name, timeout_s=timeout)

    try:
        answer = asyncio.run(_ask())
    except Exception as exc:  # noqa: BLE001 - a doctor row must not take the report down
        return DiagnosticCheck(name="Tool calls", category="model", status="info",
                               message=f"not known: the test could not run ({type(exc).__name__})")
    return tool_calls_row(answer) if answer is not None else None


def check_context_windows(config: dict[str, Any], timeout: float = 5.0) -> list[DiagnosticCheck]:
    """Is the window each of the owner's model servers gave its model big enough? One row per server that answers and
    says. Only reads."""
    from prometheus.providers.backends import PRIMARY_NAME
    from prometheus.providers.loaded_window import rows

    try:
        found = rows(config, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - a doctor row must not take the report down
        return [DiagnosticCheck(name="Context window", category="model", status="info",
                                message=f"not known: {type(exc).__name__}")]
    return [DiagnosticCheck(name="Context window" + ("" if name == PRIMARY_NAME else f" ({name})"), category="model",
                            status="ok" if good else "warning", message=text) for name, good, text in found]


def check_thinking(config: dict[str, Any]) -> DiagnosticCheck | None:
    """A word nobody reads, or two lines that say the same thing in two ways. None when there is nothing to say."""
    from prometheus.providers.locality import is_home_address
    from prometheus.providers.thinking import parse_setting

    model = config.get("model") if isinstance(config.get("model"), dict) else {}
    try:
        new = parse_setting(model.get("thinking"))
    except ValueError as exc:
        return DiagnosticCheck(name="Thinking", category="model", status="warning", message=f"model.{exc}; auto is used")
    if model.get("suppress_thinking") is None:
        return None
    if new is None:
        if model.get("provider") != "openai_compatible" or is_home_address(model.get("base_url")):
            return None
        return DiagnosticCheck(
            name="Thinking", category="model", status="warning",
            message="model.suppress_thinking does nothing for a server at a public address: use model.thinking: on or off")
    return DiagnosticCheck(
        name="Thinking", category="model", status="warning",
        message=f"model.thinking is {new}, so model.suppress_thinking does nothing any more: delete that line")


def run_extended_checks(
    config: dict[str, Any],
    *,
    config_check: DiagnosticCheck,
    timeout: float = 5.0,
) -> list[DiagnosticCheck]:
    """The Phase 0 onboarding checks (config check computed by the caller)."""
    reach, model = check_inference(config, timeout=timeout)
    # Only a server that answered is worth a test call.
    tool_row = check_tool_calls(config) if reach.status == "ok" else None
    router = check_router(config)
    video_row = check_video_ingest(config)
    bind_row = check_web_bind(config)
    pairing_row = check_pairing_telegram(config)
    thinking_row = check_thinking(config)
    network_row = check_network_discovery(config)
    return [
        config_check,
        *([router] if router is not None else []),
        *([video_row] if video_row is not None else []),
        check_dirs_writable(),
        reach,
        model,
        *([tool_row] if tool_row is not None else []),
        *check_context_windows(config, timeout=timeout),
        *([thinking_row] if thinking_row is not None else []),
        check_web_port(config),
        *([bind_row] if bind_row is not None else []),
        *([pairing_row] if pairing_row is not None else []),
        *([network_row] if network_row is not None else []),
        check_token(config),
        check_token_location(config),
        *check_gateways(config),
        *check_gateway_owners(config),
        check_approval_channel(config),
        check_advertised_tools(config),
        check_coding_sandbox(config),
        *check_bash_floors(config),
        *check_language_servers(config),
        *check_operator_hooks(config),
        check_config_pins(),
        check_trajectory_export(config),
        check_memory_extraction(config),
        check_memory_extraction_yield(config),
        check_whisper(config),
        *check_voice_remotes(config, timeout=timeout),
        check_pause(),
        *tailscale_doctor_rows(config, timeout=timeout),
    ]


def run_anatomy_checks(config: dict[str, Any]) -> list[DiagnosticCheck]:
    """The pre-existing Doctor class checks (anatomy scan required).

    Best-effort: any failure here degrades to a single info line rather
    than masking the extended checks above.
    """
    try:
        from prometheus.infra.anatomy import AnatomyScanner
        from prometheus.infra.doctor import Doctor

        scanner = AnatomyScanner.from_config(config)

        async def _scan_and_diagnose():
            state = await scanner.scan()
            return await Doctor(config).diagnose(state)

        report = asyncio.run(_scan_and_diagnose())
        checks: list[DiagnosticCheck] = []
        for check in report.checks:
            # The extended checks above already cover these with the
            # documented search order / live probe — don't double-report
            # (check_config also catches a config that is not a mapping).
            # "Telegram" is superseded by the
            # per-gateway checks (SPRINT G3). "Router" is the same
            # check_router row the extended checks already carry, and
            # "Advertised tools" is check_advertised_tools' row, which adds
            # the count of tools actually offered to the same case. "Pause" is
            # check_pause, which the extended checks carry so it shows without
            # the scan.
            if check.name in ("Config", "Inference", "Model", "Whisper STT",
                              "Telegram", "Router", "Pause", ADVERTISED_TOOLS_ROW):
                continue
            # Missing SOUL.md/AGENTS.md doesn't break the loop — the fast
            # setup path deliberately skips identity. Warn, don't fail.
            if check.name == "Bootstrap" and check.status == "error":
                check = DiagnosticCheck(
                    name=check.name, category=check.category, status="warning",
                    message=check.message,
                    fix="Run `oara setup` (the rich wizard) to generate "
                        "identity files. Until then the agent runs with a "
                        "generic identity (SOUL.md/AGENTS.md shape the system "
                        "prompt only — tools and the loop are unaffected).",
                )
            checks.append(check)
        return checks
    except Exception as exc:
        return [DiagnosticCheck(
            name="Anatomy scan", category="platform", status="info",
            message=f"deep scan unavailable ({exc}) — extended checks above still apply",
        )]


def render_report(checks: list[DiagnosticCheck]) -> str:
    """Human-readable ✓/✗ report grouped like the Telegram /doctor output."""
    lines = ["oara doctor", ""]
    from prometheus.infra.doctor import DiagnosticReport
    for cat in DiagnosticReport.CATEGORY_ORDER:
        cat_checks = [c for c in checks if c.category == cat]
        if not cat_checks:
            continue
        lines.append(f"{DiagnosticReport.CATEGORY_LABELS.get(cat, cat)}:")
        for c in cat_checks:
            lines.append(f"  {_SYMBOLS.get(c.status, '?')} {c.name}: {c.message}")
            if c.fix and c.status in ("warning", "error"):
                lines.append(f"      fix: {c.fix.strip().splitlines()[0]}")
        lines.append("")
    errors = sum(1 for c in checks if c.status == "error")
    warnings = sum(1 for c in checks if c.status == "warning")
    if errors:
        lines.append(f"RESULT: {errors} error(s), {warnings} warning(s)")
    elif warnings:
        lines.append(f"RESULT: OK with {warnings} warning(s)")
    else:
        lines.append("RESULT: all checks passed")
    return "\n".join(lines)


def run_doctor_command(args: argparse.Namespace) -> int:
    """Entry point for ``oara doctor``. Exit 1 on any error check."""
    import logging
    logging.getLogger("httpx").setLevel(logging.WARNING)  # probe noise

    config_check, config = check_config(getattr(args, "config", None))
    checks = run_extended_checks(
        config, config_check=config_check,
        timeout=float(getattr(args, "timeout", 5.0)),
    )
    if not getattr(args, "no_scan", False) and config:
        checks.extend(run_anatomy_checks(config))
    print(render_report(checks))
    return 1 if any(c.status == "error" for c in checks) else 0


def add_doctor_subparser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``doctor`` subcommand."""
    p = subparsers.add_parser(
        "doctor", help="Diagnose the install: config, server, model, web, token, dirs",
    )
    p.add_argument(
        "--config", type=str, default=None,
        help="Path to prometheus.yaml (default: standard search order)",
    )
    p.add_argument(
        "--no-scan", action="store_true",
        help="Skip the deep anatomy scan (faster; extended checks only)",
    )
    p.add_argument(
        "--timeout", type=float, default=5.0,
        help="Probe timeout in seconds (default 5)",
    )
