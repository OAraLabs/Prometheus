"""Setup-mode web server — pairing + remote-drivable setup (Phases 1–2).

``oara daemon`` with NO config used to be a dead end (nothing to
serve, nothing to pair against). Now it boots THIS minimal server
instead of the full daemon: a dedicated FastAPI app whose only live
surface is ``/api/setup/*`` — the full daemon route surface does not
exist here, so nothing else is reachable even by accident.

Phase 1 flow (pairing):

1. Startup prints a 6-digit pairing code ONCE in a loud banner
   (style-matched to :func:`prometheus.config.api_token.format_minted_banner`).
2. A client (Beacon's "I have a pairing code" first-run path, or curl)
   POSTs ``/api/setup/pair`` with ``{"code": "123456"}``.
3. On success the daemon mints/persists the real API token via the
   Phase 0 machinery (:func:`ensure_api_token` → the env file), and
   returns it with the ports. ``resolve_api_token`` later finds the
   SAME token — the paired client keeps working with no re-entry.

Phase 2 flow (the paired client completes the ENTIRE setup remotely):

4. ``GET /api/setup/detect`` (authed) — server-side probe of local
   inference backends (llama.cpp/Ollama/LM Studio/vLLM), reusing the
   CLI wizard's detection (:func:`prometheus.cli.init.detect_local_servers`
   — JSON-models-shape hardening included). ``?base_url=`` probes ONE
   remote/custom URL instead.
5. ``POST /api/setup/configure`` (authed) — validates the chosen
   backend by re-probing it, then writes ``prometheus.yaml`` via the
   SAME writer ``oara setup --fast`` uses
   (:func:`prometheus.cli.init._default_config` + ``write_config``),
   generates identity (SOUL.md/AGENTS.md) via the SetupWizard's
   generator when ``agent_name`` is given, and persists an optional
   Telegram token to the env file. Idempotent.
6. ``POST /api/setup/check-key`` (authed) — ``{"provider", "api_key"}`` →
   ``{"result": "ok" | "bad_key" | "no_credit" | "unreachable"}``: does this
   cloud key work, asked BEFORE ``configure`` (see ``providers/key_check.py``).
7. ``POST /api/setup/complete`` (authed) — verifies the config exists
   and parses, replies, then exits the serve loop with a "restart"
   sentinel. ``daemon.main()`` re-checks for config and falls through
   into the REAL daemon boot IN THE SAME PROCESS — no systemd needed
   (under systemd a plain exit + ``Restart=`` also works, but the
   in-process fallthrough works standalone). The client polls
   ``/api/status`` with its token to see the real daemon come up.

Auth: after a successful pair, every ``/api/setup/*`` mutation requires
``Authorization: Bearer <token>`` (the minted token, resolved from the
env file via :func:`resolve_api_token`). ``GET /api/setup/status`` stays
open — it is the discovery probe clients use BEFORE they have a token.

Pairing-code policy (documented decisions):

- **One-time use** — a successful pair consumes the code.
- **15-minute TTL** — an expired code is NOT re-minted in place;
  restart the daemon to mint a new one (keeps the "printed ONCE"
  guarantee simple and true).
- **Max 5 failed attempts** — then pairing reports ``"locked"`` until
  restart.
- Codes are compared with :func:`hmac.compare_digest`; neither the code
  nor the token is ever logged after the startup banner.

Setup mode creates NO ``~/.prometheus`` state up front. The only writes
it can perform are the env-file token persist on a successful pair and
— once the operator's paired client explicitly calls ``configure`` —
the config/identity files that call exists to write. Port:
``web.api_port``'s default (8005), overridable via
``PROMETHEUS_WEB_API_PORT`` (there is no config to read a port from —
that's the point).

Listen address: ``--bind`` > ``PROMETHEUS_WEB_BIND`` (process environment, then
the env file) > ``127.0.0.1`` — :func:`resolve_setup_choice`, one resolver with the
real daemon (web/bind.py), minus the config tier that does not exist yet, and with
this machine only as the unchosen answer on every install kind (the pairing route
is unauthenticated: on every interface, anyone who guesses the code becomes the
owner, and five wrong guesses lock the owner out). On a
loopback address the Host-header check (web/loopback.py) also runs in front of
every route, the unauthenticated pairing endpoint included. ``configure`` writes
``web.bind`` into the new config: the address somebody CHOSE (``--bind`` or the
variable, ``0.0.0.0`` included) so the real daemon (same process or after a
restart) listens where setup mode did, and ``127.0.0.1`` when nobody chose one,
because a fresh install listens on this machine only. A box set up from another
machine therefore ends up loopback-only until its owner sets ``web.bind``.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import secrets
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prometheus.config import local_pairing
from prometheus.config.defaults import config_search_paths
from prometheus.web.bind import (
    app_install_lan_guard,
    BIND_ENV_VAR,
    FRESH_INSTALL_BIND,
    BindError,
    ResolvedBind,
    all_interfaces_warning,
    format_host_port,
    parse_bind,
    resolve_bind,
)
from prometheus.web.loopback import (
    is_loopback_address,
    is_loopback_host_header,
    is_same_machine,
)
from prometheus.web.setup_errors import refuse

logger = logging.getLogger("prometheus.setup_mode")

# fastapi is a base dependency since 0.9.2 (the [web] extra until then).
# Imported at module level (not inside create_setup_app) because FastAPI
# resolves the postponed "Request" annotation against the endpoint function's
# __globals__ — a function-local import silently degrades it to a required
# query param. Guarded so that `from prometheus.web.setup_server import
# find_config_file` (the daemon's setup-mode gate) still works in an
# environment where the web stack is missing; run_setup_mode() then fails
# loudly with install instructions instead of a traceback.
#
# EVERY fastapi-dependent import belongs INSIDE this try. StrictQueryRoute
# (#292) was added above it, and strict_query imports fastapi at module
# level — so on an install without fastapi the gate itself raised
# ModuleNotFoundError, the guard below was never reached, and `oara daemon`
# died with a traceback whether or not a config existed.
# tests/test_web_is_base.py replays that with fastapi made unimportable.
try:  # pragma: no cover — exercised implicitly by every test below
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from starlette.background import BackgroundTask

    from prometheus.web.strict_query import StrictQueryRoute
    _FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover — web stack missing from this env
    _FASTAPI_AVAILABLE = False

DEFAULT_API_PORT = 8005  # web.api_port default (config/prometheus.yaml.default)
DEFAULT_WS_PORT = 8010   # web.ws_port default

PAIRING_TTL_SECONDS = 15 * 60
PAIRING_MAX_ATTEMPTS = 5

# run_setup_mode() return sentinel: setup finished via POST /api/setup/complete
# — daemon.main() re-checks for config and falls through into the real boot.
SETUP_COMPLETE = "setup-complete"


def mint_pairing_code() -> str:
    """A 6-digit pairing code (leading zeros allowed, crypto-random)."""
    return f"{secrets.randbelow(1_000_000):06d}"


def resolve_setup_port() -> int:
    """The port setup mode serves on (no config exists to read one from)."""
    raw = os.environ.get("PROMETHEUS_WEB_API_PORT", "")
    try:
        return int(raw) if raw else DEFAULT_API_PORT
    except ValueError:
        logger.warning("PROMETHEUS_WEB_API_PORT=%r is not a port — using %d",
                       raw, DEFAULT_API_PORT)
        return DEFAULT_API_PORT


def resolve_setup_ws_port() -> int:
    """The WS port reported to paired clients (real daemon default)."""
    raw = os.environ.get("PROMETHEUS_WEB_WS_PORT", "")
    try:
        return int(raw) if raw else DEFAULT_WS_PORT
    except ValueError:
        return DEFAULT_WS_PORT


def resolve_setup_choice(flag: str | None = None) -> ResolvedBind:
    """The address setup mode listens on, and what decided it: ``--bind`` > ``PROMETHEUS_WEB_BIND`` > 127.0.0.1.

    There is no config yet, so no ``web.bind`` tier. The variable is read from
    the process environment first and then from the env file, the same two
    places the real daemon reads it from (it loads that file before resolving).
    ``source`` is ``"default"`` only when nobody chose an address; ``configure``
    needs that to tell a chosen ``0.0.0.0`` from an unspecified one.
    Raises :class:`~prometheus.web.bind.BindError` on an invalid value — and also
    when the env file exists but cannot be read, because then we cannot tell
    whether the operator pinned an address, and guessing wide is the one wrong
    answer.
    """
    env = dict(os.environ)
    if flag is None and BIND_ENV_VAR not in env:
        from prometheus.config.env_file import get_env_file_path, parse_env_file

        path = get_env_file_path()
        try:
            from_file = parse_env_file(path)
        except (OSError, UnicodeDecodeError) as exc:
            raise BindError(
                f"cannot read the env file {path} to look for {BIND_ENV_VAR} "
                f"({type(exc).__name__}). Refusing to start rather than guess a "
                "wider address."
            ) from exc
        if BIND_ENV_VAR in from_file:
            env[BIND_ENV_VAR] = from_file[BIND_ENV_VAR]
    resolved = resolve_bind(None, flag=flag, env=env)
    if resolved.source == "default":
        # Nobody chose: this machine only, on every install kind. Setting a box up from another computer is
        # `oara daemon --bind 0.0.0.0` (the banner says so), and configure then keeps that address.
        return ResolvedBind(FRESH_INSTALL_BIND, "default")
    # The Mac app: plain HTTP on the LAN only if the owner opted in; setup mode has no config, so never.
    return app_install_lan_guard(resolved, None, env=env)


def resolve_setup_bind(flag: str | None = None) -> str:
    """The address alone, for callers that do not need to know what chose it."""
    return resolve_setup_choice(flag).address


def _as_resolved(bind: "str | ResolvedBind | None") -> ResolvedBind:
    """One resolved choice from whatever a caller holds.

    ``None`` resolves from the environment; a :class:`ResolvedBind` is used as it is
    (the daemon resolved it already and knows what chose it); a plain string is an
    address the caller named, so it counts as chosen, validated like any other.
    """
    if bind is None:
        return resolve_setup_choice()
    if isinstance(bind, ResolvedBind):
        return bind
    return ResolvedBind(parse_bind(bind, "bind"), "flag")


# ---------------------------------------------------------------------------
# Config detection — is there anything for the real daemon to run on?
# ---------------------------------------------------------------------------


def find_config_file(explicit: str | None = None) -> Path | None:
    """Locate prometheus.yaml WITHOUT creating any directories.

    This decides whether the daemon boots for real or enters setup mode, so it
    MUST agree with what ``daemon.load_config`` then reads. It no longer merely
    *mirrors* that search order — it IS that search order
    (:func:`prometheus.config.defaults.config_search_paths`), which is the only
    arrangement in which the two cannot drift apart.

    ⚠ THEY WERE ABOUT TO. This function hand-rolled the resolution to avoid
    :func:`get_config_dir`, which ``mkdir``\\ s — setup mode must not create
    ``~/.prometheus`` state. That constraint is real, and honouring it by
    copying the search order is what made this the FIFTH copy. Its repo-local
    branch was ``Path("config/prometheus.yaml")``, relative to the process
    working directory — so fixing only ``load_config`` would have made the gate
    and the read DISAGREE: with the CWD moved, this says "no config, enter
    setup mode" about a checkout whose config ``load_config`` would have found.
    ``config_search_paths`` now resolves through ``config_dir_path()`` and
    creates nothing, so the constraint holds by construction rather than by
    avoiding the helper.

    Returns ``None`` when nothing exists — the signal for setup mode. This is
    deliberately NOT ``resolve_config_path()``, whose never-None contract
    serves the opposite kind of caller.
    """
    for candidate in config_search_paths(explicit):
        if candidate.is_file():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Pairing state machine
# ---------------------------------------------------------------------------


@dataclass
class PairingState:
    """One pairing window: one code, one use, bounded attempts + TTL."""

    code: str = field(default_factory=mint_pairing_code)
    created_at: float = field(default_factory=time.time)
    ttl_seconds: float = PAIRING_TTL_SECONDS
    max_attempts: int = PAIRING_MAX_ATTEMPTS
    failed_attempts: int = 0
    used: bool = False

    # ``clock`` is injectable for TTL tests; production uses time.time.
    clock: Any = time.time

    def _expired(self) -> bool:
        return (self.clock() - self.created_at) > self.ttl_seconds

    @property
    def attempts_remaining(self) -> int:
        return max(0, self.max_attempts - self.failed_attempts)

    def status(self) -> str:
        """``"available"`` or ``"locked"`` (used/expired/too many attempts)."""
        if self.used or self._expired() or self.attempts_remaining <= 0:
            return "locked"
        return "available"

    def attempt(self, submitted: str) -> tuple[bool, str]:
        """Try a code. Returns ``(success, reason)``.

        reason ∈ {"ok", "invalid_code", "pairing_used", "pairing_expired",
        "pairing_locked"}. Only a WRONG code burns an attempt.
        """
        if self.used:
            return False, "pairing_used"
        if self._expired():
            return False, "pairing_expired"
        if self.attempts_remaining <= 0:
            return False, "pairing_locked"
        if hmac.compare_digest(str(submitted), self.code):
            self.used = True
            return True, "ok"
        self.failed_attempts += 1
        return False, "invalid_code"


@dataclass
class SetupModeState:
    """Mutable per-boot setup progress (in-memory only, by design).

    ``configured`` flips when ``POST /api/setup/configure`` succeeds so a
    client can resume a half-done wizard via ``GET /api/setup/status``.
    ``restart_requested`` flips when ``POST /api/setup/complete``
    verifies the config — the serve loop exits and ``run_setup_mode``
    returns :data:`SETUP_COMPLETE`.
    """

    configured: bool = False
    restart_requested: bool = False


# ---------------------------------------------------------------------------
# The FastAPI app
# ---------------------------------------------------------------------------


def _extract_bearer(request: "Request") -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _setup_auth_error(request: "Request") -> "JSONResponse | None":
    """401 for a setup mutation without the paired token; None when OK.

    The expected token is whatever :func:`resolve_api_token` sees — the
    one ``/api/setup/pair`` minted into the env file (or a pre-existing
    env/env-file token on a machine that already had one). No token
    anywhere means nobody has paired yet: mutations are refused until
    the pairing handshake has established a shared secret.
    """
    from prometheus.config.api_token import resolve_api_token

    expected, _source = resolve_api_token(None)
    if not expected:
        return refuse(
            "not_paired",
            "no client is paired yet — POST /api/setup/pair with "
            "the pairing code first, then send the returned token "
            "as Authorization: Bearer <token>")
    supplied = _extract_bearer(request)
    if not supplied or not hmac.compare_digest(supplied, expected):
        return refuse(
            "unauthorized",
            "setup mutations require Authorization: Bearer with "
            "the token returned by /api/setup/pair")
    return None


def _backend_payload(server: Any) -> dict[str, Any]:
    """Wire shape for one detected backend (DetectedServer → JSON)."""
    return {
        "name": server.name,
        "provider": server.provider,
        "base_url": server.url,
        "models": list(server.models),
        "latency_ms": round(server.response_ms, 1),
    }


def _string_list(value: Any) -> list[str]:
    """Coerce an optional list-ish field to a clean list of strings.

    Accepts a JSON array or a comma-separated string; anything else
    (or empty) → [].
    """
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def _int_list(value: Any) -> list[int]:
    """Coerce an optional list-ish field to a clean list of ints.

    Telegram chat ids. A non-numeric entry is DROPPED rather than raised: this
    feeds an allowlist, so discarding an unparseable entry shrinks it, which is
    the fail-closed direction (CROSS-CUTTING §8 — a control must not fail by
    exception). An allowlist that ends up empty is refused by the daemon, not
    silently treated as "allow everyone".
    """
    out: list[int] = []
    for v in _string_list(value):
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            continue
    return out


#: The configure fields that are text. A value of another type used to be turned into text (``str({"a": 1})`` was
#: saved as an API key), so it is refused instead.
_TEXT_FIELDS = (
    "provider", "base_url", "model", "api_key", "agent_name", "persona", "telegram_token",
    "slack_bot_token", "slack_app_token", "discord_token",
)

#: Longest key or token accepted; real ones are far shorter (the same sanity cap ``PUT /api/providers/keys`` uses).
_SECRET_MAX_CHARS = 4096
_MODEL_MAX_CHARS = 200


def _has_control_characters(value: str) -> bool:
    # Every control and line-breaking character, not only ASCII ones: the env file's check is the one rule.
    from prometheus.config.env_file import env_value_problem

    return env_value_problem(value) is not None


def _unsafe_secret(value: str) -> str | None:
    """Why *value* cannot be saved as a key or token, or ``None``. The env file is line-based: a line break in a
    value starts a second assignment."""
    if len(value) > _SECRET_MAX_CHARS:
        return "that is too long to be a key or token"
    from prometheus.config.env_file import env_value_problem

    if problem := env_value_problem(value):
        return f"that key or token {problem}"
    return None


def _apply_configure(
    body: dict[str, Any],
    *,
    api_port: int,
    ws_port: int,
    bind: str = FRESH_INSTALL_BIND,
    bind_source: str = "default",
    state: SetupModeState,
) -> "JSONResponse":
    """The blocking core of ``POST /api/setup/configure``.

    Validates the chosen backend by re-probing it, then writes the
    config with the SAME writer the CLI wizard's fast path uses
    (``prometheus.cli.init._default_config`` + ``write_config`` — shared
    code, not a fork), generates identity via the SetupWizard's
    generator when ``agent_name`` is given, and persists optional
    gateway tokens (Telegram / Slack / Discord — SPRINT G3) to the env
    file while enabling the matching ``gateway.*`` blocks in the yaml.
    Idempotent: a re-POST overwrites the previous answers cleanly.
    Returns the written summary — never tokens (names only).
    """
    from prometheus.cli.init import (
        _CLOUD_FAST_PROVIDERS,
        KNOWN_LOCAL_SERVERS,
        _cloud_default_config,
        _default_config,
        apply_permission_mode_policy,
        write_config,
    )
    from prometheus.config.paths import get_config_dir

    # Every input is checked before anything is written: a refused token must not leave the good key behind.
    wrong_type = [name for name in _TEXT_FIELDS if body.get(name) is not None and not isinstance(body[name], str)]
    if wrong_type:
        return refuse("bad_request", f"{', '.join(wrong_type)} must be text", fields=wrong_type)

    provider = str(body.get("provider") or "").strip()
    base_url = str(body.get("base_url") or "").strip().rstrip("/")
    model = str(body.get("model") or "").strip()
    api_key = str(body.get("api_key") or "").strip()
    is_cloud = provider in _CLOUD_FAST_PROVIDERS
    local_providers = sorted(
        {spec["provider"] for spec in KNOWN_LOCAL_SERVERS} | {"tensorfold", "openai_compatible"}
    )
    if provider and not is_cloud and provider not in local_providers:
        return refuse(
            "unsupported_provider",
            f"setup offers {', '.join(local_providers + list(_CLOUD_FAST_PROVIDERS))}; got {provider[:40]!r}",
            fields=["provider"])
    agent_name = str(body.get("agent_name") or "").strip()
    persona = str(body.get("persona") or "").strip()
    telegram_token = str(body.get("telegram_token") or "").strip()
    # Slack has collected its channel whitelist here since SPRINT G3; Telegram
    # never collected the equivalent, so this endpoint wrote
    # `telegram_enabled: True` with NO allowlist — and an empty allowlist used
    # to mean "allow every chat". Remote setup was therefore a supported path
    # to an internet-open bot. Optional, so an existing client that omits it
    # still works; the daemon now refuses such a config loudly instead of
    # serving it to everyone.
    telegram_chat_ids = _int_list(body.get("telegram_chat_ids"))
    slack_bot_token = str(body.get("slack_bot_token") or "").strip()
    slack_app_token = str(body.get("slack_app_token") or "").strip()
    slack_channels = _string_list(body.get("slack_channels"))
    discord_token = str(body.get("discord_token") or "").strip()
    # The owner per gateway (gateway trust): the only person there who approves tool calls or teaches. Optional:
    # Telegram falls back to the private chats above, Discord to the bot application's owner, Slack to nobody.
    telegram_owner_ids = _int_list(body.get("telegram_owner_ids"))
    slack_owner_user_ids = _string_list(body.get("slack_owner_user_ids"))
    discord_owner_user_ids = _int_list(body.get("discord_owner_user_ids"))

    # A cloud provider has no base_url to probe and a key instead. The
    # key goes to the env file (the daemon's secret store, mode 0600),
    # never the yaml and never this response. Without a key anywhere the
    # config would be known-broken, so it is refused (dead-end rule) —
    # the same rule the local path enforces with probe_backend.
    cloud_key_env: str | None = None
    api_key_saved = False
    if is_cloud:
        import os

        from prometheus.config.env_file import get_env_file_path, parse_env_file

        if base_url:
            return refuse(
                "unexpected_base_url",
                f"{provider} is a cloud provider and takes no base_url; "
                "send provider + model (+ api_key), or use a local "
                "provider with a base_url",
                fields=["base_url"])
        cloud_key_env, default_model, _limit = _CLOUD_FAST_PROVIDERS[provider]
        model = model or default_model
        if not api_key:
            present = bool(os.environ.get(cloud_key_env))
            if not present:
                try:
                    env_path = get_env_file_path()
                    present = bool(
                        env_path.exists()
                        and parse_env_file(env_path).get(cloud_key_env)
                    )
                except Exception:
                    present = False
            if not present:
                return refuse(
                    "cloud_key_missing",
                    f"{provider} needs an API key: send api_key, or "
                    f"set ${cloud_key_env} in the daemon's env file "
                    "first — configure refused (a config written now "
                    "would be known-broken)",
                    fields=["api_key"])
    else:
        missing = [k for k, v in
                   (("provider", provider), ("base_url", base_url), ("model", model))
                   if not v]
        if missing:
            return refuse("bad_request", f"missing required field(s): {', '.join(missing)}", fields=missing)
        if not base_url.startswith(("http://", "https://")):
            return refuse("bad_base_url", "base_url must start with http:// or https://", fields=["base_url"])

    if api_key and (why := _unsafe_secret(api_key)):
        return refuse("invalid_key", why, fields=["api_key"])
    for name, token in (("telegram_token", telegram_token), ("slack_bot_token", slack_bot_token),
                        ("slack_app_token", slack_app_token), ("discord_token", discord_token)):
        if token and (why := _unsafe_secret(token)):
            return refuse("invalid_token", f"{name}: {why}", fields=[name])
    if len(model) > _MODEL_MAX_CHARS or _has_control_characters(model):
        return refuse("bad_model", "model must be a short name with no control characters", fields=["model"])

    # Slack is a token PAIR — half a pair can only produce a gateway that
    # is enabled but can never start. Refuse it loudly (dead-end rule).
    if bool(slack_bot_token) != bool(slack_app_token):
        got, need = (
            ("slack_bot_token", "slack_app_token (xapp-...)")
            if slack_bot_token else
            ("slack_app_token", "slack_bot_token (xoxb-...)")
        )
        return refuse(
            "slack_token_pair_incomplete",
            f"Slack needs BOTH tokens — got {got} but no {need}. Send both, or neither.",
            fields=["slack_bot_token", "slack_app_token"])

    # Discord guild IDs: accept a JSON array (or comma string) of integer
    # IDs; anything non-numeric is a 400, not a silently-broken whitelist.
    discord_guild_ids: list[int] = []
    raw_guilds = _string_list(body.get("discord_guild_ids"))
    for g in raw_guilds:
        try:
            discord_guild_ids.append(int(g))
        except ValueError:
            return refuse(
                "bad_discord_guild_ids",
                f"discord_guild_ids must be integer guild IDs (got {g[:40]!r})",
                fields=["discord_guild_ids"])

    if is_cloud:
        assert cloud_key_env is not None
        if api_key:
            from prometheus.config.env_file import set_env_value

            set_env_value(cloud_key_env, api_key)
            api_key_saved = True
        config = _cloud_default_config(provider, cloud_key_env, model)
    else:
        # Dead-end rule (Phase 0): never write a config pointing at a backend
        # that is not there. Re-probe the exact provider+URL the client chose,
        # and the model on it: present, able to chat, loaded where the app
        # needs loading, and with a window Prometheus fits in.
        from prometheus.cli.init import DetectedServer
        from prometheus.providers import local_probe

        ok, reason, found = local_probe.probe_choice(provider, base_url, model)
        if not ok and reason is None:
            served = ", ".join(m.id for m in found.models[:10]) if found else ""
            return refuse(
                "model_not_served",
                f"{base_url} does not serve {model[:80]!r} (it serves: {served or 'nothing'}) "
                "— configure refused (a config written now would be known-broken)",
                fields=["model"])
        if not ok:
            return refuse(
                "backend_unreachable",
                f"{base_url} did not answer like a usable {provider} "
                f"inference server ({reason}) — configure refused (a config "
                "written now would be known-broken)",
                fields=["base_url"], reason=reason)
        assert found is not None
        server = DetectedServer(
            name=local_probe.APP_NAMES.get(found.app, provider), url=base_url,
            provider=provider, models=[m.id for m in found.models],
            response_ms=found.latency_ms,
        )
        config = _default_config(server, model)
        # LM Studio and vLLM report no window at boot: budget the one the probe
        # measured when it is smaller than the default.
        window = next((m.window for m in found.models if m.id == model), None)
        if window and window < int(config["context"]["effective_limit"]):
            config["context"]["effective_limit"] = window
    # The paired client reached setup mode on THESE ports — the real
    # daemon must come up on the same ones so the client's address keeps
    # working after the flip. Defaults (8005/8010) are unchanged.
    config["web"]["api_port"] = api_port
    config["web"]["ws_port"] = ws_port
    # Same for the interface: an address somebody CHOSE (--bind or the variable, 0.0.0.0
    # included) is written as chosen, so the real daemon listens where setup mode did. When
    # nobody chose one, setup mode is merely listening on the default, and a fresh install
    # listens on this machine only: the file says so, exactly as `oara setup --fast` writes it.
    if bind_source == "default":
        written_bind = FRESH_INSTALL_BIND
        if not is_loopback_address(bind):
            logger.warning(
                "Setup mode was reached on %s, but a fresh install listens on this machine "
                "only: web.bind: %s is written. Once setup completes this box stops "
                "answering the network; its owner sets web.bind (or starts the daemon with "
                "--bind) to listen anywhere else.", bind, written_bind,
            )
    else:
        written_bind = bind
    config["web"]["bind"] = written_bind
    if agent_name:
        config["system"]["name"] = agent_name

    # Gateway tokens → env file; enabled flags + whitelists → the yaml.
    # SPRINT G3: all three gateways, exactly the config shapes the
    # daemon's construction blocks read (gateway.telegram_enabled +
    # PROMETHEUS_TELEGRAM_TOKEN; gateway.slack.{enabled,allowed_channels}
    # + PROMETHEUS_SLACK_BOT_TOKEN/APP_TOKEN; gateway.discord.{enabled,
    # guild_ids} + PROMETHEUS_DISCORD_TOKEN).
    gateways_enabled: list[str] = []
    if telegram_token or (slack_bot_token and slack_app_token) or discord_token:
        from prometheus.config.env_file import set_env_value

        if telegram_token:
            set_env_value("PROMETHEUS_TELEGRAM_TOKEN", telegram_token)
            config["gateway"]["telegram_enabled"] = True
            # ALWAYS written, even when empty. A key that is present and empty
            # is a config the operator can see and fix; a key that is absent is
            # the thing that made absence mean permission in the first place.
            config["gateway"]["allowed_chat_ids"] = telegram_chat_ids
            if telegram_owner_ids:
                config["gateway"]["owner_user_ids"] = telegram_owner_ids
            gateways_enabled.append("telegram")
        if slack_bot_token and slack_app_token:
            set_env_value("PROMETHEUS_SLACK_BOT_TOKEN", slack_bot_token)
            set_env_value("PROMETHEUS_SLACK_APP_TOKEN", slack_app_token)
            config["gateway"]["slack"]["enabled"] = True
            config["gateway"]["slack"]["allowed_channels"] = slack_channels
            if slack_owner_user_ids:
                config["gateway"]["slack"]["owner_user_ids"] = slack_owner_user_ids
            gateways_enabled.append("slack")
        if discord_token:
            set_env_value("PROMETHEUS_DISCORD_TOKEN", discord_token)
            config["gateway"]["discord"]["enabled"] = True
            config["gateway"]["discord"]["guild_ids"] = discord_guild_ids
            if discord_owner_user_ids:
                config["gateway"]["discord"]["owner_user_ids"] = discord_owner_user_ids
            gateways_enabled.append("discord")
    telegram_token_saved = "telegram" in gateways_enabled

    cfg_path = get_config_dir() / "prometheus.yaml"
    # A new app install asks before every shell command and file write; a re-POST keeps what the first wrote.
    apply_permission_mode_policy(config, cfg_path)
    # backup_existing=False: setup mode only runs when no config existed
    # at boot, so the only thing a re-POST can overwrite is this same
    # call's earlier output — idempotent, no backup litter.
    write_config(config, cfg_path, backup_existing=False)

    identity: dict[str, str] | None = None
    if agent_name:
        from prometheus.cli.generate_identity import (
            detect_hardware,
            generate_identity_files,
        )

        identity = generate_identity_files(
            owner_name="User",
            hardware=detect_hardware(),
            overwrite=True,
            dest=get_config_dir(),
            agent_name=agent_name,
            persona=persona,
        )

    state.configured = True
    logger.info(
        "Setup configure applied: provider=%s base_url=%s model=%s "
        "agent_name=%s identity=%s gateways=%s (tokens saved to the env "
        "file, never logged) (config at %s)",
        provider, base_url, model, agent_name or "-",
        "generated" if identity else "skipped",
        ",".join(gateways_enabled) or "none",
        cfg_path,
    )
    return JSONResponse(status_code=200, content={
        "configured": True,
        "config_path": str(cfg_path),
        "provider": provider,
        "base_url": base_url or None,
        "model": model,
        "agent_name": agent_name or None,
        "identity": identity,
        "telegram_token_saved": telegram_token_saved,
        # Cloud path: which env var the daemon reads, and whether this call
        # wrote it. The value itself never appears here.
        "api_key_env": cloud_key_env,
        "api_key_saved": api_key_saved,
        # SPRINT G3: names only — the summary NEVER echoes token values.
        "gateways_enabled": gateways_enabled,
        "web": {
            "enabled": True,
            "api_port": api_port,
            "ws_port": ws_port,
            "bind": written_bind,
        },
    })


def _pair_with_local_secret(
    request: Request, code: str, pairing: PairingState, api_port: int, ws_port: int,
) -> JSONResponse:
    """Same-Mac pairing: the one-time secret from ``config/local_pairing.py``.

    Order matters. A browser, then a non-loopback peer or Host, is refused BEFORE the secret is compared
    or consumed, so a refused request leaves the secret for the real client. The peer must be loopback
    and so must the Host header: the first stops another machine, the second stops DNS rebinding.
    """
    from prometheus.config import api_token as api_token_module

    if request.headers.get("origin"):
        return refuse("browser_not_allowed", "this route is for the app on this Mac, not for a web page")
    if not (is_same_machine(request) and is_loopback_host_header(request.headers.get("host"))):
        logger.warning("Same-Mac pairing refused: the request did not come from this Mac")
        return refuse("not_loopback", "this pairing secret is only accepted from this Mac, over localhost")
    if not local_pairing.consume_if_matches(code):
        logger.warning("Same-Mac pairing attempt failed (wrong or already-used secret)")
        return refuse("invalid_code", "wrong or already-used pairing secret",
                      attempts_remaining=pairing.attempts_remaining)
    # Setup mode has no device registry (setup creates no ~/.prometheus state) and its mutations
    # authenticate with the global token, so the credential here IS the global token, by name. The
    # client trades it for an owner device token once the daemon is configured.
    token = api_token_module.issue_setup_credential(None).token
    logger.info("Same-Mac pairing successful (secret consumed; credential value never logged)")
    return JSONResponse(status_code=200, content={
        "token": token,
        "api_base_port": api_port,
        "ws_port": ws_port,
    })


def create_setup_app(
    pairing: PairingState,
    *,
    api_port: int | None = None,
    ws_port: int | None = None,
    bind: str | None = None,
    state: SetupModeState | None = None,
    on_complete: Any = None,
):
    """Build the setup-mode FastAPI app.

    Deliberately NOT the full ``prometheus.web.server.create_app`` with a
    flag: the real route surface must be unreachable in setup mode, so
    it simply is not mounted. Routes:

    - ``GET  /api/hello``           → (public) the six-field "is there a Prometheus here"
    - ``GET  /api/setup/status``    → mode + pairing availability + configured
    - ``POST /api/setup/pair``      → code → real API token
    - ``GET  /api/setup/detect``    → (authed) probe inference backends
    - ``POST /api/setup/configure`` → (authed) write config + identity
    - ``POST /api/setup/complete``  → (authed) verify config, flip to real daemon
    - anything else                 → 403 with an honest JSON body

    ``on_complete`` is called (after the /complete response is sent) to
    stop the serve loop; tests leave it None. ``bind`` is the address the
    server is (or will be) listening on — ``configure`` pins it into the config;
    it defaults to :func:`resolve_setup_choice`, and an invalid one raises
    :class:`~prometheus.web.bind.BindError`.
    """
    from prometheus import __version__
    from prometheus.web import hello as hello_mod

    api_port = api_port if api_port is not None else resolve_setup_port()
    ws_port = ws_port if ws_port is not None else resolve_setup_ws_port()
    resolved_bind = _as_resolved(bind)
    bind = resolved_bind.address
    state = state if state is not None else SetupModeState()

    app = FastAPI(
        title="Prometheus (setup mode)",
        docs_url=None, redoc_url=None, openapi_url=None,
    )
    # Same fail-closed rule as the main app: a mistyped query parameter is an error, not a
    # right-looking answer. Set before any route is registered. See web/strict_query.py.
    app.router.route_class = StrictQueryRoute

    # Whatever else goes wrong is still a coded answer, not a plain-text 500 a client has no word for. The
    # exception's MESSAGE is not logged or sent: a library's can carry a URL or a header, and a header carries a key.
    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        import traceback

        frames = traceback.extract_tb(exc.__traceback__)
        where = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "unknown"
        logger.error("setup: unexpected %s on %s %s (at %s)", type(exc).__name__, request.method,
                     request.url.path, where)
        return refuse("internal_error", "something went wrong inside the daemon; see its log")

    # Public like the pairing routes below, and there is no bearer gate here to refuse a browser or
    # limit a peer, so the shared route does both itself (web/hello.py).
    _hello_limiter = hello_mod.new_limiter()

    @app.get("/api/hello")
    async def hello(request: Request) -> JSONResponse:
        return hello_mod.hello_response(
            request, _hello_limiter, lambda: hello_mod.build_hello(None, setup_mode=True))

    # A request to join needs an operator who could approve it, and a fresh install has none: the first
    # device pairs with the six-digit code or the same-Mac secret below. Said in the contract's words, so
    # a client sees the same refusal here as on a daemon that has turned requests off.
    @app.post("/api/pair/requests")
    async def pair_requests_unavailable() -> JSONResponse:
        return refuse("pairing_unavailable",
                      "this daemon is in setup mode: pair with the six-digit code, or finish setup first")

    @app.get("/api/setup/status")
    async def setup_status() -> dict[str, Any]:
        return {
            "setup_mode": True,
            "configured": state.configured,
            "pairing": pairing.status(),
            "version": __version__,
            # What this setup can do that an older one cannot, so a client offers it only here (Beacon's local
            # choice, docs/contracts/setup-probe.md).
            "features": ["local_probe"],
        }

    @app.post("/api/setup/pair")
    async def setup_pair(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict) or not str(body.get("code") or "").strip():
            return refuse("bad_request", 'expected a JSON body: {"code": "<6 digits>"}', fields=["code"])
        code = str(body["code"]).strip()
        # A same-Mac client (Beacon, on the app install) sends the one-time FILE secret here instead of the
        # six-digit code. It never goes through ``pairing.attempt``: a wrong secret must not burn the
        # six-digit code's attempts, and the six-digit lockout or expiry must not block the secret.
        if local_pairing.enabled() and local_pairing.is_secret_shaped(code):
            return _pair_with_local_secret(request, code, pairing, api_port, ws_port)
        ok, reason = pairing.attempt(code)
        if ok:
            from prometheus.config.api_token import ensure_api_token
            from prometheus.config.env_file import get_env_file_path

            token, minted = ensure_api_token(None)
            logger.info(
                "Pairing successful — API token %s and persisted to %s "
                "(token value never logged)",
                "minted" if minted else "reused",
                get_env_file_path(),
            )
            return JSONResponse(status_code=200, content={
                "token": token,
                "api_base_port": api_port,
                "ws_port": ws_port,
            })
        if reason == "invalid_code":
            logger.warning(
                "Pairing attempt failed (wrong code) — %d attempt(s) remaining",
                pairing.attempts_remaining,
            )
            return refuse("invalid_code",
                          f"wrong pairing code — {pairing.attempts_remaining} attempt(s) remaining",
                          attempts_remaining=pairing.attempts_remaining)
        detail = {
            "pairing_used": "this pairing code was already used — restart the "
                            "daemon to mint a new one",
            "pairing_expired": "the pairing code expired (15 min) — restart "
                               "the daemon to mint a new one",
            "pairing_locked": "pairing is locked (too many failed attempts) — "
                              "restart the daemon to re-enable it",
        }[reason]
        logger.warning("Pairing attempt rejected: %s", reason)
        return refuse(reason, detail)

    # ── Phase 2: remotely drivable setup (authed) ───────────────────────

    @app.get("/api/setup/detect")
    def setup_detect(request: Request, base_url: str | None = None):
        # Sync endpoint on purpose: detection is blocking urllib probing;
        # FastAPI runs `def` endpoints in its threadpool.
        denied = _setup_auth_error(request)
        if denied is not None:
            return denied
        from prometheus.cli.init import (
            detect_local_servers,
            remote_server_candidates,
        )

        from concurrent.futures import ThreadPoolExecutor

        from prometheus.providers import local_probe

        # `backends` is the old detector's answer, unchanged for clients that read it; `local` is the look (or the
        # probe of the one address) that says what each app is and why nothing is usable (docs/contracts/
        # setup-probe.md). Both run at once.
        with ThreadPoolExecutor(max_workers=2) as pool:
            if base_url is not None:
                url = base_url.strip().rstrip("/")
                if not url.startswith(("http://", "https://")):
                    return refuse("bad_base_url", "base_url must start with http:// or https://",
                                  fields=["base_url"])
                look = pool.submit(local_probe.probe_target, url)
                servers = detect_local_servers(
                    timeout=3.0, candidates=remote_server_candidates(url),
                )
            else:
                look = pool.submit(local_probe.look_here)
                servers = detect_local_servers(timeout=1.0, candidates=local_probe.legacy_candidates())
            local = look.result().as_dict()
        # The cloud presets ride along so a client can offer "no GPU? use a
        # cloud provider" without a second round-trip. Names only:
        # key_present says whether the daemon already holds the key, the
        # value is never read into this response.
        import os

        from prometheus.cli.init import _CLOUD_FAST_PROVIDERS
        from prometheus.config.env_file import get_env_file_path, parse_env_file

        try:
            env_path = get_env_file_path()
            in_file = parse_env_file(env_path) if env_path.exists() else {}
        except Exception:
            in_file = {}
        cloud = [
            {
                "provider": name,
                "api_key_env": key_env,
                "default_model": default_model,
                "key_present": bool(os.environ.get(key_env) or in_file.get(key_env)),
            }
            for name, (key_env, default_model, _limit) in _CLOUD_FAST_PROVIDERS.items()
        ]
        return JSONResponse(status_code=200, content={
            "backends": [_backend_payload(s) for s in servers],
            "cloud_providers": cloud,
            "local": local,
        })

    @app.post("/api/setup/probe")
    async def setup_probe(request: Request) -> JSONResponse:
        """What AI app runs on the one computer someone typed, and whether it is usable (docs/contracts/setup-probe.md).

        Probing is blocking socket work, so it runs in a thread. GETs to fixed paths only, no redirects, a size cap,
        and only parsed fields come back: the route cannot be used to read pages it was not built for.
        """
        denied = _setup_auth_error(request)
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            return refuse("bad_request", "send JSON: {\"target\": \"<a computer's name or address>\"}")
        target = body.get("target") if isinstance(body, dict) else None
        if not isinstance(target, str) or not target.strip():
            return refuse("bad_request", "target is required, as text", fields=["target"])
        import asyncio

        from prometheus.providers import local_probe

        if local_probe.parse_target(target) is None:
            return refuse("bad_target", "a target names one computer: a name or an address, with an optional port, "
                          "or an http(s) address with no path", fields=["target"])
        answer = await asyncio.to_thread(local_probe.probe_target, target)
        return JSONResponse(status_code=200, content=answer.as_dict())

    @app.post("/api/setup/check-key")
    async def setup_check_key(request: Request) -> JSONResponse:
        """Does this cloud key work? Asked BEFORE ``configure`` (Beacon's O9 contract).

        ``{"provider": "openrouter" | "anthropic" | "openai" | "gemini" | "xai", "api_key": "<key>"}`` →
        ``200 {"result": "ok" | "bad_key" | "no_credit" | "unreachable", "status"?, "detail"?}``.
        Master token required. Fixed destinations only (``providers/key_check.py``): there is no ``base_url`` on
        this route and one is refused, so it cannot be turned into an authenticated proxy. Writes nothing, and the
        key appears nowhere but the provider's auth header — not here, not in the answer, not in a log line.
        """
        denied = _setup_auth_error(request)
        if denied is not None:
            return denied
        from prometheus.providers import key_check

        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict):
            return refuse("bad_request", 'expected a JSON body: {"provider", "api_key"}')
        if "base_url" in body:
            return refuse("unexpected_base_url",
                          "the key check calls each provider's own address; it takes no base_url",
                          fields=["base_url"])
        provider, api_key = body.get("provider"), body.get("api_key")
        if not isinstance(provider, str) or not provider.strip():
            return refuse("bad_request", "provider is required (a string)", fields=["provider"])
        if provider.strip() not in key_check.CHECKABLE_PROVIDERS:
            return refuse("unsupported_provider",
                          f"the key check knows {', '.join(key_check.CHECKABLE_PROVIDERS)}", fields=["provider"])
        if not isinstance(api_key, str) or not api_key.strip():
            return refuse("bad_request", "api_key is required (a non-empty string)", fields=["api_key"])
        # Blocking HTTP to the provider, off the event loop.
        verdict = await asyncio.to_thread(key_check.check_provider_key, provider.strip(), api_key.strip())
        return JSONResponse(status_code=200, content=verdict.as_dict())

    @app.post("/api/setup/configure")
    async def setup_configure(request: Request) -> JSONResponse:
        denied = _setup_auth_error(request)
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict):
            return refuse(
                "bad_request",
                'expected a JSON body: {"provider", "base_url" '
                '(local providers) | "api_key"? (cloud providers), '
                '"model", "agent_name"?, "persona"?, '
                '"telegram_token"?, "slack_bot_token"?, '
                '"slack_app_token"?, "slack_channels"?, '
                '"discord_token"?, "discord_guild_ids"?, '
                '"telegram_owner_ids"?, "slack_owner_user_ids"?, '
                '"discord_owner_user_ids"?}')
        # Blocking work (backend re-probe, file writes) off the event loop.
        try:
            return await asyncio.to_thread(
                _apply_configure, body, api_port=api_port, ws_port=ws_port,
                bind=bind, bind_source=resolved_bind.source, state=state,
            )
        except OSError as exc:
            # The disk, not the request: a read-only folder, a full disk, a permission. The reason is the OS's own
            # words; the request body (keys and tokens) is never in it.
            logger.error("setup: configure could not write: %s", type(exc).__name__)
            where = f" ({exc.filename})" if getattr(exc, "filename", None) else ""
            return refuse("config_write_failed",
                          f"could not write the settings{where}: {exc.strerror or type(exc).__name__}")

    @app.post("/api/setup/complete")
    async def setup_complete(request: Request) -> JSONResponse:
        denied = _setup_auth_error(request)
        if denied is not None:
            return denied
        import yaml

        cfg_file = find_config_file(None)
        parsed: Any = None
        if cfg_file is not None:
            try:
                parsed = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError) as exc:
                # "not_configured" is what the caller is told either way, but
                # a malformed config and an absent one need different fixes
                # and the operator has to be able to tell which they have.
                logger.error(
                    "setup: UNREADABLE — %s exists but could not be parsed "
                    "(%s: %s); answering not_configured",
                    cfg_file, type(exc).__name__, exc,
                )
                parsed = None
        if not isinstance(parsed, dict) or not parsed.get("model"):
            return refuse("not_configured", "no valid prometheus.yaml found — POST /api/setup/configure first")

        state.restart_requested = True
        logger.info(
            "Setup complete — config verified at %s; handing off to the "
            "real daemon (this process).", cfg_file,
        )

        async def _shutdown() -> None:
            # Runs AFTER the response body is sent (starlette background
            # task); the short sleep lets the socket flush before the
            # serve loop starts tearing down.
            await asyncio.sleep(0.3)
            if on_complete is not None:
                on_complete()

        return JSONResponse(
            status_code=200,
            content={
                "restarting": True,
                "detail": "setup verified — the real daemon is starting in "
                          "this process. Poll /api/status with your bearer "
                          "token until it answers 200.",
            },
            background=BackgroundTask(_shutdown),
        )

    # Everything else — the whole real daemon surface — does not exist
    # here. One honest answer for all of it.
    @app.api_route(
        "/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
    )
    async def setup_mode_catch_all(path: str) -> JSONResponse:
        return refuse("setup_mode",
                      "the daemon is in setup mode — only /api/setup/* is "
                      "available. Finish `oara setup` on the host, "
                      "then restart `oara daemon`.")

    return app


# ---------------------------------------------------------------------------
# Banner + entry point
# ---------------------------------------------------------------------------


def format_pairing_banner(code: str, api_port: int, bind: str | None = None) -> str:
    """The print-ONCE pairing banner (style: format_minted_banner).

    *bind* is the address setup mode listens on. Left out (or any non-loopback
    address) the text is unchanged; on a loopback address it must not send the
    reader to a Tailscale or LAN address that is not listening.
    """
    import socket

    from prometheus.config.api_token import BEACON_DOWNLOAD_URL

    host = socket.gethostname()
    bar = "=" * 68
    if bind is not None and is_loopback_address(bind):
        where = (
            f"  Pair from Beacon on THIS machine: address {format_host_port(bind, api_port)}\n"
            "  (setup is listening on this machine only) + the code above.\n"
            "  Setting it up from another computer? Restart with\n"
            "  `oara daemon --bind 0.0.0.0` (it keeps listening there afterwards).\n"
        )
    else:
        where = (
            f"  Pair from Beacon: address {host}:{api_port} (or this machine's\n"
            "  Tailscale / LAN address) + the code above.\n"
        )
    return (
        f"\n{bar}\n"
        "  PROMETHEUS IS IN SETUP MODE — no configuration found\n"
        "\n"
        "  Pairing code (printed once — valid 15 min, one client, 5 tries):\n"
        f"\n    {code}\n\n"
        f"{where}"
        f"  Don't have Beacon yet?  {BEACON_DOWNLOAD_URL}\n"
        "  Or set up here instead:  oara setup\n"
        "  Expired or locked? Restart `oara daemon` for a new code.\n"
        f"{bar}\n"
    )


async def _serve_setup_mode(
    pairing: PairingState, state: SetupModeState, api_port: int,
    bind: "str | ResolvedBind | None" = None,
) -> None:
    """Run uvicorn until SIGTERM/SIGINT or setup-complete; exits cleanly.

    *bind* is the listen address (default: :func:`resolve_setup_choice`), as an
    address or the :class:`ResolvedBind` that says what chose it. On a
    loopback address the Host-header check sits in front of the whole app.
    """
    import uvicorn

    resolved = _as_resolved(bind)
    address = resolved.address
    server_box: dict[str, Any] = {}

    def stop_server() -> None:
        srv = server_box.get("server")
        if srv is not None:
            srv.should_exit = True

    app = create_setup_app(
        pairing, api_port=api_port, bind=resolved, state=state, on_complete=stop_server,
    )
    # Built where the daemon builds its own, so setup mode gets the same answer about whose forwarded
    # headers to believe (nobody's: there is no config yet to name a proxy). web/serving.py says why.
    from prometheus.web.serving import serve_config

    server = uvicorn.Server(serve_config(app, address, api_port))
    server_box["server"] = server

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        # uvicorn installs its own handlers only when run() owns the loop;
        # serving inside our loop means we wire shutdown explicitly.
        loop.add_signal_handler(
            sig, lambda s=sig: setattr(server, "should_exit", True)
        )
    await server.serve()


def missing_web_stack() -> list[str]:
    """What setup mode needs to serve and cannot import: fastapi (checked at
    module load, above) and uvicorn (imported only once serving starts, so it
    would otherwise fail as a traceback after the banner)."""
    missing = [] if _FASTAPI_AVAILABLE else ["fastapi"]
    try:  # an import, not find_spec: a present-but-broken uvicorn counts too
        import uvicorn  # noqa: F401
    except ImportError:
        missing.append("uvicorn")
    return missing


def run_setup_mode(bind: "str | ResolvedBind | None" = None) -> int | str:
    """Entry point: `oara daemon` found no config.

    *bind* is the listen address the caller already resolved (``--bind`` >
    ``PROMETHEUS_WEB_BIND`` > 0.0.0.0, see :func:`resolve_setup_choice`, which
    also says what chose it); when omitted it is resolved here from the environment.

    Boots the pairing-only server, prints the pairing code banner ONCE,
    serves until SIGTERM/SIGINT — or until a paired client finishes
    ``POST /api/setup/complete``, in which case :data:`SETUP_COMPLETE`
    is returned instead of an exit code and ``daemon.main()`` falls
    through into the real daemon boot in the same process.

    Creates no ~/.prometheus state up front; the only writes happen on
    an explicit pair (env-file token) or configure (config/identity).
    """
    missing = missing_web_stack()
    if missing:
        print(
            "No configuration found, and setup mode needs the web API to "
            "serve the pairing API — but "
            f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} "
            "not installed in this environment.\n"
            "Install the web stack:  pip install 'oara-prometheus[web]'\n"
            "or set up directly:     oara setup",
        )
        return 1

    api_port = resolve_setup_port()
    resolved = _as_resolved(bind)
    address = resolved.address
    pairing = PairingState()
    state = SetupModeState()

    # The app install starts under launchd, so nobody sees the banner below. A one-time secret in a file
    # only this user can read is how Beacon on the same Mac pairs. Minted idempotently: a restart before
    # Beacon has paired keeps the same secret. A failure here costs only the automatic path.
    if local_pairing.enabled():
        try:
            local_pairing.mint_secret()
        except (local_pairing.PairingFileError, OSError) as exc:
            logger.error("could not prepare the same-Mac pairing secret (%s); "
                         "pair with the six-digit code instead", exc)
        # pair.fp says what this hello says: the fingerprint of a key that ALREADY exists, or nothing. Setup mode
        # makes no key (a key is ~/.prometheus state), so a fresh install has none and an earlier pair.fp goes.
        from prometheus.config.instance_key import instance_fingerprint
        local_pairing.publish_fingerprint(instance_fingerprint())

    logger.warning(
        "No prometheus.yaml found — starting in SETUP MODE (pairing-only "
        "API on %s; the full daemon surface is NOT running). Run "
        "`oara setup` to configure, then restart the daemon — or "
        "drive the whole setup from a paired client (Beacon).",
        format_host_port(address, api_port),
    )
    wide = all_interfaces_warning(address)
    if wide:
        logger.warning(wide)
    print(format_pairing_banner(pairing.code, api_port, address), flush=True)

    try:
        asyncio.run(_serve_setup_mode(pairing, state, api_port, resolved))
    except KeyboardInterrupt:  # pragma: no cover — belt and braces
        pass
    if state.restart_requested:
        logger.info("Setup-mode server stopped — restarting as the real daemon.")
        return SETUP_COMPLETE
    logger.info("Setup-mode server stopped.")
    return 0
