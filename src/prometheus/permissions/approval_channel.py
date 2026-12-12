"""Whether anything can answer an approval prompt here, in words an operator can act on.

``security.approval_queue.enabled`` ships ``false``, and the daemon builds the queue only when at least one answering
surface is active — either the Telegram gateway, or an authenticated web control plane (Beacon Desktop/iOS over
REST/WS) whose API token the agent's shell cannot read. With no queue, ``SecurityGate.request_approval`` returns False
at once, so every call that needs an approval (a third-party MCP tool, a write or a shell command in ``strict`` or
``cautious`` mode, a network or install command in a background turn) is refused within seconds as "Permission denied"
and nothing is ever listed to approve. ``cautious`` reads as "asks the owner" and behaves as "refuses everything".
``oara doctor`` and the daemon's startup warning both read this, so they cannot disagree about it (the shape of
``gateway/owners.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: The one mode that never reaches an approval tier. Every other mode can.
AUTONOMOUS = "autonomous"


@dataclass(frozen=True)
class ApprovalGap:
    message: str   # what is true now, plainly
    fix: str       # what to do, naming the keys


def _read_floor_complete(config: dict[str, Any] | None) -> tuple[bool, str]:
    """Return ``(complete_and_active, detail)`` for the bash READ floor only.

    Queries ``floor_report(write_mode="off")`` so the write floor is not probed
    unnecessarily. Requires BOTH ``STATE_ACTIVE`` and a non-stale / complete
    profile (neither ``STALE PROFILE`` nor ``outside the profile`` in detail),
    so a stale AppArmor profile that allows renaming ``~/.config`` or writing
    ``devices.db`` does not pass as safe for web-only approvals.
    """
    from prometheus.permissions import confinement as _c

    sec = (config or {}).get("security", {}) or {}
    rep = _c.floor_report(
        read_mode=sec.get("bash_confinement", "auto"),
        write_mode=_c.WRITE_MODE_OFF,
    )
    block = rep.get("bash_read_floor")
    if not isinstance(block, dict):
        return False, "bash read floor state unavailable"
    state = block.get("state")
    detail = str(block.get("detail") or "")
    if state != _c.STATE_ACTIVE:
        return False, detail or f"state={state}"
    low = detail.lower()
    if "stale profile" in low or "outside the profile" in low:
        return False, detail
    return True, detail


def web_approval_block_reason(
    config: dict[str, Any] | None,
    *,
    read_floor_active: bool | None = None,
) -> str | None:
    """Why a web-only (no Telegram) approval queue MUST NOT be built, or None when safe.

    A web-only queue is safe ONLY when the web control plane really authenticates AND the
    agent's own shell cannot read the web API token (or tamper with ``devices.db``) —
    otherwise a confined shell reaching loopback could ``POST /api/approvals/{id}/approve``
    on its own blocked call.
    """
    from prometheus.config.api_token import (
        TOKEN_ENV_VAR,
        TOKEN_FILE_ENV_VAR,
        _deliberately_open,
        _under_the_env_floor,
        token_exposure,
        token_location_warning,
    )
    from prometheus.config.env_file import get_env_file_path
    from prometheus.security.env_scrub import launch_env_secret_names

    web_cfg = (config or {}).get("web") or {}
    in_config_token = web_cfg.get("api_token") if isinstance(web_cfg, dict) else None

    # Deliberately open: explicit empty/whitespace token in YAML or env.
    if _deliberately_open(config) or (
        isinstance(in_config_token, str) and in_config_token.strip() == ""
    ):
        return (
            "web.enabled is true but the web control plane is deliberately open (empty API token), "
            "so the agent's shell could approve its own blocked calls over loopback"
        )

    # Non-None YAML token (including non-string YAML values like integers) sits plaintext in prometheus.yaml.
    if in_config_token is not None:
        return (
            "web.enabled is true but web.api_token is set in prometheus.yaml, which the agent's shell "
            "can read to approve its own blocked calls"
        )

    # Launch-environment token (macOS KERN_PROCARGS2 / shell profile re-sourcing, or dumpable Linux).
    launch_secrets = set(launch_env_secret_names())
    for var in (TOKEN_ENV_VAR, TOKEN_FILE_ENV_VAR):
        if var in launch_secrets:
            return (
                f"web.enabled is true but {var} was inherited from the launch environment rather than "
                "~/.config/prometheus/env, so the agent's shell could read it and approve its own blocked calls"
            )

    # Bash read floor must be active AND complete (non-stale, covering ~/.config rename & devices.db).
    if read_floor_active is None:
        floor_ok, floor_detail = _read_floor_complete(config)
    else:
        floor_ok, floor_detail = bool(read_floor_active), ""
    if not floor_ok:
        suffix = f" ({floor_detail})" if floor_detail else ""
        return (
            f"web.enabled is true without a complete active bash read floor{suffix}, so the agent's "
            "shell could read the web API token or tamper with devices.db to approve its own blocked calls"
        )

    # Pre-mint & post-mint env-file location check: even before first-boot mint writes a token,
    # a moved PROMETHEUS_ENV_FILE / XDG_CONFIG_HOME outside ~/.config/<name>/*env is shell-readable.
    env_path = get_env_file_path()
    if not _under_the_env_floor(env_path):
        return (
            "web.enabled is true but the env file path is outside ~/.config/<name>/*env, "
            "so the agent's shell could read the web API token and approve its own blocked calls"
        )

    if token_location_warning(config, read_floor_active=True) is not None:
        reasons = "; ".join(token_exposure(config)) or "the web API token is readable by the agent's shell"
        return (
            f"web.enabled is true but the web API token is readable by the agent's shell ({reasons}), "
            "so the agent could approve its own blocked calls"
        )
    return None


def approval_channel_gap(
    config: dict[str, Any] | None,
    *,
    queue_built: bool | None = None,
    read_floor_active: bool | None = None,
) -> ApprovalGap | None:
    """Why no approval prompt could be answered, or None when something can.

    *queue_built* is the daemon's own knowledge at boot (was the queue actually constructed?). ``oara doctor``
    has only the config, so it passes None and the answer is what the daemon WOULD build from it.
    """
    from prometheus.config.api_token import token_location_fix
    from prometheus.config.shipped_defaults import resolve_telegram_enabled

    security = (config or {}).get("security") or {}
    mode = str(security.get("permission_mode", "default")).strip().lower()
    if mode == AUTONOMOUS:
        return None  # asks nothing, so there is nothing to answer
    queue_cfg = security.get("approval_queue") or {}
    enabled = bool(queue_cfg.get("enabled", False)) if isinstance(queue_cfg, dict) else False
    telegram = resolve_telegram_enabled((config or {}).get("gateway") or {})
    web_cfg = (config or {}).get("web") or {}
    web_enabled = bool(web_cfg.get("enabled", False)) if isinstance(web_cfg, dict) else False

    web_block = (
        web_approval_block_reason(config, read_floor_active=read_floor_active)
        if (enabled and web_enabled and not telegram)
        else None
    )
    web_safe = web_enabled and web_block is None
    has_surface = telegram or web_safe

    if queue_built is True or (queue_built is None and enabled and has_surface):
        return None

    fix = (
        "Set security.approval_queue.enabled: true with an authenticated web control plane for Beacon "
        "(web.enabled: true, bash read floor active, token in ~/.config/prometheus/env) or the "
        "Telegram gateway (gateway.telegram_enabled: true with gateway.owner_user_ids for /approve); "
        "or set security.permission_mode: autonomous if you accept that nothing asks."
    )
    if not enabled:
        why = "security.approval_queue.enabled is false, which is how Prometheus ships"
    elif web_block is not None:
        why = f"security.approval_queue.enabled is true, but {web_block}"
        fix = (
            f"{token_location_fix()} Ensure the bash read floor is active and complete, unset any "
            "launch-environment PROMETHEUS_API_TOKEN override, or enable the Telegram gateway with "
            "gateway.owner_user_ids."
        )
    elif not has_surface:
        why = (
            "security.approval_queue.enabled is true, but neither the web control plane (web.enabled) "
            "nor the Telegram gateway (gateway.telegram_enabled) is enabled, so nothing can answer"
        )
    elif telegram and not web_enabled:
        why = "security.approval_queue.enabled is true, but the Telegram gateway did not start, so the queue was not built"
    elif web_enabled and not telegram:
        why = "security.approval_queue.enabled is true, but the web control plane did not start, so the queue was not built"
    else:
        why = (
            "security.approval_queue.enabled is true, but neither the web control plane nor the Telegram "
            "gateway started, so the queue was not built"
        )
    return ApprovalGap(
        message=(f"nothing here can answer an approval prompt ({why}). Every call that needs an approval is "
                 f"refused within seconds as \"Permission denied\" and none is ever listed to approve: third-party "
                 f"MCP tools, writes and shell commands in cautious or strict mode ({mode!r} here), and network or "
                 f"install commands in background turns"),
        fix=fix,
    )
