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


def web_approval_block_reason(
    config: dict[str, Any] | None,
    *,
    read_floor_active: bool | None = None,
) -> str | None:
    """Why a web-only (no Telegram) approval queue MUST NOT be built, or None when safe.

    A web-only queue is safe ONLY when the web control plane really authenticates AND the
    agent's own shell cannot read the web API token — otherwise a confined shell reaching
    loopback could ``POST /api/approvals/{id}/approve`` on its own blocked call.
    """
    from prometheus.config.api_token import (
        _deliberately_open,
        read_floor_is_active,
        token_exposure,
        token_location_warning,
    )

    if _deliberately_open(config):
        return (
            "web.enabled is true but the web control plane is deliberately open (empty API token), "
            "so the agent's shell could approve its own blocked calls over loopback"
        )
    floor_active = read_floor_is_active(config) if read_floor_active is None else bool(read_floor_active)
    if not floor_active:
        return (
            "web.enabled is true without an active bash read floor, so the agent's shell could read "
            "the web API token and approve its own blocked calls"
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
            f"{token_location_fix()} Ensure the bash read floor is active and remove any blank API token "
            "override, or enable the Telegram gateway with gateway.owner_user_ids."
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
