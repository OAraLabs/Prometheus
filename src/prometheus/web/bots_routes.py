"""Owner-only REST routes for the declarative Bots roster (WP-X.48).

Every route here is classified ``OPERATOR_ONLY`` in ``web/route_access.py``:
scoped devices and advisory pillars are refused 403 by the default-deny gate.

Routes:
- ``GET    /api/bots``               — list validated bot packages, spend, grant counts & load errors
- ``POST   /api/bots/reload``        — re-scan and validate bot manifests from disk
- ``GET    /api/bots/{bot_id}``      — inspect one bot plus its strictly bot-scoped grants
- ``DELETE /api/bots/{bot_id}/grants`` — revoke all remembered grants scoped strictly to ``bot_id``
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from prometheus.config.paths import config_dir_path
from prometheus.engine import pause as _pause

_BOT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _get_gate(app: FastAPI) -> Any | None:
    queue = getattr(app.state, "approval_queue", None)
    if queue is not None:
        gate = getattr(queue, "_security_gate", None)
        if gate is not None:
            return gate
    return getattr(app.state, "security_gate", None)


def _bot_grants(gate: Any | None, bot_id: str) -> list[dict[str, Any]]:
    if gate is None or not hasattr(gate, "list_grants"):
        return []
    out: list[dict[str, Any]] = []
    for g in gate.list_grants():
        if getattr(g, "bot_id", None) != bot_id:
            continue
        out.append(
            {
                "id": g.grant_id,
                "kind": g.kind,
                "value": g.value,
                "tool": g.tool_name,
                "scope": g.scope,
                "bot_id": g.bot_id,
                "created_at": g.created_at,
                "request_id": g.request_id,
                "describes": g.describe(),
            }
        )
    return out


def _serialize_bot(
    manifest: Any,
    *,
    ledger: Any,
    grants_count: int,
    paused: bool,
) -> dict[str, Any]:
    spent = ledger.spent_today(manifest.id)
    remaining = ledger.remaining_usd(manifest.id, manifest.limits.spend_daily_usd)
    ns = manifest.memory_namespace()
    return {
        "id": manifest.id,
        "name": manifest.name,
        "deployment": manifest.deployment,
        "exposure": manifest.exposure,
        "memory": manifest.memory,
        "can_read_main_memory": ns.can_read_main_memory,
        "can_write_main_memory": ns.can_write_main_memory,
        "profile": manifest.profile,
        "enabled": manifest.enabled,
        "paused": paused,
        "workspace": str(manifest.workspace),
        "model": {
            "backend": manifest.model.backend,
            "plan": manifest.model.plan,
            "model": manifest.model.model,
        },
        "limits": {
            "spend_daily_usd": manifest.limits.spend_daily_usd,
            "max_turns_per_run": manifest.limits.max_turns_per_run,
        },
        "spent_today_usd": round(spent, 4),
        "remaining_usd": round(remaining, 4),
        "grants_count": grants_count,
        "allowed_tools": list(manifest.allowed_tools),
        "extra_critical": {
            "tools": list(manifest.extra_critical.tools),
            "commands": list(manifest.extra_critical.commands),
            "paths": list(manifest.extra_critical.paths),
        },
        "routines": [
            {
                "id": r.id,
                "schedule": r.schedule,
                "enabled": r.enabled,
            }
            for r in manifest.routines
        ],
    }


def register_bots_routes(
    app: FastAPI,
    *,
    config_provider: Callable[[], dict[str, Any]],
    bots_dir: Path | None = None,
) -> None:
    """Register owner-only ``/api/bots*`` roster routes on *app*."""

    def _registry_and_ledger(*, reload_manifests: bool = False) -> tuple[Any, Any]:
        # Lazy import preserves WP-X.48 D3: booting Prometheus or constructing the
        # FastAPI app never imports prometheus.bots until an /api/bots route runs.
        from prometheus.bots import BotRegistry, BotSpendLedger

        cfg = config_provider() or {}
        reg = getattr(app.state, "bot_registry", None)
        if not isinstance(reg, BotRegistry):
            resolved_dir = bots_dir if bots_dir is not None else (config_dir_path() / "bots")
            reg = BotRegistry(
                bots_dir=resolved_dir,
                config=cfg,
                env=os.environ,
            )
            reg.reload()
            app.state.bot_registry = reg
        elif reload_manifests:
            reg.reload()
        ledger = getattr(app.state, "bot_spend_ledger", None)
        if not isinstance(ledger, BotSpendLedger):
            ledger = BotSpendLedger()
            app.state.bot_spend_ledger = ledger
        return reg, ledger

    def _roster_payload(*, reload_manifests: bool) -> dict[str, Any]:
        reg, ledger = _registry_and_ledger(reload_manifests=reload_manifests)
        gate = _get_gate(app)
        paused = _pause.current() is not None
        bots = [
            _serialize_bot(
                m,
                ledger=ledger,
                grants_count=len(_bot_grants(gate, m.id)),
                paused=paused,
            )
            for m in reg.list_manifests()
        ]
        return {
            "bots": bots,
            "errors": reg.errors(),
            "paused": paused,
            "bots_dir": str(reg.bots_dir),
        }

    @app.get("/api/bots")
    async def list_bots() -> Any:
        return _roster_payload(reload_manifests=True)

    @app.post("/api/bots/reload")
    async def reload_bots() -> Any:
        return _roster_payload(reload_manifests=True)

    @app.get("/api/bots/{bot_id}")
    async def get_bot(bot_id: str) -> Any:
        clean_id = (bot_id or "").strip().lower()
        if not _BOT_ID_RE.fullmatch(clean_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        reg, ledger = _registry_and_ledger(reload_manifests=True)
        manifest = reg.get(clean_id)
        if manifest is None:
            return JSONResponse(status_code=404, content={"error": f"unknown bot: {clean_id!r}"})
        gate = _get_gate(app)
        paused = _pause.current() is not None
        grants = _bot_grants(gate, manifest.id)
        return {
            "bot": _serialize_bot(
                manifest,
                ledger=ledger,
                grants_count=len(grants),
                paused=paused,
            ),
            "grants": grants,
            "paused": paused,
        }

    @app.delete("/api/bots/{bot_id}/grants")
    async def revoke_bot_grants(bot_id: str) -> Any:
        clean_id = (bot_id or "").strip().lower()
        if not _BOT_ID_RE.fullmatch(clean_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        reg, _ledger = _registry_and_ledger(reload_manifests=True)
        gate = _get_gate(app)
        matching = (
            [g for g in gate.list_grants() if getattr(g, "bot_id", None) == clean_id]
            if gate is not None and hasattr(gate, "list_grants")
            else []
        )
        # Allow revoking orphaned grants even if the bot manifest was removed or broken.
        if reg.get(clean_id) is None and not matching:
            return JSONResponse(status_code=404, content={"error": f"unknown bot: {clean_id!r}"})
        if gate is None:
            return {"ok": True, "bot_id": clean_id, "revoked_count": 0, "revoked_ids": []}
        revoked_ids: list[str] = []
        for g in matching:
            if gate.remove_grant(g.grant_id):
                revoked_ids.append(g.grant_id)
        return {
            "ok": True,
            "bot_id": clean_id,
            "revoked_count": len(revoked_ids),
            "revoked_ids": revoked_ids,
        }
