"""The Pillars settings routes (capability ``pillars``; Pillars settings contract v1, 2026-12-23).

* ``GET /api/pillars``: ``{"pillars": [ ... ]}``, one object per configured pillar: mode, state, what it said about
  itself when it started, whether it reads messages, and seven days of counts (``pillars/stats.py``).
* ``PUT /api/pillars/{pillar_id}``: ``{"mode": "off" | "watch" | "help"}`` and/or ``{"reads_messages": true | false}``.
  Answers with the same object as GET. Applies from the next message, with no restart; a turn already running
  finishes as it started (``pillars/live.py``).

**Who may call:** the owner only. Both routes are in ``route_access.OPERATOR_ONLY``, so a chat-only device gets
``403 operator_only`` before these run: ``reads_messages`` decides whether the owner's messages reach a local model.

**What is saved:** only ``pillars.shadow.enabled``, ``.apply`` (help writes ``[skill_surface]``; skills only) and
``.content``, with the comment-preserving
config edit (``web/network.persist_values``: every other byte kept, verified, atomic, never created). The runtime
config dict, which carries merged environment secrets, is never written to disk. A change that cannot be saved is
not applied either (``409 not_saved``), so the file and the running daemon never disagree.

**What is never returned or accepted:** the pillar's command line. It is set in the config file only.

Everything that can block (the save, building or closing the seam, the stats read) runs in a thread.

Source: novel code for Prometheus, 2026-12-23.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

_NO_STORE = {"Cache-Control": "no-store"}


def _caller(request: Request) -> str:
    identity = getattr(request.state, "device_identity", None)
    return "the global token" if identity is None else f"device {identity.id}"


async def _read_capped(request: Request, cap: int) -> bytes | None:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > cap:
            return None
    return bytes(body)


def _persist(config_path: Any, values: dict[tuple[str, ...], bool]) -> None:
    """Save *values* into the config file, or raise ``Refused(409, not_saved)`` with the file unchanged."""
    from prometheus.pillars.settings import Refused
    from prometheus.web.network import PersistError, persist_values

    if not config_path:
        raise Refused(409, "not_saved", "This Prometheus was not started from a config file, so the change "
                                        "cannot be saved. Nothing changed.")
    try:
        persist_values(config_path, values, "pillars.shadow")
    except PersistError as exc:
        logger.warning("pillars: could not save the change: %s", exc)
        raise Refused(409, "not_saved", "The change could not be saved to the config file. Nothing "
                                        "changed.") from exc


def register_pillars_routes(app: Any) -> None:
    """Register the two routes on *app*. The live slot is ``app.state.shadow_slot`` (set by the launcher from the
    loop context); without one a change is still checked and saved, and there is no seam to switch."""
    lock = asyncio.Lock()
    if not hasattr(app.state, "shadow_slot"):
        app.state.shadow_slot = None

    def _config(request: Request) -> dict[str, Any]:
        cfg = getattr(request.app.state, "config", None)
        return cfg if isinstance(cfg, dict) else {}

    @app.get("/api/pillars")
    async def pillars_list(request: Request) -> JSONResponse:
        from prometheus.pillars import settings

        item = await asyncio.to_thread(settings.view, _config(request), request.app.state.shadow_slot)
        return JSONResponse({"pillars": [item]}, headers=_NO_STORE)

    @app.put("/api/pillars/{pillar_id}")
    async def pillars_change(pillar_id: str, request: Request) -> JSONResponse:
        from prometheus.pillars import settings

        raw = await _read_capped(request, settings.BODY_CAP)
        if raw is None:
            return JSONResponse(status_code=413, content={"error": "too_large",
                                                          "detail": f"at most {settings.BODY_CAP} bytes"},
                                headers=_NO_STORE)
        try:
            body = json.loads(raw) if raw.strip() else None
        except (ValueError, RecursionError):
            body = None
        config = _config(request)
        slot = request.app.state.shadow_slot
        async with lock:  # one change at a time: each plans against what the last one saved and switched
            try:
                change = settings.plan_change(config, pillar_id, body)
                if change.file_values:
                    await asyncio.to_thread(_persist, getattr(request.app.state, "config_path", None),
                                            change.file_values)
            except settings.Refused as exc:
                return JSONResponse(status_code=exc.status, content=exc.body(), headers=_NO_STORE)
            before = (settings.mode_of(settings.shadow_block(config)),
                      settings.reads_messages(settings.shadow_block(config)))
            changed = settings.apply_in_memory(config, change)
            if settings.needs_rebuild(slot, change, changed):
                await asyncio.to_thread(settings.rebuild, config, slot)
            if changed:
                after = (settings.mode_of(settings.shadow_block(config)),
                         settings.reads_messages(settings.shadow_block(config)))
                logger.info("pillars: %s changed by %s: mode %s -> %s, reads_messages %s -> %s",
                            pillar_id, _caller(request), before[0], after[0], before[1], after[1])
        item = await asyncio.to_thread(settings.view, config, slot)
        return JSONResponse(item, headers=_NO_STORE)
