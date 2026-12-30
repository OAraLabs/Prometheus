"""``GET /api/sessions/{session_id}/toolsets``: which tool groups a chat's next run is offered (capability ``toolsets``).

The answer is ``{session_id, applies: "next run start", groups: [{id, label, enabled, source, tools: [{name,
read_only, enabled}], reason}]}``; ``tools/toolsets.py`` computes it and says what each field means. Read-only.

* **Who may call.** The operator (the global token or an owner device) for any session, and a scoped device for its
  own sessions only: the route is in ``route_access.SCOPED_ALLOWED``, and the router-level session path guard
  (``web/server.py``) answers ``404 unknown session`` for a session that is not the caller's, exactly as for one
  that does not exist. An id nobody has used yet answers the operator with what a new chat under it would be
  offered, like the other ``GET /api/sessions/{id}/…`` reads.
* **Whose run.** The next run of a chat is its owner's. A session a scoped device owns is answered for that device's
  turn: under the capability profile of the voice origin the operator marked it with (``permissions/origins.py``)
  and under a hold the operator set on it (``PUT /api/devices/{id}/profile``). A session no device owns, or one an
  owner device owns, is the operator's turn. The loop context is the bridge's own ``_turn_context``, the one a
  turn runs on, so the two cannot answer differently.
* **No agent loop** (a daemon serving no chat, or a bare ``create_app``) is ``503 {"error", "kind": "unavailable"}``.

Source: novel code for Prometheus, 2026-11-30.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

_NO_STORE = {"Cache-Control": "no-store"}


def next_run_context(bridge: Any, session_id: str, devices: Any | None) -> Any:
    """The loop context the next turn of *session_id* would run on: its owner's.

    A device owner's turn carries ``operator=False`` and the voice origin the operator marked the device with
    (``origin_for_identity``: an owner device is ``terminal``, an unmarked scoped one has none), as
    ``POST /api/chat/send`` passes them; a hold reaches the run through the profile resolver either way.
    """
    owner = None
    if devices is not None:
        try:
            owner = devices.session_owner(session_id)
        except Exception:  # noqa: BLE001 - an unreadable owner reads as the operator's, never crashes the read
            logger.warning("toolsets: could not read who owns %s", session_id, exc_info=True)
    operator, origin = True, None
    if owner and devices is not None:
        from prometheus.permissions.origins import origin_for_identity

        operator = bool(devices.is_owner(owner))
        origin = origin_for_identity(SimpleNamespace(is_operator=operator),
                                     marked_origin=devices.device_origin(owner))
        if origin == "terminal":
            origin = None
    ctx = bridge._turn_context(session_id, operator, origin)
    # A session that routes to another model by its own override runs on that model's adapter: the deferral
    # decision reads its tier. Only an override already built is used; building one here would open a provider.
    router = getattr(ctx, "model_router", None)
    override = router.get_override_for_session(session_id) if router is not None else None
    # Without an override: the primary's adapter as the router has it now, which is what route() will hand the turn.
    adapter = getattr(override, "adapter", None) if override is not None else getattr(router, "primary_adapter", None)
    if adapter is not None:
        ctx = dataclasses.replace(ctx, adapter=adapter)
    return ctx


def register_toolsets_routes(
    app: Any,
    *,
    devices: Callable[[], Any],
    mcp_definitions: Callable[[], Iterable[tuple[str, dict, str]]],
    is_operator: Callable[[Request], bool],
) -> None:
    """Register the route on *app*.

    *devices* returns the DeviceStore (or None); *mcp_definitions* every configured MCP server as
    ``(name, definition, source)``, the list ``GET /api/mcp/servers`` reads; *is_operator* whether the caller is
    the operator (a profile's name is said only to the operator).
    """
    from prometheus.tools import toolsets

    @app.get("/api/sessions/{session_id}/toolsets")
    async def session_toolsets(session_id: str, request: Request) -> JSONResponse:
        # The session path guard has already answered 404 for a session that is not the caller's.
        bridge = getattr(app.state, "ws_bridge", None)
        loop_context = getattr(bridge, "loop_context", None)
        if loop_context is None or getattr(loop_context, "tool_registry", None) is None:
            return JSONResponse(status_code=503, headers=_NO_STORE, content={
                "error": "no agent loop is running on this daemon", "kind": "unavailable"})
        ctx = next_run_context(bridge, session_id, devices())
        runtime = getattr(app.state, "mcp_runtime", None)
        try:
            definitions = [(name, definition) for name, definition, _source in mcp_definitions()]
        except Exception:  # noqa: BLE001 - an unreadable MCP store leaves the runtime's servers, not a 500
            logger.warning("toolsets: could not read the MCP server definitions", exc_info=True)
            definitions = []
        body = toolsets.compute(
            session_id, ctx,
            mcp=toolsets.mcp_servers(definitions, runtime),
            mcp_runtime_present=runtime is not None,
            show_profile_names=is_operator(request),
        )
        return JSONResponse(body, headers=_NO_STORE)
