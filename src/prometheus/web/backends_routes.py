"""Owner-only ``/api/backends*`` routes (capability ``backend_settings``).

* ``GET /api/backends`` — probes through the TTL (``?refresh=1`` forces) and returns each backend's
  status row enriched with ``editable``, ``engine``, ``key_set``, ``is_fallback``, ``chats``, and
  ``saved: {model, models, context_limit}``. Never returns an API key or key variable name.
* ``POST /api/backends/check`` — checks what server answers at ``base_url`` without saving anything.
* ``PUT /api/backends/{name}`` — checks, saves to ``prometheus.yaml`` (preserving comments) and the
  0600 env file, mutates the live ``BackendRegistry`` in place, refreshes session overrides, and
  rebuilds the fallback target.
* ``DELETE /api/backends/{name}`` — removes a saved machine (refusing ``409 in_use`` if it is the
  configured fallback), moves bound chats back to the main model, and removes only a daemon-named
  key variable.
* ``POST /api/backends/{name}/probe`` — forces one registry probe of *name*.
* ``POST /api/backends/{name}/test`` — re-probes *name* so its row is fresh, then sends one small
  made-up tool request with a 25 s deadline.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from collections.abc import Callable
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from prometheus.engine.fallback import build_fallback_target
from prometheus.providers import backend_settings as bs
from prometheus.providers.backend_settings import BackendSettingsRefused
from prometheus.providers.backends import ENGINE_NAMES, PRIMARY_NAME, BackendRegistry
from prometheus.providers.registry import read_key_variable
from prometheus.router.model_router import split_model_key

logger = logging.getLogger(__name__)

_NO_STORE = {"Cache-Control": "no-store"}
_RESERVED_SESSION_IDS = frozenset({None, "system"})


def _caller(request: Request) -> str:
    identity = getattr(request.state, "device_identity", None)
    return "the global token" if identity is None else f"device {identity.id}"


def _operator_refusal(request: Request) -> JSONResponse | None:
    """Defense-in-depth owner check alongside ``route_access.OPERATOR_ONLY``."""
    identity = getattr(request.state, "device_identity", None)
    if identity is not None and not getattr(identity, "is_operator", False):
        return JSONResponse(
            status_code=403,
            content={
                "error": "operator_only",
                "detail": "only the owner of this Prometheus can read or change its home machines",
            },
            headers=_NO_STORE,
        )
    return None


def _refused(exc: BackendSettingsRefused) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content=exc.body(), headers=_NO_STORE)


async def _read_json_capped(request: Request) -> dict[str, Any]:
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > bs.BODY_CAP_BYTES:
            raise BackendSettingsRefused(400, "invalid_body", f"request body exceeds {bs.BODY_CAP_BYTES} bytes")
    if not buf:
        raise BackendSettingsRefused(400, "invalid_body", "send a JSON object")
    try:
        parsed = json.loads(bytes(buf))
    except (ValueError, RecursionError):
        raise BackendSettingsRefused(400, "invalid_body", "send a valid JSON object") from None
    if not isinstance(parsed, dict):
        raise BackendSettingsRefused(400, "invalid_body", "send a JSON object")
    return parsed


def _conversation_store(app: Any) -> Any | None:
    lcm = getattr(app.state, "lcm_engine", None)
    return getattr(lcm, "conversation_store", None) if lcm is not None else None


def _model_router(app: Any) -> Any | None:
    router = getattr(app.state, "model_router", None)
    if router is not None:
        return router
    bridge = getattr(app.state, "ws_bridge", None)
    loop_ctx = getattr(bridge, "loop_context", None)
    return getattr(loop_ctx, "model_router", None)


def _count_store_only_sessions(name: str, store: Any | None) -> int:
    if not name or name == PRIMARY_NAME or store is None or not hasattr(store, "all_session_backends"):
        return 0
    try:
        stored = store.all_session_backends() or {}
    except Exception:  # noqa: BLE001
        return 0
    return sum(
        1
        for sid, key in stored.items()
        if sid not in _RESERVED_SESSION_IDS and key and split_model_key(str(key))[0] == name
    )


def _drop_store_only_sessions(name: str, store: Any | None) -> int:
    if not name or name == PRIMARY_NAME or store is None or not hasattr(store, "all_session_backends"):
        return 0
    try:
        stored = store.all_session_backends() or {}
    except Exception:  # noqa: BLE001
        return 0
    moved = 0
    for sid, key in list(stored.items()):
        if sid in _RESERVED_SESSION_IDS or not key or split_model_key(str(key))[0] != name:
            continue
        if hasattr(store, "set_session_backend"):
            try:
                store.set_session_backend(sid, None)
                moved += 1
            except Exception:  # noqa: BLE001
                logger.exception("stored model choice for %s could not be cleared", sid)
    return moved


def enrich_backend_row(
    reg: BackendRegistry,
    name: str,
    *,
    config: dict[str, Any],
    router: Any | None,
    store: Any | None,
) -> dict[str, Any]:
    """Build one ``GET /api/backends`` (and ``PUT`` answer) row without exposing any secret or env var."""
    spec = reg.get(name)
    st = reg.status(name)
    if st is not None:
        base = st.as_dict(stale=reg.is_stale(name))
    else:
        base = {
            "name": name,
            "provider": spec.provider if spec is not None else "unknown",
            "base_url": spec.base_url if spec is not None else "",
            "ok": False,
            "probed": False,
            "stale": True,
            "model": None,
            "model_path": None,
            "n_ctx": None,
            "vision": None,
            "latency_ms": None,
            "probed_at": None,
            "error": None,
            "changed_at": None,
            "loaded_models": [],
            "available_models": [],
        }

    is_primary = bool(spec is not None and spec.is_primary) or name == PRIMARY_NAME
    provider = spec.provider if spec is not None else str(base.get("provider") or "")
    key_set = bool(spec is not None and spec.api_key_env and read_key_variable(spec.api_key_env).strip())
    if spec is not None and spec.api_key_env and isinstance(base.get("error"), str) and spec.api_key_env in base["error"]:
        base = {**base, "error": "the API key for this server is not set"}
    is_fallback = (not is_primary) and (bs.fallback_backend_name(config) == name)
    if is_primary:
        chats = 0
    elif router is not None and hasattr(router, "count_backend_sessions"):
        chats = router.count_backend_sessions(name, store)
    else:
        chats = _count_store_only_sessions(name, store)
    saved = spec.saved_dict() if spec is not None else {"model": None, "models": None, "context_limit": None}

    return {
        **base,
        "editable": not is_primary,
        "engine": ENGINE_NAMES.get(provider, provider),
        "key_set": key_set,
        "is_fallback": is_fallback,
        "chats": chats,
        "saved": saved,
    }


def _sync_live_config_backends(app: Any, config: dict[str, Any], normalized_backends: dict[str, Any]) -> None:
    config["backends"] = copy.deepcopy(normalized_backends)
    bridge = getattr(app.state, "ws_bridge", None)
    bridge_cfg = getattr(bridge, "config", None)
    if isinstance(bridge_cfg, dict) and bridge_cfg is not config:
        bridge_cfg["backends"] = copy.deepcopy(normalized_backends)


def _rebuild_live_fallback(app: Any, config: dict[str, Any], reg: BackendRegistry) -> None:
    raw_model = config.get("model")
    model_cfg = dict(raw_model) if isinstance(raw_model, dict) else None
    detected = getattr(app.state, "local_model", None) or (model_cfg or {}).get("model")
    target = build_fallback_target(model_cfg, detected_model=detected, registry=reg)

    agent_loop = getattr(app.state, "agent_loop", None)
    if agent_loop is not None and hasattr(agent_loop, "_fallback"):
        agent_loop._fallback = target

    bridge = getattr(app.state, "ws_bridge", None)
    loop_ctx = getattr(bridge, "loop_context", None)
    if loop_ctx is not None and hasattr(loop_ctx, "fallback"):
        loop_ctx.fallback = target


def _sync_live_compactor_hints(app: Any, reg: BackendRegistry) -> None:
    """Keep any dict-backed ``ContextCompactor._backend_hints`` in step with live ``context_limit`` changes."""
    fresh_hints = reg.context_hints()
    agent_loop = getattr(app.state, "agent_loop", None)
    bridge = getattr(app.state, "ws_bridge", None)
    loop_ctx = getattr(bridge, "loop_context", None)
    for comp in (
        getattr(app.state, "compactor", None),
        getattr(agent_loop, "_compactor", None),
        getattr(loop_ctx, "compactor", None),
    ):
        if comp is not None and isinstance(getattr(comp, "_backend_hints", None), dict):
            comp._backend_hints = dict(fresh_hints)


def get_config_mutation_lock(app: Any) -> asyncio.Lock:
    """Shared per-app lock serializing ``prometheus.yaml`` / ``BackendRegistry`` mutations across routes."""
    lock = getattr(app.state, "config_mutation_lock", None)
    if not isinstance(lock, asyncio.Lock):
        lock = asyncio.Lock()
        app.state.config_mutation_lock = lock
    return lock


def register_backends_routes(
    app: Any,
    *,
    config: dict[str, Any],
    get_registry: Callable[[], BackendRegistry | None],
) -> None:
    """Register ``/api/backends`` and its ``check``, ``PUT``, ``DELETE``, ``probe``, and ``test`` routes."""
    from prometheus.web.thinking_routes import block_for   # it uses this module's helpers

    mutation_lock = get_config_mutation_lock(app)

    def _unavailable() -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={
                "error": "registry_unavailable",
                "detail": "backend registry unavailable — the daemon booted without one",
            },
            headers=_NO_STORE,
        )

    @app.get("/api/backends")
    async def list_backends(request: Request, refresh: int = 0) -> JSONResponse:
        if (denied := _operator_refusal(request)) is not None:
            return denied
        reg = get_registry()
        if reg is None:
            return _unavailable()
        await reg.probe_all(force=bool(refresh))
        router = _model_router(app)
        store = _conversation_store(app)
        rows = [
            {**enrich_backend_row(reg, name, config=config, router=router, store=store),
             "thinking": block_for(app, config, reg, name)}
            for name in reg.names()
        ]
        return JSONResponse(
            content={
                "backends": rows,
                "config_errors": list(reg.config_errors),
                "ttl_s": reg.ttl_s,
            },
            headers=_NO_STORE,
        )

    @app.post("/api/backends/check")
    async def check_backend(request: Request) -> JSONResponse:
        if (denied := _operator_refusal(request)) is not None:
            return denied
        try:
            body = await _read_json_capped(request)
            outcome = await asyncio.to_thread(bs.check_backend_body, body, registry=get_registry())
        except BackendSettingsRefused as exc:
            return _refused(exc)
        return JSONResponse(content=outcome.as_dict(), headers=_NO_STORE)

    @app.put("/api/backends/{name}")
    async def save_backend(name: str, request: Request) -> JSONResponse:
        if (denied := _operator_refusal(request)) is not None:
            return denied
        reg = get_registry()
        if reg is None:
            return _unavailable()
        try:
            body = await _read_json_capped(request)
        except BackendSettingsRefused as exc:
            return _refused(exc)

        config_path = getattr(request.app.state, "config_path", None)
        async with mutation_lock:
            try:
                plan = await asyncio.to_thread(
                    bs.plan_put,
                    name_raw=name,
                    body=body,
                    config_path=config_path,
                    registry=reg,
                    live_config=config,
                )
                await asyncio.to_thread(bs.apply_plan, plan)
            except BackendSettingsRefused as exc:
                return _refused(exc)

            assert plan.new_spec is not None
            _sync_live_config_backends(app, config, plan.normalized_backends)
            reg.upsert(plan.new_spec)
            if plan.pinned_host_ips is not None:
                with bs.pinned_resolution_context(plan.pinned_host_ips[0], plan.pinned_host_ips[1]):
                    await reg.probe(plan.name, force=True)
            else:
                await reg.probe(plan.name, force=True)

            router = _model_router(app)
            store = _conversation_store(app)
            if router is not None and hasattr(router, "refresh_backend"):
                router.refresh_backend(plan.name, config, store=store)
            _rebuild_live_fallback(app, config, reg)
            _sync_live_compactor_hints(app, reg)

            row = {**enrich_backend_row(reg, plan.name, config=config, router=router, store=store),
                   "thinking": block_for(app, config, reg, plan.name)}
            chat_commands = "live" if reg.is_boot_backend(plan.name) else "after_restart"

        if plan.note:
            logger.info("backends changed by %s: %s", _caller(request), plan.note)
        return JSONResponse(
            content={"backend": row, "chat_commands": chat_commands},
            headers=_NO_STORE,
        )

    @app.delete("/api/backends/{name}")
    async def delete_backend(name: str, request: Request) -> JSONResponse:
        if (denied := _operator_refusal(request)) is not None:
            return denied
        reg = get_registry()
        if reg is None:
            return _unavailable()

        config_path = getattr(request.app.state, "config_path", None)
        async with mutation_lock:
            try:
                plan = await asyncio.to_thread(
                    bs.plan_delete,
                    name_raw=name,
                    config_path=config_path,
                    live_config=config,
                    registry=reg,
                )
                await asyncio.to_thread(bs.apply_plan, plan)
            except BackendSettingsRefused as exc:
                return _refused(exc)

            router = _model_router(app)
            store = _conversation_store(app)
            if router is not None and hasattr(router, "drop_backend"):
                chats_moved = router.drop_backend(plan.name, store)
            else:
                chats_moved = _drop_store_only_sessions(plan.name, store)

            _sync_live_config_backends(app, config, plan.normalized_backends)
            reg.remove(plan.name)
            _rebuild_live_fallback(app, config, reg)
            _sync_live_compactor_hints(app, reg)

        if plan.note:
            logger.info(
                "backends changed by %s: %s (chats_moved=%d)",
                _caller(request),
                plan.note,
                chats_moved,
            )
        return JSONResponse(
            content={"removed": plan.name, "chats_moved": chats_moved},
            headers=_NO_STORE,
        )

    @app.post("/api/backends/{name}/probe")
    async def probe_backend_route(name: str, request: Request) -> JSONResponse:
        if (denied := _operator_refusal(request)) is not None:
            return denied
        reg = get_registry()
        if reg is None:
            return _unavailable()
        spec = reg.get(name)
        if spec is None:
            return JSONResponse(
                status_code=404,
                content={"error": f"unknown backend {name!r}; known: {list(reg.names())}"},
                headers=_NO_STORE,
            )
        st = await reg.probe(name, force=True)
        payload = st.as_dict(stale=reg.is_stale(name))
        if spec.api_key_env and isinstance(payload.get("error"), str) and spec.api_key_env in payload["error"]:
            payload = {**payload, "error": "the API key for this server is not set"}
        return JSONResponse(content=payload, headers=_NO_STORE)

    @app.post("/api/backends/{name}/test")
    async def test_backend_route(name: str, request: Request) -> JSONResponse:
        if (denied := _operator_refusal(request)) is not None:
            return denied
        reg = get_registry()
        if reg is None:
            return _unavailable()
        try:
            result = await bs.run_backend_tool_test(reg, name)
        except BackendSettingsRefused as exc:
            return _refused(exc)
        return JSONResponse(content=result, headers=_NO_STORE)
