"""``/api/model/thinking`` and ``/api/backends/{name}/thinking``: does this model think before it answers? (owner only)

* ``GET`` reads the setting and what is known about the switch on this model. It asks no model anything.
* ``PUT {"thinking": "auto" | "on" | "off"}`` saves it in ``prometheus.yaml`` and uses it from the next message on.
  No restart: ``PUT /api/model`` always needs one, and ``PUT /api/backends/{name}`` refuses while a machine is off,
  which is why this has routes of its own.
* ``POST …/check`` finds out now whether the switch works. It never loads a model: when the model is not in memory the
  answer says so.

The main model and a saved machine can be the same server. Then there is one setting, kept in both places, and the
answer names the machine. The setting and its rules are ``providers/thinking.py``, the check ``providers/thinking_check.py``.

Source: novel code for Prometheus, 2027-01-01.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

import yaml
from fastapi import Request
from fastapi.responses import JSONResponse

from prometheus.providers import thinking as th
from prometheus.providers import thinking_check
from prometheus.providers.backends import PRIMARY_NAME, BackendRegistry, BackendSpec
from prometheus.providers.ollama import _is_cloud_model
from prometheus.web import model_settings as ms
from prometheus.web.backends_routes import (
    _conversation_store,
    _model_router,
    _rebuild_live_fallback,
    _sync_live_config_backends,
    get_config_mutation_lock,
)
from prometheus.web.network import (
    NoConfigFile,
    PersistError,
    _edit_text,
    _set_nested,
    read_config_text,
    replace_config,
    verify_edit,
)
from prometheus.web.pairing_routes import operator_refusal

logger = logging.getLogger("prometheus.model")

_NO_STORE = {"Cache-Control": "no-store"}
#: The longest "check again" may keep the app waiting.
CHECK_S = 60.0

DETAILS = {
    "": "",
    th.ALWAYS_ON: "This model always thinks. It can't be turned off.",
    th.ALWAYS_OFF: "This model doesn't think. It can't be turned on.",
    th.REFUSED: "This server refuses to switch thinking on or off.",
    "cloud": "The switch is for models on your own machines.",
    "no_reply_yet": "Not checked yet. That happens after the model's next answer.",
    "no_answer": "The server didn't answer the check.",
    "unclear": "The check couldn't tell whether the model was thinking.",
    "not_loaded": "The model isn't loaded, and checking would load it. Send it a message first.",
    "not_home": "This server isn't on your own network, so it is sent no test questions. Your choice is still sent.",
    "paused": "Prometheus is paused.",
}


@dataclass(frozen=True)
class _Model:
    """What one pair of routes is about."""

    provider: str
    server: str                # as ``providers.thinking`` names it; "" where there is no switch
    model: str
    setting: str | None
    machine: str | None        # the saved machine, also when this is the main model and runs on one
    section: Mapping[str, Any]
    client: Any = None         # the main model's own client


def _json(status: int, content: dict[str, Any]) -> JSONResponse:
    return JSONResponse(status_code=status, content=content, headers=_NO_STORE)


def _main_client(app: Any) -> Any:
    context = getattr(getattr(app.state, "ws_bridge", None), "loop_context", None)
    return getattr(context, "provider", None) or getattr(getattr(app.state, "agent_loop", None), "_provider", None)


def _specs(reg: BackendRegistry | None) -> dict[str, BackendSpec]:
    return {s.name: s for s in reg.specs() if not s.is_primary} if reg is not None else {}


def _main(app: Any, config: Mapping[str, Any], reg: BackendRegistry | None) -> _Model:
    raw = config.get("model")
    section: Mapping[str, Any] = raw if isinstance(raw, dict) else {}
    client = _main_client(app)
    provider = ms.describe(section)["provider"]
    model = str(getattr(app.state, "local_model", None) or section.get("model") or "")
    server = str(getattr(client, "thinking_server", "") or "")
    if provider == "ollama" and _is_cloud_model(model):
        server = ""
    return _Model(provider, server, model, getattr(client, "configured_thinking", None),
                  ms.matching_backend_name(section, _specs(reg)), section, client)


def _saved(spec: BackendSpec, reg: BackendRegistry) -> _Model:
    status = reg.status(spec.name)
    server = th.server_key(spec.provider, spec.base_url)
    # The model it is set to, else the one chats used last, else what it says it serves: the first that is known.
    names = [n for n in (spec.model, th.last_use(server)[0], status.model if status else None) if n]
    model = next((n for n in names if th.switch_of(server, n).result != th.UNKNOWN), names[0] if names else "")
    if spec.provider == "ollama" and _is_cloud_model(model):
        server = ""
    return _Model(spec.provider, server, model, spec.thinking, spec.name, spec.provider_config())


def _chats_think(it: _Model, switch: th.Switch) -> bool | None:
    """What a chat gets today: the setting, as far as the model follows it. None when nobody knows."""
    if switch.result in (th.ALWAYS_ON, th.REFUSED):
        return True
    if switch.result == th.ALWAYS_OFF:
        return False
    if it.setting in (th.ON, th.NEVER):
        return it.setting == th.ON
    if it.setting == th.CHATS_OFF:
        return False
    if it.provider in ("llama_cpp", "ollama"):
        old = it.provider == "llama_cpp" and it.setting is None and it.section.get("suppress_thinking") is False
        return switch.default if old else False
    return switch.default


def _source(it: _Model) -> str:
    if th.written_setting(it.section) is not None or (it.client is None and it.setting is not None):
        return "config"
    return "default" if it.section.get("suppress_thinking") is None or not _at_home(it) else "suppress_thinking"


def block(it: _Model, *, why_not: str = "") -> dict[str, Any]:
    """The one answer all six routes give, and each row of ``GET /api/backends``."""
    shown = {"available": bool(it.server), "model": it.model or None, "machine": it.machine, "restart_needed": False}
    if not it.server:
        return {**shown, "thinking": th.AUTO, "source": "default", "switch": th.UNKNOWN, "default": None,
                "chats_think": None, "checked_at": None, "reason": "cloud", "detail": DETAILS["cloud"]}
    switch = th.switch_of(it.server, it.model)
    setting = {None: th.AUTO, th.CHATS_OFF: th.NEVER}.get(it.setting, it.setting)
    if it.setting is None and it.section.get("suppress_thinking") is False and _at_home(it):
        setting = th.ON       # llama.cpp keeps that line's own meaning, which is this one in all but side calls
    reason = why_not or switch.reason
    if not why_not and switch.result == th.UNKNOWN and not _at_home(it):
        reason = "not_home"
    return {
        **shown,
        "thinking": setting,
        "source": _source(it),
        "switch": switch.result,
        "default": None if switch.default is None else th.ON if switch.default else th.NEVER,
        "chats_think": _chats_think(it, switch),
        "checked_at": (datetime.fromtimestamp(switch.checked_at, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                       if switch.checked_at and switch.result != th.UNKNOWN else None),
        "reason": reason,
        "detail": DETAILS.get(reason or (switch.result if switch.result in DETAILS else ""), ""),
    }


def _at_home(it: _Model) -> bool:
    from prometheus.providers.locality import is_local_provider

    return is_local_provider(it.provider, it.server.split(" ", 1)[1])


def block_for(app: Any, config: Mapping[str, Any], reg: BackendRegistry, name: str) -> dict[str, Any] | None:
    """The block of one row of ``GET /api/backends``; None for a name that is gone."""
    spec = reg.get(name)
    if spec is None:
        return None
    return block(_main(app, config, reg) if spec.is_primary else _saved(spec, reg))


def _save(path: Any, value: str, *, machine: str | None, main: bool, running: Mapping[str, Any]) -> dict[str, Any] | None:
    """Write *value* to the file for the machine, the main model or both, in one go. Returns the file's ``backends:``
    as it is now (None when that was not touched). Raises ``PersistError``, and then nothing was written."""
    from prometheus.providers.backend_settings import _prior_raw_entry, edit_backends_yaml

    target, original, document = read_config_text(path)
    updated, backends = original, None
    expected: dict[str, Any] = copy.deepcopy(document)
    if machine is not None:
        entry = _prior_raw_entry(document, machine)
        if entry is None:
            raise PersistError(f"{target} has no saved machine named {machine!r}")
        kept = {k: v for k, v in entry.items() if v is not None}
        updated, backends = edit_backends_yaml(original, document, machine, {**kept, "thinking": value}, target)
        expected = yaml.safe_load(updated)
    saved = document.get("model")
    # A main model that changes with the next restart keeps the setting of the machine it is changing to.
    if main and not ms.is_pending(running, saved if isinstance(saved, dict) else {}):
        _set_nested(expected, ["model", "thinking"], value)
        updated = _edit_text(updated, [(["model", "thinking"], f'"{value}"')])
    elif machine is None:
        raise ms.ModelRefusal(409, "restart_first",
                              "another main model is waiting for a restart; restart first, then choose this")
    verify_edit(original, updated, expected, target, "the thinking setting")
    if updated != original:
        replace_config(target, updated)
    return backends


def register_thinking_routes(
    app: Any, *, config: dict[str, Any], get_registry: Callable[[], BackendRegistry | None],
    auth_on: Callable[[], bool],
) -> None:
    """Mount the six routes on *app* (before the static catch-all)."""
    lock = get_config_mutation_lock(app)

    def find(name: str | None) -> _Model | JSONResponse:
        reg = get_registry()
        if name is None or name == PRIMARY_NAME:
            return _main(app, config, reg)
        spec = reg.get(name) if reg is not None else None
        if reg is None or spec is None:
            return _json(404, {"error": "unknown_backend", "detail": f"no saved machine is named {name[:64]!r}"})
        return _saved(spec, reg)

    def use_from_now_on(value: str, machine: str | None, main: bool, backends: dict[str, Any] | None) -> None:
        """Everything that runs: the main model's client, chats on that machine, and the fallback."""
        reg = get_registry()
        if main:
            client = _main_client(app)
            if client is not None:
                client.configured_thinking = value
            bridge_config = getattr(getattr(app.state, "ws_bridge", None), "config", None)
            for live in (config, bridge_config):
                if isinstance(live, dict) and isinstance(live.get("model"), dict):
                    live["model"]["thinking"] = value
        if machine is not None and reg is not None and (spec := reg.get(machine)) is not None:
            reg.upsert(replace(spec, thinking=value))
            if backends is not None:
                _sync_live_config_backends(app, config, backends)
            router = _model_router(app)
            if router is not None and hasattr(router, "refresh_backend"):
                router.refresh_backend(machine, config, store=_conversation_store(app))
        if reg is not None:
            _rebuild_live_fallback(app, config, reg)

    async def read(request: Request, name: str | None) -> JSONResponse:
        if (refusal := operator_refusal(request, auth_on())) is not None:
            return refusal
        it = find(name)
        return it if isinstance(it, JSONResponse) else _json(200, block(it))

    async def change(request: Request, name: str | None) -> JSONResponse:
        if (refusal := operator_refusal(request, auth_on())) is not None:
            return refusal
        try:
            body = await request.json()
        except (ValueError, RecursionError):
            body = None
        value = body.get("thinking") if isinstance(body, dict) and set(body) == {"thinking"} else None
        if value not in th.SETTINGS:
            return _json(400, {"error": "invalid_request", "detail": 'send {"thinking": "auto"}, "on" or "off"'})
        async with lock:
            it = find(name)
            if isinstance(it, JSONResponse):
                return it
            if not it.server:
                return _json(409, {"error": "no_thinking_switch", "detail": DETAILS["cloud"]})
            reg = get_registry()
            main = it.client is not None or _main(app, config, reg).machine == it.machine
            path = getattr(app.state, "config_path", None)
            try:
                if path is None:
                    raise NoConfigFile("the daemon was not started from a config file")
                running = config.get("model")
                backends = await asyncio.to_thread(
                    _save, path, str(value), machine=it.machine, main=main,
                    running=running if isinstance(running, dict) else {})
            except ms.ModelRefusal as exc:
                return _json(exc.status, exc.as_json())
            except NoConfigFile:
                return _json(409, {"error": ms.NO_CONFIG_FILE,
                                   "detail": "Prometheus was started without a settings file, so this can't be saved"})
            except PersistError as exc:
                logger.warning("thinking: could not save the setting: %s", exc)
                return _json(500, {"error": ms.PERSIST_FAILED, "detail": "prometheus.yaml could not be changed safely; "
                                                                         "nothing was changed"})
            use_from_now_on(str(value), it.machine, main, backends)
            now = find(name)
        logger.info("thinking of %s set to %s", it.machine or "the main model", value)
        return now if isinstance(now, JSONResponse) else _json(200, block(now))

    async def check(request: Request, name: str | None) -> JSONResponse:
        if (refusal := operator_refusal(request, auth_on())) is not None:
            return refusal
        it = find(name)
        if isinstance(it, JSONResponse):
            return it
        if not it.server:
            return _json(409, {"error": "no_thinking_switch", "detail": DETAILS["cloud"]})
        from prometheus.providers.registry import ProviderRegistry

        client = it.client if it.client is not None else ProviderRegistry.create(dict(it.section))
        try:
            async with asyncio.timeout(CHECK_S):
                _, why_not = await thinking_check.check_again(client, it.model)
        except TimeoutError:
            why_not = "no_answer"
        now = find(name)
        return now if isinstance(now, JSONResponse) else _json(200, {**block(now, why_not=why_not), "checked": not why_not})

    @app.get("/api/model/thinking")
    async def get_main_thinking(request: Request) -> JSONResponse:
        return await read(request, None)

    @app.put("/api/model/thinking")
    async def put_main_thinking(request: Request) -> JSONResponse:
        return await change(request, None)

    @app.post("/api/model/thinking/check")
    async def check_main_thinking(request: Request) -> JSONResponse:
        return await check(request, None)

    @app.get("/api/backends/{name}/thinking")
    async def get_machine_thinking(name: str, request: Request) -> JSONResponse:
        return await read(request, name)

    @app.put("/api/backends/{name}/thinking")
    async def put_machine_thinking(name: str, request: Request) -> JSONResponse:
        return await change(request, name)

    @app.post("/api/backends/{name}/thinking/check")
    async def check_machine_thinking(name: str, request: Request) -> JSONResponse:
        return await check(request, name)


__all__ = ["block", "block_for", "register_thinking_routes"]
