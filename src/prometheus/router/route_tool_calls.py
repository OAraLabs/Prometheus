"""What is known about tool calls on the local servers that routes lead to, for the tier of their adapters.

The main model's server is asked at boot. A per-chat pick, a rule, the cheap model, the escalation or a fallback can
lead to any other local server, and ``route()`` cannot wait for one. So a route uses what is known by now, and its use
is what starts the next question, in the background: nothing is asked of a server no turn goes to (a test call can make
LM Studio load a model).

* llama.cpp and Ollama: the backend table's last reading while it is fresh and about the same model name, else
  the provider's own probe.
* vLLM, LM Studio, TensorFold, ``openai_compatible`` at home: a ``ToolCallWatch``, as for the main model.

A question runs in a thread of its own: in a terminal chat the turn's event loop stands still while the person types.

Source: novel code for Prometheus, 2026-12-30.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from collections.abc import Mapping
from typing import Any

import httpx

from prometheus.user_agent import with_user_agent
from prometheus.adapter.tier import ToolTemplate

log = logging.getLogger(__name__)

#: How often use may start a question: soon while nothing good is known, seldom once it is.
SOON_S = 15.0
SELDOM_S = 300.0


class _Route:
    def __init__(self) -> None:
        #: What the server said, and the name of the model it said it about: always replaced together.
        self.known: tuple[ToolTemplate | None, str] | None = None
        self.table_read_at: Any = self   # which reading of the backend table was taken last; nothing equals this yet
        self.watch: Any = None
        self.watched: str | None = None
        self.asking: threading.Thread | None = None
        self.next_look = 0.0


class RouteToolCalls:
    """Answers by (provider, address, model, key), shared by every route that leads to the same server and model."""

    def __init__(self) -> None:
        self._routes: dict[tuple[str, str, str, int], _Route] = {}

    def known(self, cfg: Mapping[str, Any], provider: Any) -> tuple[ToolTemplate | None, str]:
        """What is known now about *cfg*'s server, and the model name to decide by. Never waits; may start a question.

        The name is *cfg*'s, unless it names none, or a llama.cpp or TensorFold serves something else: those answer
        with what they have loaded, and the main model goes by the server's name there too.
        """
        from prometheus.providers.registry import resolve_model_base_url

        name = str(cfg.get("provider") or "")
        model = "" if cfg.get("model") is None else str(cfg.get("model"))
        address = resolve_model_base_url(cfg)
        # With another key the server may answer otherwise, and the old provider would go on asking with the old one.
        key = hash(getattr(provider, "_api_key", None))
        route = self._routes.setdefault((name, address, model, key), _Route())
        if not self._read_table(route, name, address, model):
            self._ask_soon(route, provider, model)
        return route.known or (None, model)

    @staticmethod
    def _read_table(route: _Route, name: str, address: str, model: str) -> bool:
        """Take over the backend table's last reading of this server and model, once. True while it still answers the
        question."""
        from prometheus.providers.backends import get_registry
        from prometheus.providers.registry import provider_base_url

        table = get_registry()
        if table is None:
            return False
        for spec in table.specs():
            if spec.provider != name or provider_base_url(name, spec.base_url) != address:
                continue
            status = table.status(spec.name)
            if status is None or not status.ok or not status.model or (model and status.model != model):
                continue
            read = (status.extra or {}).get("tool_template")
            if status.probed_at != route.table_read_at:
                route.table_read_at = status.probed_at
                if read:
                    route.known = (ToolTemplate(**read), status.model)
                elif route.known is None:
                    route.known = (None, status.model)
            return bool(read) and not table.is_stale(spec.name)
        return False

    def _ask_soon(self, route: _Route, provider: Any, model: str) -> None:
        if route.asking is not None and route.asking.is_alive():
            return
        if time.monotonic() < route.next_look or not hasattr(provider, "detect_tool_template"):
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return   # not a turn
        context = contextvars.copy_context()
        route.asking = threading.Thread(
            target=lambda: context.run(asyncio.run, self._ask(route, provider, model)),
            name="route-tool-call-check", daemon=True)
        route.asking.start()

    async def _ask(self, route: _Route, provider: Any, model: str) -> None:
        from prometheus.providers.openai_compat import OpenAICompatProvider
        from prometheus.providers.tool_watch import ToolCallWatch

        try:
            name = await _name_to_ask(provider, model, route.known[1] if route.known is not None else model)
            if isinstance(provider, OpenAICompatProvider):
                if not provider.is_own_server():
                    return
                if route.watch is None or route.watched != name:
                    def _keep(answer: ToolTemplate, served: str) -> None:
                        route.known = (answer, served)

                    route.watch, route.watched = ToolCallWatch(provider, name, on_answer=_keep), name
                await route.watch.look()
            else:
                answer = await provider.detect_tool_template(name)
                if answer.native is not None or route.known is None or route.known[1] != name:
                    route.known = (answer, name)
        except Exception:  # noqa: BLE001 - a question that failed is asked again by a later turn
            log.warning("the tool-call check of a route could not run", exc_info=True)
        finally:
            answered = route.known[0] if route.known is not None else None
            good = answered is not None and answered.native is True
            route.next_look = time.monotonic() + (SELDOM_S if good else SOON_S)


async def _name_to_ask(provider: Any, model: str, known: str) -> str:
    """*model* where the server lists it, else what a llama.cpp or TensorFold has loaded; *known*, the name of the last
    answer, while the list cannot be read (being down is no other model). Reads the list only: the
    provider is one that chats use, and its own ``detect_loaded_model`` changes it."""
    from prometheus.providers.llama_cpp import LlamaCppProvider
    from prometheus.providers.tensorfold import TensorFoldProvider

    if isinstance(provider, TensorFoldProvider):
        listed = [m for m, _ in await provider.served_models() or []]
    elif isinstance(provider, LlamaCppProvider):
        try:
            async with httpx.AsyncClient(timeout=10.0, headers=with_user_agent(provider._auth)) as client:
                resp = await client.get(f"{provider._base_url}/v1/models")
                resp.raise_for_status()
                listed = [str(m.get("id") or "") for m in resp.json().get("data") or []]
        except Exception as exc:  # noqa: BLE001 - down: the question itself will say so
            log.debug("the model list could not be read (%s)", type(exc).__name__)
            listed = []
    else:
        return model
    if not listed:
        return known
    return model if model in listed else listed[0]
