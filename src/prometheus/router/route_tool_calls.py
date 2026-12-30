"""What is known about tool calls on the local servers that routes lead to, for the tier of their adapters.

The main model's server is asked at boot. A per-chat pick, a rule, the cheap model, the escalation or a fallback can
lead to any other local server, and ``route()`` cannot wait for one. So a route uses what is known by now, and its use
is what starts the next question, in the background: nothing is asked of a server no turn goes to (a test call can make
LM Studio load a model).

* llama.cpp and Ollama: the backend table's last reading while it is fresh, else the provider's own probe.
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

from prometheus.adapter.tier import ToolTemplate

log = logging.getLogger(__name__)

#: How often use may start a question: soon while nothing good is known, seldom once it is.
SOON_S = 15.0
SELDOM_S = 300.0


class _Route:
    def __init__(self) -> None:
        self.answer: ToolTemplate | None = None
        self.served = ""                 # the name the server gives its model, where that decides (see ``known``)
        self.table_read_at: Any = self   # which reading of the backend table was taken last; nothing equals this yet
        self.watch: Any = None
        self.watched = ""
        self.asking: threading.Thread | None = None
        self.next_look = 0.0


class RouteToolCalls:
    """Answers by (provider, address, model, key), shared by every route that leads to the same server and model."""

    def __init__(self) -> None:
        self._routes: dict[tuple[str, str, str, int], _Route] = {}

    def known(self, cfg: Mapping[str, Any], provider: Any) -> tuple[ToolTemplate | None, str]:
        """What is known now about *cfg*'s server, and the model name to decide by. Never waits; may start a question.

        The name is the server's own where the main model's would be: on an engine that says what it has loaded
        (llama.cpp, TensorFold), and wherever *cfg* names none.
        """
        from prometheus.providers.registry import resolve_model_base_url

        name = str(cfg.get("provider") or "")
        model = "" if cfg.get("model") is None else str(cfg.get("model"))
        address = resolve_model_base_url(cfg)
        # With another key the server may answer otherwise, and the old provider would go on asking with the old one.
        key = hash(getattr(provider, "_api_key", None))
        route = self._routes.setdefault((name, address, model, key), _Route())
        if not self._read_table(route, name, address, model, provider):
            self._ask_soon(route, provider, model)
        return route.answer, route.served or model

    @staticmethod
    def _read_table(route: _Route, name: str, address: str, model: str, provider: Any) -> bool:
        """Take over the backend table's last reading of this server, once. True while it still answers the question."""
        from prometheus.providers.backends import get_registry
        from prometheus.providers.registry import provider_base_url

        table = get_registry()
        if table is None:
            return False
        for spec in table.specs():
            if spec.provider != name or provider_base_url(name, spec.base_url) != address:
                continue
            status = table.status(spec.name)
            # An Ollama was asked about one of its models; the others serve one.
            if status is None or not status.ok or (name == "ollama" and status.model != model):
                continue
            read = (status.extra or {}).get("tool_template")
            if status.probed_at != route.table_read_at:
                route.table_read_at = status.probed_at
                if status.model and (not model or hasattr(provider, "detect_loaded_model")):
                    route.served = status.model
                if read:
                    route.answer = ToolTemplate(**read)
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
            tried = isinstance(provider, OpenAICompatProvider)
            if tried and not provider.is_own_server():
                return
            if hasattr(provider, "detect_loaded_model"):
                route.served = await provider.detect_loaded_model() or route.served
            name = route.served or model
            if tried:
                if route.watch is None or route.watched != name:
                    def _keep(answer: ToolTemplate, served: str) -> None:
                        route.answer = answer
                        if not model:
                            route.served = served

                    # A blank name stays blank here: the watch asks what is loaded.
                    route.watch, route.watched = ToolCallWatch(
                        provider, name if model or hasattr(provider, "detect_loaded_model") else "",
                        on_answer=_keep), name
                await route.watch.look()
                if not model:
                    route.watched = route.served
            else:
                answer = await provider.detect_tool_template(name)
                if answer.native is not None or route.answer is None:
                    route.answer = answer
        except Exception:  # noqa: BLE001 - a question that failed is asked again by a later turn
            log.warning("the tool-call check of a route could not run", exc_info=True)
        finally:
            good = route.answer is not None and route.answer.native is True
            route.next_look = time.monotonic() + (SELDOM_S if good else SOON_S)
