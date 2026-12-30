"""What is known about tool calls on the local servers that routes lead to, for the tier of their adapters.

The main model's server is asked at boot. A per-chat pick, a rule, the cheap model, the escalation or a fallback can
lead to any other local server, and ``route()`` cannot wait for one. So a route uses what is known by now, and its use
is what starts the next question, in the background: nothing is asked of a server no turn goes to (a test call can make
LM Studio load a model).

* llama.cpp and Ollama: the backend table's last reading when the server is in it, else the provider's own probe.
* vLLM, LM Studio, TensorFold, ``openai_compatible`` at home: a ``ToolCallWatch``, as for the main model.

Source: novel code for Prometheus, 2026-12-30.
"""

from __future__ import annotations

import asyncio
import logging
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
        self.watch: Any = None
        self.asking: asyncio.Task[None] | None = None
        self.next_look = 0.0


class RouteToolCalls:
    """Answers by (provider, address, model), shared by every route that leads to the same server and model."""

    def __init__(self) -> None:
        self._routes: dict[tuple[str, str, str], _Route] = {}

    def known(self, cfg: Mapping[str, Any], provider: Any) -> ToolTemplate | None:
        """What is known now about *cfg*'s server and model. Never waits; may start a question in the background."""
        from prometheus.providers.registry import resolve_model_base_url

        name, model = str(cfg.get("provider") or "llama_cpp"), str(cfg.get("model") or "")
        address = resolve_model_base_url(cfg)
        route = self._routes.setdefault((name, address, model), _Route())
        read = _from_backend_table(name, address, model)
        if read is not None:
            route.answer = read
            return read
        self._ask_soon(route, provider, model)
        return route.answer

    def _ask_soon(self, route: _Route, provider: Any, model: str) -> None:
        if route.asking is not None and not route.asking.done():
            return
        if time.monotonic() < route.next_look or not hasattr(provider, "detect_tool_template"):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return   # nothing to run it on; the next turn asks
        route.asking = loop.create_task(self._ask(route, provider, model))

    async def _ask(self, route: _Route, provider: Any, model: str) -> None:
        from prometheus.providers.openai_compat import OpenAICompatProvider
        from prometheus.providers.tool_watch import ToolCallWatch

        try:
            if isinstance(provider, OpenAICompatProvider):
                if not provider.is_own_server():
                    return
                if route.watch is None:
                    def _keep(answer: ToolTemplate, _served: str) -> None:
                        route.answer = answer

                    route.watch = ToolCallWatch(provider, model, on_answer=_keep)
                await route.watch.look()
            else:
                answer = await provider.detect_tool_template(model)
                if answer.native is not None or route.answer is None:
                    route.answer = answer
        except Exception:  # noqa: BLE001 - a question that failed is asked again by a later turn
            log.warning("the tool-call check of a route could not run", exc_info=True)
        finally:
            good = route.answer is not None and route.answer.native is True
            route.next_look = time.monotonic() + (SELDOM_S if good else SOON_S)


def _from_backend_table(provider: str, address: str, model: str) -> ToolTemplate | None:
    """The backend table's last reading of the served template, when it is about this server and this model."""
    from prometheus.providers.backends import get_registry
    from prometheus.providers.registry import provider_base_url

    table = get_registry()
    for spec in table.specs() if table is not None else ():
        if spec.provider != provider or provider_base_url(provider, spec.base_url) != address:
            continue
        status = table.status(spec.name) if table is not None else None
        read = (status.extra or {}).get("tool_template") if status is not None and status.ok else None
        # An Ollama was asked about one of its models; a llama.cpp serves one.
        if read and (provider != "ollama" or status is None or status.model == model):
            return ToolTemplate(**read)
    return None
