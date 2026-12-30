"""Keeps the answer to "do tool calls work on this server?" current, in the background.

The test call (``providers.tool_check``) takes as long as two short answers, and a vLLM can need minutes to load, often
longer than Prometheus. So nobody waits for it: boot goes on without the answer, and this asks

* once the server answers its model list;
* again when there was no usable answer, or a bad one, less and less often, and not for ever;
* again when the server serves another model, or was away and came back (a restart may have changed its settings).

``on_answer`` is told when the answer changes. What it does with it takes effect from the next turn: a turn under way
keeps the adapter it started with (``ModelRouter.use_primary_adapter``).

Source: novel code for Prometheus, 2026-12-30.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from prometheus.adapter.tier import ToolTemplate
from prometheus.providers.tool_check import warn_tool_calls_fail

log = logging.getLogger(__name__)

#: How often the model list is read: soon while the answer is missing or bad, seldom once it is good.
SOON_S = 15.0
SELDOM_S = 60.0
#: How long to wait after an answer that was not good, one entry per further try. After the last, only a change asks.
ASK_AGAIN_S = (60.0, 120.0, 240.0, 480.0)
#: Looks in a row without a model list before the server counts as away: one missed look is a busy moment.
MISSES_BEFORE_AWAY = 2
#: The least time between two questions about the same model, for a server that keeps coming and going.
SAME_MODEL_S = 120.0


class ToolCallWatch:
    """One local server, one model.

    *provider* answers ``served_models()``, ``model_in_use()`` and ``detect_tool_template(model)``. *on_answer* gets the verdict and the
    name the server gives the model when *model* is blank (blank means "whatever is served").
    """

    def __init__(
        self, provider: Any, model: str, *, on_answer: Callable[[ToolTemplate, str], None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._provider = provider
        self._model = model
        self._on_answer = on_answer
        self._clock = clock
        self._up = False
        self._misses = 0
        self._asked_at: float | None = None
        self._serving: Any = None        # what the server served when last looked at
        self._answered_for: Any = None   # what it served when it gave ``answer``
        self._tries = 0
        self._next_ask: float | None = None
        self._warned = False
        self.answer: ToolTemplate | None = None

    async def run_forever(self) -> None:
        while True:
            try:
                await self.look()
            except Exception:  # noqa: BLE001 - a missed look is looked at again
                log.warning("the tool-call check could not run", exc_info=True)
            good = (self.answer is not None and self.answer.native is True and self._next_ask is None
                    and self._up and not self._misses)
            await asyncio.sleep(SELDOM_S if good else SOON_S)

    async def look(self) -> None:
        """Read what is served, and ask if there is a reason to."""
        models = await self._provider.served_models()
        if not models:
            self._misses += 1   # down, or up with nothing loaded yet
            self._up = self._up and self._misses < MISSES_BEFORE_AWAY
            return
        self._misses = 0
        # The entry for our model, or everything when it is not listed: another model being added is no change.
        serving = [m for m in models if m[0] == self._model] or sorted(models)
        if serving != self._serving:
            self._tries, self._next_ask = 0, self._clock()
        elif not self._up:
            soonest = self._clock() if self._asked_at is None else self._asked_at + SAME_MODEL_S
            self._tries, self._next_ask = 0, max(self._clock(), soonest)
        self._up, self._serving = True, serving
        if self._next_ask is None or self._clock() < self._next_ask:
            return

        name = self._model or await self._provider.model_in_use()
        if not name:
            return   # nothing loaded: a test call would make the server load something nobody chose
        self._asked_at = self._clock()
        answer: ToolTemplate = await self._provider.detect_tool_template(name)
        if answer.native is not True and self._tries < len(ASK_AGAIN_S):
            self._next_ask = self._clock() + ASK_AGAIN_S[self._tries]
            self._tries += 1
        else:
            self._next_ask = None
        if answer.native is None and self.answer is not None and serving == self._answered_for:
            return   # it said nothing new about the model it already answered for
        changed = answer != self.answer or serving != self._answered_for
        self.answer, self._answered_for = answer, serving
        if changed:
            self._say(answer, name)
            self._on_answer(answer, name)

    def _say(self, answer: ToolTemplate, name: str) -> None:
        log.info("Tool calls on the server of %s: %s", name or "(no model name)", answer.evidence)
        if answer.native is True:
            self._warned = False
        elif answer.native is False and not self._warned:
            self._warned = True
            warn_tool_calls_fail(answer, name)


# The daemon's watch over its main model's server, for ``/doctor`` to read. None in any other process.
_MAIN: ToolCallWatch | None = None


def set_main_watch(watch: ToolCallWatch | None) -> None:
    global _MAIN
    _MAIN = watch


def main_answer() -> ToolTemplate | None:
    """The latest answer about the main model's server, or None. Asks nothing."""
    return _MAIN.answer if _MAIN is not None else None
