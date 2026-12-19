"""Local-inference priority coordinator for interactive chats vs. background bots.

On a local machine (MacBook, Mac mini, or single-GPU Linux box), local model
inference (``llama.cpp``, Ollama, MLX, LM Studio, vLLM) shares one lane of
compute and unified memory. Without coordination:

- Multiple bots with simultaneous scheduled routines pile onto the local server
  at once and thrash KV cache or time out.
- Interactive user chats stall behind long-running background routines.

:class:`LocalInferenceGate` enforces two simple, local-first rules:

1. **Interactive always wins:** Interactive user turns (normal chats and
   interactive ``bot:*:main`` chats) enter :meth:`interactive` immediately
   without waiting behind background routines. While any interactive turn is
   active, queued background local routines wait and in-flight multi-round
   background routines yield between LLM calls via
   :meth:`wait_for_interactive_idle`.
2. **Background local routines serialize:** Unattended background turns on
   local backends enter :meth:`background`, bounded to ``max_concurrent_bg``
   (default ``1``) in FIFO order. Cloud/API bots bypass this gate completely.

All counter transitions and waiter wakeups run synchronously (zero ``await``
in ``finally:`` blocks), so task cancellation can never leak a permit or leave
waiters stranded.
"""

from __future__ import annotations

import asyncio
import collections
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from prometheus.bots.runtime import _LOCAL_BACKENDS

DEFAULT_MAX_CONCURRENT_LOCAL_BG: int = 1
MAX_CONCURRENT_LOCAL_BG_CAP: int = 4


def is_local_bot_backend(backend: str | None, plan: str | None = None) -> bool:
    """Return True when a bot's declared backend/plan runs on local hardware."""
    b = (backend or "").strip().lower()
    p = (plan or "").strip().lower()
    if p == "local":
        return True
    if b in _LOCAL_BACKENDS:
        return True
    return False


class LocalInferenceGate:
    """Asyncio priority gate giving interactive turns priority over local background bots."""

    def __init__(self, *, max_concurrent_bg: int = DEFAULT_MAX_CONCURRENT_LOCAL_BG) -> None:
        self._max_concurrent_bg = self._clamp_limit(max_concurrent_bg)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._interactive_active: int = 0
        self._bg_active: int = 0
        # Waiters for background() slot acquisition (FIFO). Each resolved future
        # represents an ALREADY-GRANTED background slot so cancellation between
        # set_result() and resume is handled cleanly without losing permits.
        self._bg_waiters: collections.deque[asyncio.Future[None]] = collections.deque()
        # Waiters for wait_for_interactive_idle() (multi-round background yields).
        self._idle_waiters: collections.deque[asyncio.Future[None]] = collections.deque()

    @staticmethod
    def _clamp_limit(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            return DEFAULT_MAX_CONCURRENT_LOCAL_BG
        return max(1, min(MAX_CONCURRENT_LOCAL_BG_CAP, value))

    def set_max_concurrent_bg(self, limit: int) -> None:
        self._max_concurrent_bg = self._clamp_limit(limit)
        self._drain_waiters()

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._loop = loop
            self._interactive_active = 0
            self._bg_active = 0
            self._bg_waiters.clear()
            self._idle_waiters.clear()
        return loop

    def _prune_done_bg_waiters(self) -> None:
        while self._bg_waiters and self._bg_waiters[0].done():
            self._bg_waiters.popleft()

    def _drain_waiters(self) -> None:
        """Synchronously wake idle yielders and grant up to ``max_concurrent_bg`` queued slots."""
        if self._interactive_active > 0:
            return
        while self._idle_waiters:
            fut = self._idle_waiters.popleft()
            if not fut.done():
                fut.set_result(None)
        while self._bg_active < self._max_concurrent_bg and self._bg_waiters:
            fut = self._bg_waiters.popleft()
            if fut.done():
                continue
            self._bg_active += 1
            fut.set_result(None)

    def snapshot(self) -> dict[str, int]:
        """Return a read-only telemetry snapshot of current local queue activity."""
        waiting = sum(1 for fut in self._bg_waiters if not fut.done())
        return {
            "interactive_active": self._interactive_active,
            "background_active": self._bg_active,
            "background_waiting": waiting,
            "max_concurrent_bg": self._max_concurrent_bg,
        }

    @asynccontextmanager
    async def interactive(self) -> AsyncIterator[None]:
        """Mark an interactive user turn active immediately (never waits on background)."""
        self._ensure_loop()
        self._interactive_active += 1
        try:
            yield
        finally:
            self._interactive_active = max(0, self._interactive_active - 1)
            self._drain_waiters()

    async def wait_for_interactive_idle(self) -> None:
        """Yield a background local LLM call whenever an interactive turn is active."""
        loop = self._ensure_loop()
        while self._interactive_active > 0:
            fut: asyncio.Future[None] = loop.create_future()
            self._idle_waiters.append(fut)
            try:
                await fut
            except BaseException:
                if not fut.done():
                    fut.cancel()
                try:
                    self._idle_waiters.remove(fut)
                except ValueError:
                    pass
                raise

    @asynccontextmanager
    async def background(self) -> AsyncIterator[None]:
        """Acquire a serialized background local slot strictly when no interactive turn is active."""
        loop = self._ensure_loop()
        self._prune_done_bg_waiters()
        if (
            self._interactive_active == 0
            and self._bg_active < self._max_concurrent_bg
            and not self._bg_waiters
        ):
            self._bg_active += 1
        else:
            fut: asyncio.Future[None] = loop.create_future()
            self._bg_waiters.append(fut)
            try:
                await fut
            except BaseException:
                if fut.done() and not fut.cancelled():
                    # Slot was granted right as cancellation arrived: return it synchronously.
                    self._bg_active = max(0, self._bg_active - 1)
                else:
                    if not fut.done():
                        fut.cancel()
                    try:
                        self._bg_waiters.remove(fut)
                    except ValueError:
                        pass
                self._drain_waiters()
                raise
        try:
            yield
        finally:
            self._bg_active = max(0, self._bg_active - 1)
            self._drain_waiters()


_GLOBAL_LOCAL_GATE: LocalInferenceGate | None = None


def get_local_inference_gate() -> LocalInferenceGate:
    """Return the daemon-wide :class:`LocalInferenceGate` singleton."""
    global _GLOBAL_LOCAL_GATE
    if _GLOBAL_LOCAL_GATE is None:
        _GLOBAL_LOCAL_GATE = LocalInferenceGate()
    return _GLOBAL_LOCAL_GATE


def reset_local_inference_gate(
    *, max_concurrent_bg: int = DEFAULT_MAX_CONCURRENT_LOCAL_BG
) -> LocalInferenceGate:
    """Replace the daemon-wide gate (primarily for isolated unit tests)."""
    global _GLOBAL_LOCAL_GATE
    _GLOBAL_LOCAL_GATE = LocalInferenceGate(max_concurrent_bg=max_concurrent_bg)
    return _GLOBAL_LOCAL_GATE
