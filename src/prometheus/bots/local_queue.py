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

Time a bot run spends waiting here (for a background slot, or yielding to a
chat) is not running time: when the run has a :class:`RunQueueClock` bound in
its context, the gate marks those waits on it, so the runner can keep them out
of ``bots.unattended_run_timeout_seconds`` and hold them to the separate queue
cap instead.
"""

from __future__ import annotations

import asyncio
import collections
import contextvars
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext
from typing import Any, ContextManager

from prometheus.bots.runtime import _LOCAL_BACKENDS

DEFAULT_MAX_CONCURRENT_LOCAL_BG: int = 1
MAX_CONCURRENT_LOCAL_BG_CAP: int = 4


class LocalModelQueueTimeout(TimeoutError):
    """A bot run gave up while waiting for the local model (a background slot, or a chat it yielded to)."""


class RunQueueClock:
    """Splits one bot run's wall time into running time and waiting time.

    * :meth:`waiting_for_local_model` marks time queued for the local model: a background slot, or
      yielding to an owner's chat. It is not running time, and it counts against the queue cap.
    * :meth:`waiting_for_bot` marks time spent waiting for the bot's own earlier turn to finish. It is
      neither running time nor queue time (this wait was never part of the run timeout).

    A delegated run's clock has its caller's clock as parent: while the delegate waits for the local
    model, the caller (which is only waiting for the delegate) is waiting for it too. :meth:`close`
    releases anything still marked, so a caller's clock is never left waiting by a finished delegate.
    """

    def __init__(self, *, parent: RunQueueClock | None = None) -> None:
        self._parent = parent
        self._started = time.monotonic()
        self._closed = False
        # Any wait (excluded from running time).
        self._wait_depth = 0
        self._wait_since: float | None = None
        self._wait_total = 0.0
        # Local-model waits only (held to the queue cap).
        self._model_depth = 0
        self._model_since: float | None = None
        self._model_total = 0.0
        #: Set on every change between running and waiting, so a watcher can re-arm its timer.
        self.changed = asyncio.Event()

    def _enter(self, *, local_model: bool) -> bool:
        if self._closed:
            return False
        now = time.monotonic()
        if self._wait_depth == 0:
            self._wait_since = now
            self.changed.set()
        self._wait_depth += 1
        if local_model:
            if self._model_depth == 0:
                self._model_since = now
                self.changed.set()
            self._model_depth += 1
            if self._parent is not None:
                self._parent._enter(local_model=True)
        return True

    def _leave(self, *, local_model: bool) -> None:
        if self._closed:
            return
        now = time.monotonic()
        if local_model and self._model_depth > 0:
            self._model_depth -= 1
            if self._model_depth == 0 and self._model_since is not None:
                self._model_total += now - self._model_since
                self._model_since = None
                self.changed.set()
            if self._parent is not None:
                self._parent._leave(local_model=True)
        if self._wait_depth > 0:
            self._wait_depth -= 1
            if self._wait_depth == 0 and self._wait_since is not None:
                self._wait_total += now - self._wait_since
                self._wait_since = None
                self.changed.set()

    @contextmanager
    def _marked(self, *, local_model: bool) -> Iterator[None]:
        counted = self._enter(local_model=local_model)
        try:
            yield
        finally:
            if counted:
                self._leave(local_model=local_model)

    def waiting_for_local_model(self) -> ContextManager[None]:
        return self._marked(local_model=True)

    def waiting_for_bot(self) -> ContextManager[None]:
        return self._marked(local_model=False)

    @property
    def is_waiting(self) -> bool:
        return self._wait_depth > 0

    @property
    def is_waiting_for_local_model(self) -> bool:
        return self._model_depth > 0

    def local_model_wait_seconds(self, now: float | None = None) -> float:
        ref = time.monotonic() if now is None else now
        live = (ref - self._model_since) if self._model_since is not None else 0.0
        return self._model_total + max(0.0, live)

    def running_seconds(self, now: float | None = None) -> float:
        ref = time.monotonic() if now is None else now
        live = (ref - self._wait_since) if self._wait_since is not None else 0.0
        return max(0.0, (ref - self._started) - self._wait_total - max(0.0, live))

    def close(self) -> None:
        """Stop counting; release the parent from any wait this clock still marks."""
        if self._closed:
            return
        if self._parent is not None:
            for _ in range(self._model_depth):
                self._parent._leave(local_model=True)
        self._closed = True


_CURRENT_RUN_CLOCK: contextvars.ContextVar[RunQueueClock | None] = contextvars.ContextVar(
    "prometheus_bot_run_queue_clock", default=None
)


def current_run_clock() -> RunQueueClock | None:
    """The :class:`RunQueueClock` of the bot run executing in this context, if any."""
    return _CURRENT_RUN_CLOCK.get()


def bind_run_clock(ctx: contextvars.Context, clock: RunQueueClock) -> None:
    """Bind *clock* in *ctx* (a run's own context) so local-model waits inside the run are marked on it."""
    ctx.run(_CURRENT_RUN_CLOCK.set, clock)


def _local_model_wait() -> ContextManager[None]:
    clock = _CURRENT_RUN_CLOCK.get()
    return clock.waiting_for_local_model() if clock is not None else nullcontext()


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
                with _local_model_wait():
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
                with _local_model_wait():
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
