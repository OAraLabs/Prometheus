"""One open MCP session, held by a task of its own.

The MCP SDK's clients run in anyio task groups. Two rules come with those: a task group that fails cancels the task
that entered it, and only that task may leave it. A session opened in whatever task happened to be connecting
therefore tied that task to the server at the other end. At boot it was the daemon's own task, so a connector whose
server died, or answered a call with a 403, cancelled ``run_daemon`` and the process ended.

Here one task enters the session, holds it open and leaves it. A failing connection ends that task and no other.
Everyone else talks to the session through :meth:`McpConnection.request` and asks for its end with
:meth:`McpConnection.close`. Nothing reconnects by itself.

Source: Prometheus (OAra Labs)
License: MIT
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from contextlib import AbstractAsyncContextManager
from typing import Any, TypeVar

import anyio
import httpx
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from mcp import ClientSession, McpError
from mcp.shared.message import SessionMessage
from mcp.types import CONNECTION_CLOSED, INVALID_REQUEST

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: A transport's two ends, as the SDK's clients yield them.
McpStreams = tuple[MemoryObjectReceiveStream[SessionMessage | Exception], MemoryObjectSendStream[SessionMessage]]

#: How long a closing connection may take to say goodbye (a DELETE to the server, a child process exiting) before
#: its task is cancelled. The SDK's own limit for the DELETE is the 300 s read timeout. A connect that goes wrong gets
#: the same time to clean up.
_CLOSE_TIMEOUT_S = 10.0
#: How often a waiting call checks that its connection can still send. The SSE client does not end when the server
#: refuses a message: it stops sending, and the answer never comes.
_CHECK_S = 1.0
#: How long a call that found its connection closed waits for the connection's task to end and say why.
_REASON_S = 0.25

_CLOSED_BY_SERVER = "the server closed the connection or refused a message"
_SESSION_UNKNOWN = "the server no longer knows this session: it was probably restarted"

#: The event loop keeps only weak references to tasks.
_running: set[asyncio.Task[None]] = set()


class McpConnectionError(Exception):
    """MCP connection failed."""


def root_cause(exc: BaseException) -> BaseException:
    """The first leaf of an exception group: the HTTP clients run in anyio task
    groups, so a refused connection arrives as "unhandled errors in a TaskGroup"."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


def describe_failure(exc: BaseException) -> str:
    """Why a connection ended, in words fit for the card, the log and the model: never an address or a header."""
    cause = root_cause(exc)
    if isinstance(cause, httpx.HTTPStatusError):
        return f"the server answered HTTP {cause.response.status_code}"  # httpx quotes the whole URL
    if isinstance(cause, httpx.LocalProtocolError):
        return "the request could not be sent"  # h11 quotes the header it refused
    if isinstance(cause, (anyio.ClosedResourceError, anyio.BrokenResourceError)):
        return _CLOSED_BY_SERVER  # these two carry no text
    return str(cause)[:200] or type(cause).__name__


async def _connect_with_timeout(session: ClientSession, timeout_ms: int) -> None:
    """Connect with timeout (from OpenClaw connectWithTimeout)."""
    try:
        await asyncio.wait_for(session.initialize(), timeout=timeout_ms / 1000)
    except asyncio.TimeoutError:
        raise McpConnectionError(
            f"Connection timed out after {timeout_ms}ms"
        ) from None


class McpConnection:
    """An initialized session and the task that holds it. Made by :meth:`open`."""

    session: ClientSession

    def __init__(self, server_name: str, transport_type: str) -> None:
        self.server_name = server_name
        self.transport_type = transport_type
        #: Why the connection ended, when nobody asked it to. None while it is up, and after a close().
        self.lost: str | None = None
        #: Told once, when ``lost`` is set.
        self.on_lost: Callable[[McpConnection], None] | None = None
        self._send_end: MemoryObjectSendStream[SessionMessage]
        self._stop = asyncio.Event()
        self._end_noted = False
        self._opened: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._task: asyncio.Task[None]

    @classmethod
    async def open(
        cls,
        server_name: str,
        transport_type: str,
        streams: AbstractAsyncContextManager[McpStreams],
        *,
        timeout_ms: int,
    ) -> McpConnection:
        """An initialized session over *streams*. Raises what went wrong; whatever was opened is closed again.

        *timeout_ms* is for the handshake. The way there and the cleaning up after a failure are bounded too: a
        server that accepts a connection and falls silent does not hold up the caller, who may be the boot.
        """
        self = cls(server_name, transport_type)
        self._task = asyncio.create_task(self._hold(streams, timeout_ms), name=f"mcp:{server_name}")
        _running.add(self._task)
        self._task.add_done_callback(_running.discard)
        self._task.add_done_callback(self._ended)
        limit = timeout_ms / 1000 + _CLOSE_TIMEOUT_S
        try:
            done, _ = await asyncio.wait(
                {self._task, self._opened}, timeout=limit, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            self._task.cancel()
            raise
        if not done:
            self._task.cancel()
            raise McpConnectionError(f"Connection timed out after {timeout_ms}ms")
        if not self._task.done():
            return self
        exc = None if self._task.cancelled() else self._task.exception()
        if isinstance(exc, Exception):
            raise exc
        # A group that carries a cancellation is a BaseException, which "except Exception" (a fail-soft boot) misses.
        raise McpConnectionError(describe_failure(exc) if exc else "the connection was cancelled") from exc

    async def _hold(self, streams: AbstractAsyncContextManager[McpStreams], timeout_ms: int) -> None:
        """The task. Nothing outside it enters or leaves these contexts, and it runs nothing else."""
        not_connected: Exception | None = None
        async with streams as (receive_end, send_end), ClientSession(receive_end, send_end) as session:
            try:
                await _connect_with_timeout(session, timeout_ms)
            except Exception as exc:
                not_connected = exc  # raised once the contexts are left: a task group would wrap it
            else:
                self.session, self._send_end = session, send_end
                self._opened.set_result(None)
                await self._stop.wait()
        if not_connected is not None:
            raise not_connected

    def _ended(self, task: asyncio.Task[None]) -> None:
        """The task is over. Its error is why the connection was lost, unless it was already closing."""
        exc = None if task.cancelled() else task.exception()  # read in every case, or asyncio logs it as unread
        if self._end_noted or not self._opened.done():
            return  # one that never opened: open() raises the error
        self._end_noted = True
        if self._stop.is_set():
            if exc is not None:
                logger.warning("Error closing MCP session %s: %s", self.server_name, describe_failure(exc))
            return
        self._lose(describe_failure(exc) if exc is not None else "the connection was cancelled")

    def _lose(self, reason: str) -> None:
        if self._stop.is_set():
            return  # closed on purpose, or lost already
        self.lost = reason
        self._stop.set()  # a task that is still holding a dead session lets go of it
        if self.on_lost is not None:
            self.on_lost(self)

    def _can_send(self) -> bool:
        """False once either end of the outgoing stream is closed: by the transport when it stops sending, by the
        session when nothing more can arrive (the server's process or event stream ended)."""
        stats = self._send_end.statistics()
        return stats.open_send_streams > 0 and stats.open_receive_streams > 0

    async def request(self, send: Callable[[ClientSession], Coroutine[Any, Any, T]]) -> T:
        """What ``send(session)`` returns. Raises McpConnectionError when the connection is gone or ends first.

        The SDK leaves a request without an answer when its connection fails, so the wait is for whichever comes
        first. Cancelling the caller cancels the request and leaves the connection up.
        """
        if not self._stop.is_set() and not self._can_send():
            self._lose(_CLOSED_BY_SERVER)
        if self._stop.is_set() or self._task.done():
            raise self._gone()
        call = asyncio.create_task(send(self.session))
        call.add_done_callback(lambda done: done.cancelled() or done.exception())  # never "never retrieved"
        try:
            while not call.done() and not self._task.done() and self._can_send():
                await asyncio.wait({call, self._task}, timeout=_CHECK_S, return_when=asyncio.FIRST_COMPLETED)
            if call.done() and not await self._was_cut_off(call):
                return call.result()
        finally:
            call.cancel()
        if not self._task.done():
            self._lose(_CLOSED_BY_SERVER)
        raise self._gone()

    async def _was_cut_off(self, call: asyncio.Task[Any]) -> bool:
        """True if *call* failed because the connection closed under it, not because the server said no."""
        exc = None if call.cancelled() else call.exception()
        if isinstance(exc, McpError):
            if exc.error.message == "Session terminated" and abs(exc.error.code) == -INVALID_REQUEST:
                # The SDK's answer to a 404. The connection itself is up, and a 404 can come from a proxy: not lost.
                raise McpConnectionError(_SESSION_UNKNOWN) from exc
            if exc.error.code != CONNECTION_CLOSED:
                return False  # a server may use this code for an error of its own, so look at the connection as well
        elif not isinstance(exc, (anyio.ClosedResourceError, anyio.BrokenResourceError)):
            return False
        await asyncio.wait({self._task}, timeout=_REASON_S)
        return self._task.done() or not self._can_send()

    def _gone(self) -> McpConnectionError:
        if self._task.done():
            self._ended(self._task)  # asked before the loop got round to its callbacks
        return McpConnectionError(self.lost or "the connection was closed")

    def stop(self) -> None:
        """Ask the connection's task to close it, without waiting."""
        self._stop.set()

    def when_closed(self, tell: Callable[[McpConnection], None]) -> None:
        """Call *tell* once the connection is closed, for whatever reason."""
        self._task.add_done_callback(lambda _task: tell(self))

    async def __aenter__(self) -> McpConnection:
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, *_exc: object) -> None:
        if exc_type is not None and issubclass(exc_type, asyncio.CancelledError):
            self.stop()  # a stopped turn does not wait for the goodbye
        else:
            await self.close()

    async def close(self) -> None:
        """Close the connection and wait until it is closed. Safe from any task, and after it was lost."""
        self.stop()
        closed, _ = await asyncio.wait({self._task}, timeout=_CLOSE_TIMEOUT_S)
        if not closed:
            logger.warning("MCP session %s did not close within %.0f s: cancelled", self.server_name, _CLOSE_TIMEOUT_S)
            self._task.cancel()
            await asyncio.wait({self._task}, timeout=_CLOSE_TIMEOUT_S)


__all__ = ["McpConnection", "McpConnectionError", "McpStreams", "describe_failure", "root_cause"]
