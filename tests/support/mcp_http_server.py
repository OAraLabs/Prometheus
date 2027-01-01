"""A real MCP server on loopback, over streamable HTTP or SSE, for transport tests.

The SDK's own server (FastMCP) served by uvicorn in a thread, wrapped so the
test can read the ``Authorization`` header of every request that reached it.
One tool, ``whoami``, answers ``ok``. With ``refuse_calls`` set, every
``tools/call`` is answered 403, as a server does for a call without its token;
with ``hold_calls`` set it is not answered until the client gives up.

``McpHttpServerProcess`` is the same server in a process of its own, for a test
that needs it to die: ``kill()`` is a SIGKILL, so nothing says goodbye.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import uvicorn
from mcp.server.fastmcp import FastMCP


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _refuse(send) -> None:
    await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", "body": b"no token"})


class McpHttpServer:
    def __init__(self, transport: str = "streamable-http", port: int = 0) -> None:
        self.transport = transport
        self.refuse_calls = self.hold_calls = False
        mcp = FastMCP("remote-tools", host="127.0.0.1")

        @mcp.tool()
        def echo(text: str) -> str:
            """Say it back."""
            return f"echo: {text}"

        @mcp.tool()
        def whoami() -> str:
            """Answer ok."""
            return "ok"

        inner = mcp.streamable_http_app() if transport == "streamable-http" else mcp.sse_app()
        self.seen_auth: list[str] = []

        async def app(scope, receive, send):  # records what reached the server
            if scope["type"] == "http":
                for name, value in scope["headers"]:
                    if name == b"authorization":
                        self.seen_auth.append(value.decode())
                if (self.refuse_calls or self.hold_calls) and scope["method"] == "POST":
                    first = await receive()
                    if b'"tools/call"' in first.get("body", b""):
                        while self.hold_calls and (await receive())["type"] != "http.disconnect":
                            pass
                        await _refuse(send)
                        return
                    pending = [first]

                    async def replay():
                        return pending.pop() if pending else await receive()

                    await inner(scope, replay, send)
                    return
            await inner(scope, receive, send)

        self.port = port or free_port()
        self.path = "/mcp" if transport == "streamable-http" else "/sse"
        self._server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=self.port, log_level="warning", lifespan="on"))
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}{self.path}"

    def config(self, **headers: str) -> dict:
        out: dict = {"url": self.url, "transport": self.transport}
        if headers:
            out["headers"] = dict(headers)
        return out

    def __enter__(self) -> "McpHttpServer":
        # sse_starlette (the SDK server's event streams) keeps ONE process-wide shutdown flag, which it also sets
        # when the process's SIGTERM handler is a uvicorn server told to stop: once set, every stream ends at once
        # and the handshake never gets its answer. Cleared here so an earlier test's server cannot leave it set
        # (tests/test_lan_tls.py restores the handlers it disturbs). A server-side flag; the client never reads it.
        from sse_starlette.sse import AppStatus

        AppStatus.should_exit = False
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            assert time.monotonic() < deadline, "test MCP server did not start"
            time.sleep(0.02)
        return self

    def __exit__(self, *exc) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)


class McpHttpServerProcess:
    """``McpHttpServer`` in a child process, which a test can kill and start again on the same port."""

    def __init__(self, transport: str = "streamable-http") -> None:
        self.transport = transport
        self.port = free_port()
        self._process: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}{'/mcp' if self.transport == 'streamable-http' else '/sse'}"

    def config(self) -> dict:
        return {"url": self.url, "transport": self.transport}

    def start(self) -> None:
        self._process = subprocess.Popen(
            [sys.executable, "-m", "tests.support.mcp_http_server", self.transport, str(self.port)],
            cwd=Path(__file__).resolve().parents[2], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert self._process.stdout is not None
        assert self._process.stdout.readline().strip() == b"up", "test MCP server process did not start"

    def kill(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait(timeout=10)
            self._process.stdout.close()
            self._process = None

    def __enter__(self) -> "McpHttpServerProcess":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.kill()


if __name__ == "__main__":
    with McpHttpServer(sys.argv[1], int(sys.argv[2])):
        print("up", flush=True)
        while True:
            time.sleep(60)
