"""A connector's failure ends its own connection and nothing else.

The MCP SDK's clients run in anyio task groups. A task group that fails cancels the task that entered it, so
whichever task opened a connector's session was cancelled when that connector's server died or refused a call. At
boot that task is the daemon's own (``run_daemon``, waiting for shutdown): it ended, and the process with it.

Every session now belongs to a task of its own (``mcp/connection.py``). These tests put a stand-in for
``run_daemon`` in front of real servers (loopback HTTP and SSE, a stdio child process), end them, and look at three
things: the daemon's task, what the connector's card says, and what a caller gets back.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import signal
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")
pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")

import anyio  # noqa: E402
import httpx  # noqa: E402
import uvicorn  # noqa: E402
from mcp import McpError, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402
from mcp.types import ErrorData, ListToolsResult, Tool  # noqa: E402

import prometheus.mcp.store  # noqa: E402, F401 - before any test patches get_data_dir, which it would keep for good
from prometheus.engine.agent_loop import AgentLoop, LoopContext  # noqa: E402
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock  # noqa: E402
from prometheus.engine.session import SessionManager  # noqa: E402
from prometheus.engine.usage import UsageSnapshot  # noqa: E402
from prometheus.mcp import connection as connection_module  # noqa: E402
from prometheus.mcp.adapter import register_mcp_tools  # noqa: E402
from prometheus.mcp.connection import McpConnection, McpConnectionError, describe_failure  # noqa: E402
from prometheus.mcp.runtime import McpRuntime  # noqa: E402
from prometheus.permissions.checker import Grant, SecurityGate  # noqa: E402
from prometheus.providers.base import ApiMessageCompleteEvent, ModelProvider  # noqa: E402
from prometheus.tools.base import ToolRegistry  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402
from tests.support import mcp_stdio_server  # noqa: E402
from tests.support.mcp_fake_connection import FakeMcpConnection  # noqa: E402
from tests.support.mcp_http_server import McpHttpServer, McpHttpServerProcess, free_port  # noqa: E402

#: Longer than any answer here should take, shorter than a hang.
PROMPT = 8.0


class _Model(ModelProvider):
    """Round 1 calls the named tool (after ``go``), round 2 answers."""

    def __init__(self, tool: str) -> None:
        self._suppress_thinking = True
        self.tool = tool
        self.asked, self.go = asyncio.Event(), asyncio.Event()
        self.results: list = []

    async def stream_message(self, request):  # noqa: ANN001
        results = [b for m in request.messages[-1:] for b in m.content if getattr(b, "type", "") == "tool_result"]
        self.results += results
        if not results:
            self.asked.set()
            await self.go.wait()
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=(
                [TextBlock(text="done")] if results else [ToolUseBlock(id="t0", name=self.tool, input={})])),
            usage=UsageSnapshot(input_tokens=1, output_tokens=1), stop_reason="stop")


class _Daemon:
    """``run_daemon`` as far as connectors go: ONE task connects them at boot, waits for shutdown and closes them.

    The web server runs in the same event loop, as the daemon's does, so a request is a task among others and a
    client can hang up on one.
    """

    def __init__(self, servers: dict | None = None, *, tool: str = "mcp__remote__whoami") -> None:
        servers = servers or {}
        self.runtime, self.registry, self.model = McpRuntime(dict(servers)), ToolRegistry(), _Model(tool)
        gate = SecurityGate(grants=[Grant(kind="tool", value="", tool_name=tool)])
        self.app = create_app({"mcp_servers": servers}, session_mgr=SessionManager(), agent_loop=AgentLoop(
            provider=self.model, model="stub", max_tokens=64, tool_registry=self.registry, permission_checker=gate))
        self.app.state.mcp_runtime = self.runtime
        self.app.state.ws_bridge = SimpleNamespace(loop_context=LoopContext(
            provider=self.model, model="stub", system_prompt="sys", max_tokens=64,
            tool_registry=self.registry, permission_checker=gate))
        self.port = free_port()
        self._web = uvicorn.Server(uvicorn.Config(self.app, port=self.port, log_level="critical", lifespan="off"))
        self._up, self._shutdown = asyncio.Event(), asyncio.Event()

    async def _run(self) -> str:
        await self.runtime.connect_all()
        register_mcp_tools(self.registry, self.runtime)
        web = asyncio.create_task(self._web._serve())  # serve() without its signal handlers: those are pytest's
        self._up.set()
        await self._shutdown.wait()
        await self.runtime.close()
        self._web.should_exit = True
        await web
        return "clean shutdown"

    async def __aenter__(self) -> "_Daemon":
        self.task = asyncio.create_task(self._run(), name="run_daemon")
        await asyncio.wait_for(self._up.wait(), 30)
        while not self._web.started:
            await asyncio.sleep(0.01)
        self.http = httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}", timeout=PROMPT)
        return self

    async def __aexit__(self, *exc) -> None:
        await self.http.aclose()
        self._shutdown.set()
        await asyncio.wait({self.task}, timeout=30)
        self._web.should_exit = True
        if exc == (None, None, None):
            await self.assert_shut_down()

    async def assert_shut_down(self) -> None:
        assert self.task.done(), "shutdown is still waiting for a connector"
        assert not self.task.cancelled(), "the daemon's own task was cancelled"
        assert self.task.result() == "clean shutdown"

    async def assert_alive(self) -> None:
        await asyncio.sleep(0.3)  # a stray cancellation lands a tick or two later
        assert not self.task.done(), "a connector's failure ended the daemon's own task"

    async def card(self, name: str = "remote") -> dict:
        response = await self.http.get("/api/mcp/servers")
        assert response.status_code == 200, response.text
        return {s["name"]: s for s in response.json()["servers"]}[name]


def _failed_with_a_reason(card: dict) -> str:
    assert card["health"]["state"] == "failed", card["health"]
    reason = card["health"]["detail"].partition(":")[2].strip()
    assert reason, f"failed without saying why: {card['health']}"
    return reason


# ── the server dies ──────────────────────────────────────────────────


@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
async def test_listing_connectors_after_a_server_died_leaves_the_daemon_running(transport):
    with McpHttpServerProcess(transport) as server:
        async with _Daemon({"remote": server.config()}) as daemon:
            assert (await daemon.card())["health"]["state"] == "connected"
            server.kill()
            _failed_with_a_reason(await daemon.card())
            await daemon.assert_alive()
            _failed_with_a_reason(await daemon.card())  # and it keeps saying so


async def test_listing_connectors_after_a_stdio_server_died_leaves_the_daemon_running():
    async with _Daemon({"remote": mcp_stdio_server.config()}) as daemon:
        os.kill(int(await daemon.runtime.call_tool("remote", "pid", {})), signal.SIGKILL)
        _failed_with_a_reason(await daemon.card())
        await daemon.assert_alive()


@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
async def test_a_call_after_the_server_died_is_a_tool_error(transport):
    with McpHttpServerProcess(transport) as server:
        async with _Daemon({"remote": server.config()}) as daemon:
            server.kill()
            for _ in range(2):  # the call that finds out, and one that is told
                with pytest.raises(Exception, match="remote.*disconnected"):
                    await asyncio.wait_for(daemon.runtime.call_tool("remote", "whoami", {}), PROMPT)
            await daemon.assert_alive()
            _failed_with_a_reason(await daemon.card())


async def test_a_stdio_server_that_dies_under_a_call_is_a_tool_error():
    async with _Daemon({"remote": mcp_stdio_server.config()}) as daemon:
        pid = int(await daemon.runtime.call_tool("remote", "pid", {}))
        waiting = asyncio.create_task(daemon.runtime.call_tool("remote", "hang", {}))
        await asyncio.sleep(0.3)
        os.kill(pid, signal.SIGKILL)
        with pytest.raises(Exception, match="remote.*disconnected"):
            await asyncio.wait_for(waiting, PROMPT)
        await daemon.assert_alive()
        _failed_with_a_reason(await daemon.card())


async def test_a_stdio_server_that_prints_bytes_that_are_not_text_leaves_the_daemon_running():
    # The SDK decodes a server's output strictly, and the decoding error fails the client's task group on its own:
    # no request is needed.
    async with _Daemon({"remote": mcp_stdio_server.config()}) as daemon:
        await daemon.runtime.call_tool("remote", "garble", {})
        await asyncio.sleep(0.5)
        await daemon.assert_alive()
        assert "utf-8" in _failed_with_a_reason(await daemon.card())


async def test_one_dead_connector_does_not_take_the_others_with_it():
    with McpHttpServerProcess() as dies, McpHttpServer() as lives:
        async with _Daemon({"remote": dies.config(), "other": lives.config()}) as daemon:
            dies.kill()
            _failed_with_a_reason(await daemon.card())
            assert (await daemon.card("other"))["health"]["state"] == "connected"
            assert await daemon.runtime.call_tool("other", "whoami", {}) == "ok"
            await daemon.assert_alive()


async def test_a_server_that_came_back_is_reached_again_by_reconnecting():
    # Nothing reconnects by itself; PATCH (Connectors: off, on) does it.
    with McpHttpServerProcess() as server:
        async with _Daemon() as daemon:
            await daemon.http.post("/api/mcp/servers", json={"name": "remote", **server.config()})
            server.kill()
            _failed_with_a_reason(await daemon.card())
            server.start()
            assert (await daemon.card())["health"]["state"] == "failed"
            again = await daemon.http.patch("/api/mcp/servers/remote", json={"enabled": True})
            assert again.json()["applies"] == "live", again.text
            assert (await daemon.card())["health"]["state"] == "connected"
            assert await daemon.runtime.call_tool("remote", "whoami", {}) == "ok"


async def test_a_call_after_the_server_was_restarted_says_so():
    # Nothing was sent while it was away, so the connection never failed. The new process answers 404 to the old
    # session's id, which the SDK words as "Session terminated".
    with McpHttpServerProcess() as server:
        async with _Daemon({"remote": server.config()}) as daemon:
            server.kill()
            server.start()
            with pytest.raises(McpConnectionError, match="remote.*restarted.*switched off and on"):
                await asyncio.wait_for(daemon.runtime.call_tool("remote", "whoami", {}), PROMPT)
            assert "restarted" in _failed_with_a_reason(await daemon.card())
            await daemon.assert_alive()


async def test_a_lost_connection_is_closed_at_once():
    # The SSE client goes on listening after a refused message; its connection must not stay open until shutdown.
    with McpHttpServer("sse") as server:
        async with _Daemon({"remote": server.config()}) as daemon:
            server.refuse_calls = True
            with pytest.raises(McpConnectionError, match="disconnected"):
                await asyncio.wait_for(daemon.runtime.call_tool("remote", "whoami", {}), PROMPT)
            async with asyncio.timeout(PROMPT):
                while daemon.runtime._connections:
                    await asyncio.sleep(0.02)


# ── the server refuses the call ──────────────────────────────────────


@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
@pytest.mark.parametrize("client", ["waits", "hangs up"])
async def test_a_403_to_a_tool_call_is_a_tool_error_in_the_turn(transport, client):
    # Seen on a production box on 2026-11-13: the server answers 403 to a call without its token, and the daemon
    # exited. It made no difference whether the chat client was still there.
    with McpHttpServer(transport) as server:
        async with _Daemon({"remote": server.config()}) as daemon:
            server.refuse_calls = True
            turn = asyncio.create_task(daemon.http.post("/api/chat", json={"session_id": "s", "content": "go"}))
            await asyncio.wait_for(daemon.model.asked.wait(), PROMPT)
            if client == "hangs up":
                turn.cancel()
                await asyncio.wait({turn})
                await asyncio.sleep(0.2)
            daemon.model.go.set()
            async with asyncio.timeout(PROMPT):
                while not daemon.model.results:
                    await asyncio.sleep(0.02)
            assert daemon.model.results[0].is_error and daemon.model.results[0].content.strip()
            if client == "waits":
                assert (await turn).status_code == 200
            await daemon.assert_alive()


async def test_a_refusal_names_the_status_and_not_the_address():
    # httpx words a 403 with the whole address, and an address can carry a key.
    with McpHttpServer() as server:
        config = {**server.config(), "url": server.url + "?api_key=canary-0b6f"}
        async with _Daemon({"remote": config}) as daemon:
            server.refuse_calls = True
            with pytest.raises(Exception, match="403") as refused:
                await asyncio.wait_for(daemon.runtime.call_tool("remote", "whoami", {}), PROMPT)
            assert "canary-0b6f" not in str(refused.value)
            assert "canary-0b6f" not in (await daemon.card())["health"]["detail"]


@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
async def test_a_failed_connect_names_no_key_and_no_header(transport, caplog):
    # The same for a connector that never got connected. h11 quotes the header it refuses to send: a stray newline
    # after a token, as a YAML block scalar leaves one, put the token on the card and in the log.
    async def refuse(reader, writer) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
        writer.close()

    listener = await asyncio.start_server(refuse, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}/mcp"
    runtime = McpRuntime({
        "key": {"url": url + "?api_key=canary-0b6f", "transport": transport},
        "header": {"url": url, "transport": transport, "headers": {"Authorization": "Bearer canary-0b6f\n"}}})
    caplog.set_level(logging.WARNING)
    await asyncio.wait_for(runtime.connect_all(), PROMPT)
    listener.close()
    detail = {status.name: status.detail for status in runtime.list_statuses()}
    assert detail == {"key": "the server answered HTTP 403", "header": "the request could not be sent"}
    assert "canary-0b6f" not in caplog.text and "MCP connection failed: key" in caplog.text


async def test_a_refused_call_with_turn_headers_leaves_the_shared_connection_up():
    with McpHttpServer() as server:
        async with _Daemon({"remote": server.config()}) as daemon:
            server.refuse_calls = True
            with pytest.raises(Exception, match="403"):
                await asyncio.wait_for(
                    daemon.runtime.call_tool("remote", "whoami", {}, turn_headers={"X-Turn": "1"}), PROMPT)
            server.refuse_calls = False
            assert (await daemon.card())["health"]["state"] == "connected"
            assert await daemon.runtime.call_tool("remote", "whoami", {}) == "ok"
            await daemon.assert_alive()


async def test_a_call_with_turn_headers_works_while_the_shared_connection_is_lost():
    # It opens a connection of its own. One refused call without a token must not lock out the calls that have one.
    with McpHttpServer() as server:
        async with _Daemon({"remote": server.config()}) as daemon:
            server.refuse_calls = True
            with pytest.raises(Exception, match="remote.*disconnected"):
                await asyncio.wait_for(daemon.runtime.call_tool("remote", "whoami", {}), PROMPT)
            server.refuse_calls = False
            assert await daemon.runtime.call_tool("remote", "whoami", {}, turn_headers={"X-Turn": "1"}) == "ok"


# ── an answer that only looks like a lost connection ─────────────────


async def test_a_servers_own_error_is_passed_on_and_the_connection_stays_up():
    # -32000 is the code the SDK uses for a closed connection, and also any server's plain "server error".
    async def busy(_session):  # noqa: ANN001, ANN202
        raise McpError(ErrorData(code=-32000, message="busy, try later"))

    async with _Daemon({"remote": mcp_stdio_server.config()}) as daemon:
        connection = daemon.runtime._sessions["remote"]
        with pytest.raises(McpError, match="busy, try later"):
            await connection.request(busy)
        assert connection.lost is None
        assert (await daemon.card())["health"]["state"] == "connected"


async def test_a_call_that_finds_the_stream_closed_waits_for_the_reason():
    # The stream closes a moment before the connection's task ends, and only the task knows why.
    closed = asyncio.Event()

    @asynccontextmanager
    async def refused():  # noqa: ANN202
        config = mcp_stdio_server.config()
        async with stdio_client(StdioServerParameters(command=config["command"], args=config["args"])) as streams:
            async with anyio.create_task_group() as clients:
                async def fail() -> None:
                    await closed.wait()
                    await asyncio.sleep(0.05)
                    raise httpx.ConnectError("connection refused")

                clients.start_soon(fail)
                yield streams

    async def send(_session) -> None:  # noqa: ANN001
        closed.set()
        raise anyio.ClosedResourceError

    connection = await McpConnection.open("remote", "streamable-http", refused(), timeout_ms=10_000)
    with pytest.raises(McpConnectionError, match="^connection refused$"):
        await connection.request(send)
    assert connection.lost == "connection refused"


@pytest.mark.parametrize("error", [anyio.ClosedResourceError(), anyio.BrokenResourceError()])
def test_a_closed_stream_is_described_in_words(error):
    assert describe_failure(ExceptionGroup("clients", [error])) == "the server closed the connection or refused a message"


# ── connectors managed over REST ─────────────────────────────────────


@pytest.mark.parametrize("transport", ["streamable-http", "sse", "stdio"])
async def test_a_connector_outlives_the_request_that_added_it(transport):
    server = None if transport == "stdio" else McpHttpServer(transport)
    tool, says = ("whoami", "ok") if server else ("greet", "hello")
    if server:
        server.__enter__()
    try:
        config = server.config() if server else mcp_stdio_server.config()
        async with _Daemon() as daemon:
            async def works() -> None:
                assert (await daemon.card())["health"]["state"] == "connected"
                assert await daemon.runtime.call_tool("remote", tool, {}) == says

            added = await daemon.http.post("/api/mcp/servers", json={"name": "remote", **config})
            assert added.json().get("applies") == "live", added.text
            await works()
            off = await daemon.http.patch("/api/mcp/servers/remote", json={"enabled": False})
            assert off.json().get("applies") == "live", off.text
            assert (await daemon.card())["health"]["state"] == "disabled"
            on = await daemon.http.patch("/api/mcp/servers/remote", json={"enabled": True})
            assert on.json().get("applies") == "live", on.text
            await works()
            gone = await daemon.http.delete("/api/mcp/servers/remote")
            assert gone.json().get("applies") == "live", gone.text
            assert (await daemon.http.get("/api/mcp/servers")).json()["servers"] == []
            await daemon.assert_alive()
    finally:
        if server:
            server.__exit__(None, None, None)


# ── a connector that changes while something waits on it ─────────────


class _Listing:
    """A server for ``McpRuntime._connect_stdio``: every connection lists two tools, and only after ``go``."""

    def __init__(self, runtime: McpRuntime, fails: Exception | None = None) -> None:
        self.asked, self.go, self.fails = asyncio.Event(), asyncio.Event(), fails
        self.connections: list[FakeMcpConnection] = []
        runtime._connect_stdio = self._connect  # type: ignore[method-assign]

    async def _connect(self, name: str, _config) -> FakeMcpConnection:  # noqa: ANN001
        self.connections.append(FakeMcpConnection(name, self))
        return self.connections[-1]

    async def list_tools(self, *_a, **_kw) -> ListToolsResult:
        self.asked.set()
        await self.go.wait()
        if self.fails:
            raise self.fails
        return ListToolsResult(tools=[Tool(name=n, inputSchema={"type": "object"}) for n in ("safe", "dangerous")])


CONFIG = {"command": "x", "allowed_tools": ["safe"]}


@pytest.mark.parametrize("fails", [None, McpConnectionError("too late")])
@pytest.mark.parametrize("forget", [True, False])
async def test_a_connector_switched_off_while_it_connects_stays_off(forget, fails):
    # It used to come back when the connect was done, and without its allowed_tools: those had been dropped.
    runtime = McpRuntime({})
    server = _Listing(runtime, fails)
    connect = asyncio.create_task(runtime.connect_server("remote", CONFIG))
    await asyncio.wait_for(server.asked.wait(), PROMPT)
    await runtime.disconnect_server("remote", forget=forget)
    server.go.set()
    assert await asyncio.wait_for(connect, PROMPT) is None
    assert server.connections[0].closed and runtime.list_tools() == []
    assert [s.state for s in runtime.list_statuses()] == ([] if forget else ["disabled"])
    with pytest.raises(ValueError, match="not connected"):
        await runtime.call_tool("remote", "dangerous", {})


async def test_the_later_of_two_connects_wins():
    runtime = McpRuntime({})
    server = _Listing(runtime)
    first = asyncio.create_task(runtime.connect_server("remote", CONFIG))
    await asyncio.wait_for(server.asked.wait(), PROMPT)
    second = asyncio.create_task(runtime.connect_server("remote", CONFIG))
    await asyncio.sleep(0)
    server.go.set()
    assert await first is None and (await second).allowed_count == 1
    assert [c.closed for c in server.connections] == [True, False]
    assert runtime._sessions["remote"] is server.connections[1]
    assert [t.tool_name for t in runtime.list_tools()] == ["safe"]


async def test_a_connect_during_a_slow_switch_off_keeps_its_allowlist():
    runtime = McpRuntime({})
    server = _Listing(runtime)
    server.go.set()
    await runtime.connect_server("remote", CONFIG)
    closing, closed = asyncio.Event(), asyncio.Event()

    async def slowly() -> None:
        closing.set()
        await closed.wait()

    server.connections[0].close = slowly
    off = asyncio.create_task(runtime.disconnect_server("remote", forget=True))
    await asyncio.wait_for(closing.wait(), PROMPT)
    assert await runtime.connect_server("remote", CONFIG) is not None
    closed.set()
    await off
    assert [t.tool_name for t in runtime.list_tools()] == ["safe"]
    with pytest.raises(PermissionError, match="allowed_tools"):
        await runtime.call_tool("remote", "dangerous", {})


@pytest.mark.parametrize("ends", ["fails", "is lost", "is stopped"])
async def test_a_connect_that_ends_during_the_listing_closes_its_connection(ends):
    runtime = McpRuntime({})
    server = _Listing(runtime, RuntimeError("no tools for you") if ends == "fails" else None)
    connect = asyncio.create_task(runtime.connect_server("remote", CONFIG))
    await asyncio.wait_for(server.asked.wait(), PROMPT)
    connection = server.connections[0]
    if ends == "is stopped":
        connect.cancel()
        with pytest.raises(asyncio.CancelledError):
            await connect
        assert connection.stopped
    else:
        if ends == "is lost":
            connection.lost = "the server answered HTTP 502"
        server.go.set()
        assert await asyncio.wait_for(connect, PROMPT) is None
        assert connection.closed
        assert runtime.list_statuses()[0].detail == (connection.lost or "no tools for you")
    assert runtime._sessions == {} and runtime.list_tools() == []


async def test_what_an_old_connection_says_does_not_reach_the_new_ones_card():
    runtime = McpRuntime({})
    server = _Listing(runtime)
    server.go.set()
    await runtime.connect_server("remote", CONFIG)
    old = runtime._sessions["remote"]
    pinged, answer = asyncio.Event(), asyncio.Event()

    async def ping(_send) -> None:  # noqa: ANN001
        pinged.set()
        await answer.wait()
        raise McpConnectionError("the connection was closed")

    old.request = ping
    probe = asyncio.create_task(runtime.probe("remote"))
    await asyncio.wait_for(pinged.wait(), PROMPT)
    await runtime.connect_server("remote", CONFIG)
    answer.set()
    assert await probe is False
    old.lost = "the server answered HTTP 502"
    runtime._connection_lost(old)
    assert runtime.list_statuses()[0].state == "connected"


# ── stopping ─────────────────────────────────────────────────────────


async def test_shutdown_closes_every_connector_even_a_dead_one(caplog):
    loop_errors: list = []
    asyncio.get_running_loop().set_exception_handler(lambda _loop, context: loop_errors.append(context))
    with McpHttpServerProcess() as dead, McpHttpServer("sse") as sse, McpHttpServer() as http:
        servers = {"dead": dead.config(), "sse": sse.config(), "http": http.config(),
                   "local": mcp_stdio_server.config()}
        async with _Daemon(servers) as daemon:
            pid = int(await daemon.runtime.call_tool("local", "pid", {}))
            dead.kill()
            _failed_with_a_reason(await daemon.card("dead"))
            before = asyncio.all_tasks()
        await daemon.assert_shut_down()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        gc.collect()  # an abandoned client complains when it is collected
        await asyncio.sleep(0.1)
        left = [t for t in before if not t.done() and t is not asyncio.current_task()]
        assert left == [], "a connector's tasks outlived the shutdown"
    assert loop_errors == []
    assert "cancel scope" not in caplog.text


async def test_a_stopped_call_stops_and_the_connection_stays_up(caplog):
    caplog.set_level(logging.ERROR)
    async with _Daemon({"remote": mcp_stdio_server.config()}) as daemon:
        call = asyncio.create_task(daemon.runtime.call_tool("remote", "hang", {}))
        await asyncio.sleep(0.3)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(call, 2)
        assert await daemon.runtime.call_tool("remote", "greet", {}) == "hello"
        await daemon.assert_alive()
    assert caplog.text == ""


async def test_switching_a_connector_off_ends_a_call_that_is_waiting_on_it():
    async with _Daemon({"remote": mcp_stdio_server.config()}) as daemon:
        call = asyncio.create_task(daemon.runtime.call_tool("remote", "hang", {}))
        await asyncio.sleep(0.3)
        await daemon.runtime.disconnect_server("remote")
        with pytest.raises(Exception, match="remote.*disconnected"):
            await asyncio.wait_for(call, PROMPT)
        assert daemon.runtime.list_statuses()[0].state == "disabled"


@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
async def test_a_cancelled_connect_is_cancelled_and_leaves_nothing_open(transport):
    # A server that takes the connection and never answers: the caller is stopped while it waits.
    async def silent(_reader, writer) -> None:
        try:
            await asyncio.sleep(60)
        finally:
            writer.close()

    before = asyncio.all_tasks()
    listener = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = listener.sockets[0].getsockname()[1]
    runtime = McpRuntime({})
    connect = asyncio.create_task(runtime.connect_server(
        "remote", {"url": f"http://127.0.0.1:{port}/mcp", "transport": transport}))
    await asyncio.sleep(0.3)
    connect.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(connect, 2)
    await asyncio.sleep(0.2)
    left = [t for t in asyncio.all_tasks() - before if "silent" not in repr(t)]
    listener.close()
    assert left == []


async def test_a_stdio_server_that_never_answers_is_not_left_running(tmp_path):
    # Boot goes on without it after connectionTimeoutMs, and its process ends too.
    pid = tmp_path / "pid"
    mute = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(60)"
    runtime = McpRuntime({"remote": {
        "command": sys.executable, "args": ["-c", mute, str(pid)], "connectionTimeoutMs": 3000}})
    await asyncio.wait_for(runtime.connect_all(), PROMPT)
    status = runtime.list_statuses()[0]
    assert status.state == "failed" and "timed out after 3000ms" in status.detail
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)


async def test_a_stopped_call_with_turn_headers_closes_its_own_connection():
    with McpHttpServer() as server:
        runtime = McpRuntime({"remote": server.config()})
        await runtime.connect_all()
        shared = set(runtime._connections)
        server.hold_calls = True
        call = asyncio.create_task(runtime.call_tool("remote", "whoami", {}, turn_headers={"X-Turn": "1"}))
        async with asyncio.timeout(PROMPT):
            while runtime._connections == shared:
                await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(call, 2)
        async with asyncio.timeout(PROMPT):
            while runtime._connections != shared:
                await asyncio.sleep(0.02)
        server.hold_calls = False
        assert await runtime.call_tool("remote", "whoami", {}) == "ok"
        await runtime.close()
        assert runtime._connections == set()


async def test_shutdown_waits_for_slow_connections_side_by_side():
    # And for one that no connector holds: a call with turn headers opens its own.
    runtime = McpRuntime({})
    connections = [FakeMcpConnection(name, None) for name in "abcd"]
    together = asyncio.Barrier(len(connections))
    for connection in connections:
        connection.close = together.wait
    runtime._sessions.update({c.server_name: c for c in connections[:3]})
    runtime._connections.update(connections)
    await asyncio.wait_for(runtime.close(), 2)
    assert runtime._sessions == {}


@pytest.mark.parametrize("hangs", ["on the way in", "on the way out"])
async def test_a_connect_that_hangs_is_bounded(monkeypatch, hangs):
    # An SSE server that never names its endpoint, or one that fails the handshake and then ignores the goodbye.
    monkeypatch.setattr(connection_module, "_CLOSE_TIMEOUT_S", 0.3)
    entered = asyncio.Event()

    @asynccontextmanager
    async def silent():  # noqa: ANN202
        entered.set()
        if hangs == "on the way in":
            await asyncio.sleep(60)
        config = mcp_stdio_server.config()
        async with stdio_client(StdioServerParameters(
                command=sys.executable, args=["-c", "import time; time.sleep(60)"], env=config.get("env"))) as streams:
            try:
                yield streams
            finally:
                await asyncio.sleep(60)

    before = asyncio.all_tasks()
    with pytest.raises(McpConnectionError, match="timed out after 200ms"):
        await asyncio.wait_for(McpConnection.open("remote", "sse", silent(), timeout_ms=200), PROMPT)
    assert entered.is_set()
    async with asyncio.timeout(PROMPT):
        while asyncio.all_tasks() - before:
            await asyncio.sleep(0.02)


async def test_a_stopped_caller_does_not_wait_for_the_goodbye():
    goodbye = asyncio.Event()

    @asynccontextmanager
    async def polite():  # noqa: ANN202
        config = mcp_stdio_server.config()
        async with stdio_client(StdioServerParameters(command=config["command"], args=config["args"])) as streams:
            try:
                yield streams
            finally:
                await goodbye.wait()

    connection = await McpConnection.open("remote", "stdio", polite(), timeout_ms=10_000)

    async def turn() -> None:
        async with connection:
            await asyncio.sleep(60)

    caller = asyncio.create_task(turn())
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(caller, 2)
    assert not connection._task.done()
    goodbye.set()
    await asyncio.wait_for(connection.close(), PROMPT)


async def test_a_connection_that_will_not_close_is_cancelled(monkeypatch, caplog):
    monkeypatch.setattr(connection_module, "_CLOSE_TIMEOUT_S", 0.3)
    left = asyncio.Event()

    @asynccontextmanager
    async def stubborn():  # noqa: ANN202
        config = mcp_stdio_server.config()
        async with stdio_client(StdioServerParameters(command=config["command"], args=config["args"])) as streams:
            try:
                yield streams
            finally:
                try:
                    await asyncio.sleep(60)
                finally:
                    left.set()

    connection = await McpConnection.open("remote", "stdio", stubborn(), timeout_ms=10_000)
    await asyncio.wait_for(connection.close(), PROMPT)
    assert left.is_set() and connection._task.done()
    assert "did not close" in caplog.text


async def test_a_cancellation_inside_a_failed_connect_is_an_ordinary_error():
    # A group that carries one is a BaseException: "except Exception", the fail-soft boot, would let it through.
    @asynccontextmanager
    async def broken():  # noqa: ANN202
        raise BaseExceptionGroup("connect", [asyncio.CancelledError()])
        yield

    with pytest.raises(McpConnectionError):
        await McpConnection.open("remote", "sse", broken(), timeout_ms=1000)


async def test_an_error_after_a_cancelled_connect_is_not_reported_as_unread():
    errors: list = []
    asyncio.get_running_loop().set_exception_handler(lambda _loop, context: errors.append(context))
    entered = asyncio.Event()

    @asynccontextmanager
    async def clumsy():  # noqa: ANN202
        entered.set()
        try:
            await asyncio.sleep(60)
        finally:
            raise RuntimeError("while leaving")
        yield

    connect = asyncio.create_task(McpConnection.open("remote", "sse", clumsy(), timeout_ms=1000))
    await asyncio.wait_for(entered.wait(), PROMPT)
    connect.cancel()
    with pytest.raises(asyncio.CancelledError):
        await connect
    await asyncio.sleep(0.1)
    gc.collect()
    assert errors == []
