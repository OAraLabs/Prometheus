"""A connector connection with no transport, for tests that stub the MCP SDK away.

Stands in for ``prometheus.mcp.connection.McpConnection``: *session* is the test's mock, and a request is made on it
directly. It holds no task, so it also works where every request runs in an event loop of its own (``TestClient``
outside a ``with`` block).
"""

from __future__ import annotations

from typing import Any


class FakeMcpConnection:
    lost: str | None = None
    on_lost = None

    def __init__(self, server_name: str, session: Any, transport_type: str = "stdio") -> None:
        self.server_name = server_name
        self.session = session
        self.transport_type = transport_type

        self.stopped = self.closed = False

    async def request(self, send: Any) -> Any:
        return await send(self.session)

    def stop(self) -> None:
        self.stopped = True

    async def close(self) -> None:
        self.stopped = self.closed = True
