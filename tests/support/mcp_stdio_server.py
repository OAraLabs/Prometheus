"""A real MCP server over stdio, for tests that need its process to die.

The SDK's own server (FastMCP). ``pid`` tells the test which process to kill;
``hang`` never answers, so a test can end the server under a waiting call;
``garble`` prints a byte that is not UTF-8 a moment after it has answered.
Run by path: only the SDK is imported, so the child needs no ``PYTHONPATH``.
"""

from __future__ import annotations

import asyncio
import os
import sys

from mcp.server.fastmcp import FastMCP


def config() -> dict:
    return {"command": sys.executable, "args": [os.path.abspath(__file__)]}


if __name__ == "__main__":
    server = FastMCP("local-tools")

    @server.tool()
    def pid() -> str:
        """The server's process id."""
        return str(os.getpid())

    @server.tool()
    def greet() -> str:
        """Say hello."""
        return "hello"

    @server.tool()
    async def garble() -> str:
        """Print a line that is not text."""
        asyncio.get_running_loop().call_later(0.2, os.write, 1, b"caf\xe9\n")
        return "wait for it"

    @server.tool()
    async def hang() -> str:
        """Never answer."""
        await asyncio.Event().wait()
        return "unreachable"

    server.run("stdio")
