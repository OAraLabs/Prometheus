"""MCP Runtime — connect to servers, discover tools, call them.

Donor: OpenClaw src/agents/pi-bundle-mcp-runtime.ts
License: MIT (OpenClaw Foundation)

Source: Prometheus (OAra Labs)
License: MIT
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import McpHttpClientFactory, create_mcp_http_client

from prometheus.mcp.connection import McpConnection, McpConnectionError, McpStreams, describe_failure
from prometheus.mcp.names import sanitize_server_name
from prometheus.mcp.transport import (
    ResolvedHttpTransport,
    ResolvedStdioTransport,
    resolve_transport,
)
from prometheus.mcp.types import (
    McpCatalogTool,
    McpConnectionStatus,
    McpServerCatalog,
    McpToolCatalog,
    create_config_fingerprint,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers ported from OpenClaw pi-bundle-mcp-runtime.ts
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _http_streams(config: ResolvedHttpTransport, auth: httpx.Auth | None) -> AsyncIterator[McpStreams]:
    """*config*'s transport, open: streamable HTTP or SSE."""
    timeout_s = config.timeout_ms / 1000
    client_factory: McpHttpClientFactory = create_mcp_http_client
    if config.ssrf_guard:
        from prometheus.mcp.oauth import _SsrfSafeAsyncTransport

        def _guarded_client_factory(
            headers: dict[str, str] | None = None,
            timeout: httpx.Timeout | None = None,
            auth: httpx.Auth | None = None,
        ) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                headers=headers,
                timeout=timeout or httpx.Timeout(timeout_s, read=300.0),
                auth=auth,
                follow_redirects=False,
                trust_env=False,
                transport=_SsrfSafeAsyncTransport(),
            )

        client_factory = _guarded_client_factory

    if config.transport_type == "streamable-http":
        # The SDK's own client factory (redirect and origin handling) unless guarded,
        # with the stored headers (and OAuth auth adapter when signed in); the
        # SDK's 300 s read timeout for the stream.
        async with (
            client_factory(
                headers=config.headers, timeout=httpx.Timeout(timeout_s, read=300.0), auth=auth
            ) as http_client,
            streamable_http_client(config.url, http_client=http_client) as (read_stream, write_stream, _session_id),
        ):
            yield read_stream, write_stream
    else:
        async with sse_client(
            config.url, headers=config.headers, timeout=timeout_s, httpx_client_factory=client_factory, auth=auth
        ) as (read_stream, write_stream):
            yield read_stream, write_stream


async def _list_all_tools(session: ClientSession) -> list:
    """List all tools, handling pagination (from OpenClaw listAllTools)."""
    tools: list = []
    cursor = None
    while True:
        result = await session.list_tools(cursor=cursor if cursor else None)
        tools.extend(result.tools)
        cursor = getattr(result, "nextCursor", None)
        if not cursor:
            break
    return tools


# ---------------------------------------------------------------------------
# McpRuntime
# ---------------------------------------------------------------------------


class McpRuntime:
    """MCP runtime — manages server connections and provides tool access.

    Simplified from OpenClaw SessionMcpRuntime: single runtime instance
    (not per-session) since Prometheus typically runs one agent loop.
    """

    def __init__(self, server_configs: dict[str, dict], *, oauth_manager: Any | None = None) -> None:
        self._server_configs = server_configs
        self._oauth_manager = oauth_manager
        self._config_fingerprint = create_config_fingerprint(server_configs)
        self._sessions: dict[str, McpConnection] = {}
        #: The latest connect of each connector. One that finds another here when it is done, or none, is out of date.
        self._attempts: dict[str, object] = {}
        # Every connection that is open, a call's own (turn_headers) included: what close() has to end.
        self._connections: set[McpConnection] = set()
        self._catalog: McpToolCatalog | None = None
        self._statuses: dict[str, McpConnectionStatus] = {
            name: McpConnectionStatus(name=name, state="pending")
            for name in server_configs
        }
        # FOUNDATION 2.3a: per-server allowlist. None = no allowlist (every
        # offered tool loads). Parsed once here so call_tool() can enforce
        # the same set the discovery filter applied — a catalog-only filter
        # is bypassable by the registry's "lucky guess" execution path.
        self._allowed_tools: dict[str, set[str] | None] = {
            name: self._parse_allowed(raw)
            for name, raw in server_configs.items()
        }
        # #332 (REST lifecycle): safe-name dedup must survive individual
        # connects/disconnects, so the set lives on the runtime instead of
        # being minted per connect_all pass.
        self._used_safe_names: set[str] = set()
        self._safe_names: dict[str, str] = {}

    @staticmethod
    def _parse_allowed(raw: Any) -> set[str] | None:
        if isinstance(raw, dict) and isinstance(
            raw.get("allowed_tools"), (list, tuple, set)
        ):
            return {str(t) for t in raw["allowed_tools"]}
        return None

    @property
    def config_fingerprint(self) -> str:
        return self._config_fingerprint

    async def connect_all(self) -> None:
        """Connect all configured MCP servers and discover tools."""
        if not self._server_configs:
            logger.info("MCP: no servers configured")
            return

        self._catalog = self._catalog or McpToolCatalog(
            version=1, generated_at=time.time(),
        )
        for server_name, raw_config in list(self._server_configs.items()):
            await self.connect_server(server_name, raw_config)

        connected = sum(1 for s in self._statuses.values() if s.state == "connected")
        logger.info("MCP: %d/%d servers connected", connected, len(self._statuses))

    async def connect_server(
        self, server_name: str, raw_config: dict
    ) -> McpServerCatalog | None:
        """Connect ONE server and add its tools to the catalog (#332).

        Extracted from connect_all so the REST lifecycle can add/reconnect a
        server on a running daemon. Idempotent-ish: an already-connected
        server is disconnected first, so a reconnect re-discovers with the
        current allowed_tools. Returns the server's catalog entry, or None
        on failure (the failure is recorded in the status map — same
        fail-soft contract connect_all always had).
        """
        if server_name in self._sessions:
            await self.disconnect_server(server_name)
        attempt = self._attempts[server_name] = object()
        self._server_configs[server_name] = raw_config
        self._allowed_tools[server_name] = self._parse_allowed(raw_config)
        if self._catalog is None:
            self._catalog = McpToolCatalog(version=1, generated_at=time.time())

        resolved = resolve_transport(server_name, raw_config)
        if not resolved:
            self._statuses[server_name] = McpConnectionStatus(
                name=server_name,
                state="failed",
                detail="Could not resolve transport config",
            )
            return None

        if server_name in self._safe_names:
            safe_name = self._safe_names[server_name]
        else:
            safe_name = sanitize_server_name(server_name, self._used_safe_names)
            self._safe_names[server_name] = safe_name

        connection: McpConnection | None = None
        try:
            if isinstance(resolved, ResolvedStdioTransport):
                connection = await self._connect_stdio(server_name, resolved)
            elif isinstance(resolved, ResolvedHttpTransport):
                connection = await self._connect_http(server_name, resolved)
            else:
                return None

            # Discover tools
            listed_tools = await connection.request(_list_all_tools)
            if connection.lost is not None:
                raise McpConnectionError(connection.lost)  # it answered and went away
            if self._attempts.get(server_name) is not attempt:
                # Switched off, deleted or connected again meanwhile. Its allowlist went with it, so going on would
                # offer every tool the server has.
                logger.info("MCP connection dropped: %s changed while it was connecting", server_name)
                await connection.close()
                return None

            allowed = self._allowed_tools.get(server_name)
            excluded = 0
            for tool in listed_tools:
                tool_name = tool.name.strip()
                if not tool_name:
                    continue
                if allowed is not None and tool_name not in allowed:
                    excluded += 1
                    continue
                annotations = getattr(tool, "annotations", None)
                self._catalog.tools.append(McpCatalogTool(
                    server_name=server_name,
                    safe_server_name=safe_name,
                    tool_name=tool_name,
                    description=tool.description or f"MCP tool from {server_name}",
                    input_schema=dict(tool.inputSchema) if tool.inputSchema else {
                        "type": "object", "properties": {},
                    },
                    read_only_hint=getattr(
                        annotations, "readOnlyHint", None
                    ),
                ))
            if excluded:
                # No silent caps: a filtered offering must be visible in
                # the boot log, or "covered everything" is inferred.
                logger.info(
                    "MCP %s: allowed_tools excluded %d of %d offered "
                    "tool(s)", server_name, excluded, len(listed_tools),
                )

            entry = McpServerCatalog(
                server_name=server_name,
                launch_summary=resolved.description,
                tool_count=len(listed_tools),
                allowed_count=len(listed_tools) - excluded,
            )
            self._catalog.servers[server_name] = entry

            connection.on_lost = self._connection_lost
            self._sessions[server_name] = connection
            self._statuses[server_name] = McpConnectionStatus(
                name=server_name,
                state="connected",
                transport=resolved.kind,
                tool_count=len(listed_tools),
            )
            logger.info(
                "MCP connected: %s (%d tools)", server_name, len(listed_tools)
            )
            return entry

        except asyncio.CancelledError:
            if connection is not None:
                connection.stop()
            raise
        except Exception as e:
            if connection is not None:
                await connection.close()
            reason = describe_failure(e)
            logger.warning("MCP connection failed: %s - %s", server_name, reason)
            if self._attempts.get(server_name) is attempt:  # else the card is about something newer
                self._statuses[server_name] = McpConnectionStatus(
                    name=server_name,
                    state="failed",
                    transport=resolved.kind,
                    detail=reason,
                )
            return None

    async def disconnect_server(
        self, server_name: str, *, forget: bool = False
    ) -> None:
        """Close one server's session and drop its tools from the catalog.

        ``forget=True`` (DELETE) also drops the config/status/allowlist
        entries; the default (disable/reconnect) keeps them, with the
        status marked ``disabled`` so a card can say so honestly.
        """
        self._attempts.pop(server_name, None)  # one that is still connecting is dropped when it gets there
        connection = self._sessions.pop(server_name, None)
        if self._catalog is not None:
            self._catalog.tools = [
                t for t in self._catalog.tools
                if t.server_name != server_name
            ]
            self._catalog.servers.pop(server_name, None)
        if forget:
            self._server_configs.pop(server_name, None)
            self._allowed_tools.pop(server_name, None)
            self._statuses.pop(server_name, None)
        else:
            self._statuses[server_name] = McpConnectionStatus(
                name=server_name, state="disabled",
            )
        if connection is not None:
            await connection.close()  # last: a connect that starts during this wait keeps what it writes

    def _connection_lost(self, connection: McpConnection) -> None:
        """A connector's connection ended and nobody asked it to: its card says failed, and why."""
        name = connection.server_name
        if self._sessions.get(name) is not connection:
            return  # replaced or switched off meanwhile
        logger.warning("MCP connection lost: %s - %s", name, connection.lost)
        self._statuses[name] = McpConnectionStatus(
            name=name,
            state="failed",
            transport=connection.transport_type,
            detail=f"connection lost: {connection.lost}",
        )

    async def probe(self, server_name: str, timeout_s: float = 3.0) -> bool:
        """A PROBED health answer, not a config echo (#332's amber-lock
        discipline): ping the live session; a dead subprocess reads as
        unhealthy on the card, never as an empty success. Downgrades the
        status on failure so the next GET agrees with reality."""
        connection = self._sessions.get(server_name)
        if connection is None:
            return False
        try:
            await asyncio.wait_for(
                connection.request(lambda session: session.send_ping()), timeout=timeout_s
            )
            return True
        except Exception as e:  # noqa: BLE001 — any failure = unhealthy
            # A lost connection has said why itself, and one that was switched off meanwhile is not unhealthy.
            if connection.lost is None and self._sessions.get(server_name) is connection:
                reason = f"no answer in {timeout_s:g} s" if isinstance(e, asyncio.TimeoutError) else str(e)[:150]
                self._statuses[server_name] = McpConnectionStatus(
                    name=server_name,
                    state="failed",
                    transport=connection.transport_type,
                    detail=f"probe failed: {reason}",
                )
            return False

    def _track(self, connection: McpConnection) -> McpConnection:
        self._connections.add(connection)
        connection.when_closed(self._connections.discard)
        return connection

    async def _connect_stdio(
        self,
        server_name: str,
        config: ResolvedStdioTransport,
    ) -> McpConnection:
        """Connect to a stdio MCP server."""
        logger.info("MCP connecting (stdio): %s -> %s", server_name, config.description)
        streams = stdio_client(StdioServerParameters(
            command=config.command,
            args=config.args,
            env=config.env,
            cwd=config.cwd,
        ))
        return self._track(await McpConnection.open(
            server_name, "stdio", streams, timeout_ms=config.timeout_ms))

    def _oauth_auth_for(self, server_name: str) -> httpx.Auth | None:
        mgr = self._oauth_manager
        if mgr is None:
            from prometheus.mcp.oauth import McpOAuthManager, McpOAuthStore

            store = McpOAuthStore()
            if store.get(server_name) is None:
                return None
            mgr = McpOAuthManager(store)
            self._oauth_manager = mgr
        return mgr.build_httpx_auth(server_name)

    async def _connect_http(
        self,
        server_name: str,
        config: ResolvedHttpTransport,
    ) -> McpConnection:
        """Connect to an MCP server over streamable HTTP or SSE.

        The stored ``headers`` (a bearer, usually) or OAuth 2.1 access token go
        on every request to the server and nowhere else: the log line names the
        URL with any password masked, never a header or token.
        """
        logger.info(
            "MCP connecting (%s): %s -> %s",
            config.transport_type, server_name, config.description,
        )
        return self._track(await self._open_http(server_name, config, auth=self._oauth_auth_for(server_name)))

    @staticmethod
    async def _open_http(
        server_name: str,
        config: ResolvedHttpTransport,
        *,
        auth: httpx.Auth | None = None,
    ) -> McpConnection:
        """An open connection over *config*'s transport."""
        return await McpConnection.open(
            server_name, config.transport_type, _http_streams(config, auth), timeout_ms=config.timeout_ms)

    def check_turn_headers(self, raw: Any) -> dict[str, dict[str, str]]:
        """Validate a chat request's ``mcp_headers``: ``{server: {Header: value}}``.

        Raises ValueError with a client-facing message (never a header value)
        for a malformed map, a server that is not configured, or one not reached
        over HTTP (a stdio server has no request to put a header on). A header
        that cannot be delivered is refused, never silently dropped.
        """
        from prometheus.mcp.store import McpStoreError, check_header_map

        if not isinstance(raw, dict):
            raise ValueError("mcp_headers must be an object: {server: {Header: value}}")
        out: dict[str, dict[str, str]] = {}
        for name, headers in raw.items():
            if name not in self._server_configs:
                raise ValueError(f"mcp_headers names {name!r}, which is not a configured MCP server")
            if not isinstance(resolve_transport(name, self._server_configs[name]), ResolvedHttpTransport):
                raise ValueError(
                    f"mcp_headers names {name!r}, which is not reached over HTTP, so a header cannot reach it")
            try:
                out[name] = dict(check_header_map(headers, f"mcp_headers[{name!r}]"))
            except McpStoreError as exc:
                raise ValueError(str(exc)) from None
            reserved = sorted(k for k in out[name] if k.lower().startswith("x-prometheus-"))
            if reserved:
                # Prometheus's own headers (the approval request id) come from Prometheus, never from a chat client.
                raise ValueError(f"mcp_headers[{name!r}] may not set {reserved[0]!r}: X-Prometheus- headers are "
                                 "set by Prometheus only")
        return out

    # ------------------------------------------------------------------
    # Public query interface
    # ------------------------------------------------------------------

    def get_catalog(self) -> McpToolCatalog:
        """Get the tool catalog (call connect_all first)."""
        return self._catalog or McpToolCatalog()

    def list_statuses(self) -> list[McpConnectionStatus]:
        """Get connection status for all servers."""
        return sorted(self._statuses.values(), key=lambda s: s.name)

    def list_tools(self) -> list[McpCatalogTool]:
        """Get all discovered tools across connected servers."""
        return self._catalog.tools if self._catalog else []

    def is_http_server(self, server_name: str) -> bool:
        """True if *server_name* is connected over streamable-http or sse."""
        sess = self._sessions.get(server_name)
        return sess is not None and sess.transport_type in ("streamable-http", "sse")

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        turn_headers: dict[str, str] | None = None,
    ) -> str:
        """Call an MCP tool and return stringified result.

        ``turn_headers`` (a chat request's headers for this server, this turn)
        are sent over a connection of the call's own, opened and closed around
        it, on top of the stored headers. The shared connection never carries
        them, so no other turn can.
        """
        connection = self._sessions.get(server_name)
        if connection is None:
            raise ValueError(f"MCP server not connected: {server_name}")

        # FOUNDATION 2.3a: the allowlist is enforced at the CALL, not only
        # at discovery. Discovery filtering keeps excluded tools out of the
        # catalog and registry, but the registry executes lucky-guess names
        # and adapters outlive config edits — the call seam is the one
        # every path funnels through.
        allowed = self._allowed_tools.get(server_name)
        if allowed is not None and tool_name not in allowed:
            raise PermissionError(
                f"MCP tool {tool_name!r} is not in allowed_tools for "
                f"server {server_name!r}"
            )

        logger.debug("MCP call: %s/%s", server_name, tool_name)
        if turn_headers:
            resolved = resolve_transport(server_name, self._server_configs.get(server_name) or {})
            if not isinstance(resolved, ResolvedHttpTransport):
                raise ValueError(f"MCP server {server_name!r} is not reached over HTTP")
            config = dataclasses.replace(resolved, headers={**(resolved.headers or {}), **turn_headers})
            try:
                own = self._track(await self._open_http(server_name, config, auth=self._oauth_auth_for(server_name)))
                async with own:
                    result = await own.request(lambda session: session.call_tool(tool_name, arguments))
            except (McpConnectionError, httpx.HTTPError, ExceptionGroup) as exc:
                raise McpConnectionError(
                    f"MCP server {server_name!r} did not take the call: {describe_failure(exc)}") from exc
        else:
            try:
                result = await connection.request(lambda session: session.call_tool(tool_name, arguments))
            except McpConnectionError as exc:
                raise McpConnectionError(
                    f"MCP server {server_name!r} is disconnected ({exc}). It stays disconnected until it is "
                    "switched off and on again under Connectors, or Prometheus restarts.") from exc

        # Stringify result (from OpenClaw pi-bundle-mcp-materialize.ts)
        parts: list[str] = []
        for item in result.content:
            if getattr(item, "type", None) == "text":
                parts.append(getattr(item, "text", ""))
            else:
                parts.append(str(item))

        if not parts:
            parts.append("(no output)")

        return "\n".join(parts).strip()

    async def close(self) -> None:
        """Close all MCP connections."""
        self._attempts.clear()
        # All at once: each may take its time to say goodbye, and a slow one does not hold up the others.
        await asyncio.gather(*(c.close() for c in {*self._sessions.values(), *self._connections}))

        self._sessions.clear()
        self._catalog = None
