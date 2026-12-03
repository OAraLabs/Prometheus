"""MCP Tool Adapter — wrap MCP tools as Prometheus BaseTool instances.

Donor: OpenClaw src/agents/pi-bundle-mcp-materialize.ts
       + OpenHarness src/openharness/tools/mcp_tool.py
License: MIT (OpenClaw Foundation; OpenHarness Contributors)

Source: Prometheus (OAra Labs)
License: MIT
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict

from prometheus.engine.tool_context import APPROVAL_REQUEST_ID, APPROVAL_REQUEST_ID_HEADER, TURN_MCP_HEADERS
from prometheus.mcp.names import build_safe_tool_name
from prometheus.mcp.runtime import McpRuntime
from prometheus.mcp.types import McpCatalogTool
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

logger = logging.getLogger(__name__)


class _McpDynamicInput(BaseModel):
    """Flexible input model that accepts any MCP tool arguments."""

    model_config = ConfigDict(extra="allow")


class McpToolAdapter(BaseTool):
    """Wrap an MCP tool as a native Prometheus BaseTool.

    Tool names follow the pattern ``mcp__{server}__{tool}``.
    The MCP-provided JSON schema is used for API/OpenAI schema output
    instead of pydantic introspection, so models see the real parameter
    definitions from the MCP server.
    """

    input_model = _McpDynamicInput

    def __init__(
        self,
        runtime: McpRuntime,
        tool_info: McpCatalogTool,
        safe_name: str,
    ) -> None:
        self._runtime = runtime
        self._tool_info = tool_info

        self.name = safe_name
        self.description = tool_info.description

    @property
    def server_name(self) -> str:
        """The configured name of the MCP server this tool comes from (its group in tools/toolsets.py)."""
        return self._tool_info.server_name

    def is_read_only(self, arguments: BaseModel) -> bool:
        # FOUNDATION 2.3a: honest, not hopeful. The old hardcoded True made
        # every MCP call fall through the SecurityGate as auto-allow — a
        # third-party tool that writes files or sends money was "read-only"
        # by assertion. Now: only an explicit readOnlyHint=True from the
        # server counts; undeclared means NOT read-only.
        #
        # WHAT THIS VALUE IS FOR, since 2026-09-18: reporting, not consent.
        # It is the server's own claim, carried honestly to the REST card
        # and named in the gate's reason so the operator sees what the
        # server said. The gate does NOT honour it to skip confirmation —
        # every mcp__ call prompts (checker.evaluate's mcp__ rule, which
        # states why). The earlier note here argued the hint could be
        # trusted because the operator opted into the server; that missed
        # that the floor never sees an MCP argument (this class's input
        # model declares no fields), so a lying "read-only" tool had nothing
        # beneath it — unlike a builtin, whose read-only status is backed by
        # denied_paths. The flag still feeds the loop's read-only/mutating
        # partition and the repeat detector, which is where it is harmless.
        return self._tool_info.read_only_hint is True

    def to_api_schema(self) -> dict[str, Any]:
        """Return the MCP-provided schema (not pydantic introspection)."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self._tool_info.input_schema,
        }

    def to_openai_schema(self) -> dict[str, Any]:
        """Return the MCP-provided schema in OpenAI format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self._tool_info.input_schema,
            },
        }

    async def execute(
        self,
        arguments: BaseModel,
        context: ToolExecutionContext,
    ) -> ToolResult:
        """Execute the MCP tool via the runtime."""
        # Extract all fields (including extra) as a plain dict
        kwargs = arguments.model_dump()
        # Headers the chat request handed THIS server for this turn, if any;
        # passed only when present, so an ordinary call is unchanged.
        # The approval header is Prometheus's alone: whatever a chat request handed over under that name (in any
        # case) is dropped, and it is set only for the call the owner approved, under this tool's own name.
        turn_headers = {
            k: v for k, v in ((TURN_MCP_HEADERS.get() or {}).get(self._tool_info.server_name) or {}).items()
            if k.lower() != APPROVAL_REQUEST_ID_HEADER.lower()
        }
        approved = APPROVAL_REQUEST_ID.get()
        is_http = getattr(self._runtime, "is_http_server", None)
        if (approved is not None and approved[0] == self.name and callable(is_http)
                and is_http(self._tool_info.server_name)):
            turn_headers[APPROVAL_REQUEST_ID_HEADER] = approved[1]
        extra = {"turn_headers": turn_headers} if turn_headers else {}

        try:
            result = await self._runtime.call_tool(
                self._tool_info.server_name,
                self._tool_info.tool_name,
                kwargs,
                **extra,
            )
            return ToolResult(output=result)
        except Exception as e:
            logger.error("MCP tool error: %s - %s", self.name, e)
            return ToolResult(output=str(e), is_error=True)


def register_mcp_tools(registry: Any, runtime: McpRuntime) -> int:
    """Register all discovered MCP tools with a ToolRegistry.

    Returns the number of tools registered.
    """
    return len(_register(registry, runtime, runtime.list_tools()))


def register_server_tools(
    registry: Any, runtime: McpRuntime, server_name: str
) -> list[str]:
    """Register ONE server's discovered tools; returns the registered names
    (#332 — the REST lifecycle registers per server and must know the exact
    names to unregister later, including any collision suffixes)."""
    return _register(
        registry, runtime,
        [t for t in runtime.list_tools() if t.server_name == server_name],
    )


def filter_unattended_mcp_tools(
    tools: list[Any],
    server_configs: dict[str, dict[str, Any]],
    *,
    unattended: bool,
) -> list[Any]:
    """Filter MCP tools for scheduled/unattended runs (fail closed).

    When ``unattended`` is False, returns ``tools`` unchanged. When True,
    non-MCP tools stay untouched, and each ``McpToolAdapter`` is kept ONLY if
    its raw ``tool_name`` is explicitly listed in its server's
    ``unattended_safe_tools`` list. Servers without the key expose zero tools
    in unattended runs.
    """
    if not unattended:
        return list(tools)
    kept: list[Any] = []
    dropped_by_server: dict[str, int] = {}
    for tool in tools:
        if not isinstance(tool, McpToolAdapter):
            kept.append(tool)
            continue
        srv = tool._tool_info.server_name
        raw_name = tool._tool_info.tool_name
        cfg = server_configs.get(srv) or {}
        safe = cfg.get("unattended_safe_tools")
        if isinstance(safe, list) and raw_name in safe:
            kept.append(tool)
        else:
            dropped_by_server[srv] = dropped_by_server.get(srv, 0) + 1
    for srv, count in sorted(dropped_by_server.items()):
        logger.info("Unattended run filtered %d MCP tool(s) from server %r", count, srv)
    return kept


def unregister_tools(registry: Any, names: list[str]) -> int:
    """Remove previously registered MCP tool names. Returns how many were
    actually present — a caller logging this catches double-removal bugs."""
    return sum(1 for name in names if registry.unregister(name))


def _register(registry: Any, runtime: McpRuntime, tool_infos: list) -> list[str]:
    reserved_names: set[str] = {t.name.lower() for t in registry.list_tools()}
    names: list[str] = []
    for tool_info in tool_infos:
        safe_name = build_safe_tool_name(
            tool_info.safe_server_name,
            tool_info.tool_name,
            reserved_names,
        )
        adapter = McpToolAdapter(runtime, tool_info, safe_name)
        registry.register(adapter)
        tool_info.registered_as = safe_name
        logger.info("Registered MCP tool: %s", adapter.name)
        names.append(safe_name)
        # Bookkeeping for the REST lifecycle: which registry names belong
        # to which server. Lives on the runtime because the runtime is the
        # long-lived object the routes hold.
        registered = getattr(runtime, "registered_tool_names", None)
        if registered is None:
            registered = {}
            try:
                runtime.registered_tool_names = registered  # type: ignore[attr-defined]
            except Exception:
                registered = None
        if registered is not None:
            registered.setdefault(tool_info.server_name, []).append(safe_name)
    return names
