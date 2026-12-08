"""SDK-free unattended MCP tool filtering (fail closed).

This module deliberately imports ONLY the Python standard library (plus
``prometheus.mcp.names``, which is pure stdlib) so callers on base installs
without the optional ``mcp`` extra can always enforce ``unattended_safe_tools``
on bot and scheduled runs without pulling in ``prometheus.mcp.runtime`` or the
third-party ``mcp`` SDK.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from prometheus.mcp.names import TOOL_NAME_SEPARATOR

logger = logging.getLogger(__name__)

_MCP_NAME_PREFIX = f"mcp{TOOL_NAME_SEPARATOR}"


def _extract_mcp_identity(tool: Any) -> tuple[str, str] | None:
    """Return ``(server_name, raw_tool_name)`` if *tool* is an MCP tool, else ``None``.

    Identifies MCP tools without importing ``McpToolAdapter`` or ``McpRuntime``:

    1. Duck-typed adapter shape: ``tool._tool_info`` carrying non-empty string
       ``server_name`` and ``tool_name`` (exact ``McpToolAdapter`` shape).
    2. Explicit MCP attributes: ``tool.server_name`` (non-empty ``str``) paired
       with ``mcp_tool_name`` / ``raw_tool_name`` / ``tool_name`` or the suffix
       of ``mcp__<server>__<tool>``.
    3. Canonical registry name prefix ``mcp__<server>__<tool>`` (fail closed
       even when a wrapper strips ``_tool_info``).
    """
    info = getattr(tool, "_tool_info", None)
    if info is not None:
        srv = getattr(info, "server_name", None)
        raw = getattr(info, "tool_name", None)
        if isinstance(srv, str) and srv and isinstance(raw, str) and raw:
            return srv, raw

    name = getattr(tool, "name", None)
    srv_attr = getattr(tool, "server_name", None)
    if isinstance(srv_attr, str) and srv_attr:
        for attr in ("mcp_tool_name", "raw_tool_name", "tool_name"):
            raw_val = getattr(tool, attr, None)
            if isinstance(raw_val, str) and raw_val:
                return srv_attr, raw_val
        if isinstance(name, str) and name.startswith(_MCP_NAME_PREFIX):
            parts = name.split(TOOL_NAME_SEPARATOR, 2)
            if len(parts) == 3 and parts[2]:
                return srv_attr, parts[2]
        return srv_attr, str(name or "")

    if isinstance(name, str) and name.startswith(_MCP_NAME_PREFIX):
        parts = name.split(TOOL_NAME_SEPARATOR, 2)
        if len(parts) == 3 and parts[1] and parts[2]:
            return parts[1], parts[2]
        return "", name

    return None


def filter_unattended_mcp_tools(
    tools: Sequence[Any],
    server_configs: Mapping[str, Mapping[str, Any]],
    *,
    unattended: bool,
) -> list[Any]:
    """Filter MCP tools for scheduled/unattended runs (fail closed).

    When ``unattended`` is False, returns ``list(tools)`` unchanged. When True,
    non-MCP tools stay untouched, and each MCP tool is kept ONLY if its raw
    ``tool_name`` is explicitly listed in its server's ``unattended_safe_tools``
    list. Servers without the key expose zero tools in unattended runs.
    """
    if not unattended:
        return list(tools)
    kept: list[Any] = []
    dropped_by_server: dict[str, int] = {}
    for tool in tools:
        ident = _extract_mcp_identity(tool)
        if ident is None:
            kept.append(tool)
            continue
        srv, raw_name = ident
        cfg = server_configs.get(srv) if isinstance(server_configs, Mapping) else None
        safe = cfg.get("unattended_safe_tools") if isinstance(cfg, Mapping) else None
        if isinstance(safe, list) and raw_name in safe:
            kept.append(tool)
        else:
            dropped_by_server[srv] = dropped_by_server.get(srv, 0) + 1
    for srv, count in sorted(dropped_by_server.items()):
        logger.info("Unattended run filtered %d MCP tool(s) from server %r", count, srv)
    return kept


__all__ = ["filter_unattended_mcp_tools"]
