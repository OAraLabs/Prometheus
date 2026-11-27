"""The off-by-default gate for the ACP agent gateway (experimental).

One reader for ``acp.agent.enabled``, so every wiring point asks the same
question and the default is false in exactly one place. With it false the
bridge never constructs a gateway, the ``/acp`` path does not exist on the
listener, and nothing imports the ACP core's heavy modules.

``acp.enabled`` (acp/gate.py) gates the shared core; this gate is the AGENT
surface's own switch and requires literal true as well — an experimental
endpoint never enables itself through a truthy string.

Source: novel code for Prometheus, 2026-11-27.
"""

from __future__ import annotations

from typing import Any, Mapping


def acp_agent_enabled(config: Mapping[str, Any] | None) -> bool:
    """Whether the ACP agent gateway is on. Absent config, absent section,
    or a non-true value all mean OFF."""
    section = (config or {}).get("acp")
    if not isinstance(section, Mapping):
        return False
    agent = section.get("agent")
    if not isinstance(agent, Mapping):
        return False
    return agent.get("enabled", False) is True