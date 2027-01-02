"""Identifying User-Agent for outbound requests to model and media providers."""

from __future__ import annotations

from collections.abc import Mapping


def user_agent() -> str:
    from prometheus import __version__

    return f"OAra-Prometheus/{__version__} (+https://oara.ai)"


def with_user_agent(headers: Mapping[str, str] | None = None) -> dict[str, str]:
    """Copy *headers*, adding OAra Prometheus's User-Agent unless one is explicitly set."""
    result = dict(headers) if headers is not None else {}
    if not any(str(name).lower() == "user-agent" for name in result):
        result["User-Agent"] = user_agent()
    return result
