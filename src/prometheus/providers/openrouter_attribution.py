"""App attribution for requests to OpenRouter (https://openrouter.ai/docs/app-attribution)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit


def openrouter_attribution(url: str) -> dict[str, str]:
    """OAra Prometheus's public identity, only when *url* is an OpenRouter endpoint."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except (ValueError, TypeError, AttributeError):
        return {}
    if parts.scheme not in ("http", "https"):
        return {}
    if host != "openrouter.ai" and not host.endswith(".openrouter.ai"):
        return {}
    return {
        "HTTP-Referer": "https://github.com/OAraLabs/Prometheus",
        "X-OpenRouter-Title": "OAra Prometheus",
        "X-OpenRouter-Categories": "cli-agent,personal-agent",
    }


def with_openrouter_attribution(url: str, headers: Mapping[str, str]) -> dict[str, str]:
    attribution = openrouter_attribution(url)
    if not attribution:
        return headers if isinstance(headers, dict) else dict(headers)
    return {**headers, **attribution}


def openrouter_attribution_kwargs(url: str) -> dict[str, Any]:
    """Extra request arguments for calls that otherwise send no headers of their own."""
    attribution = openrouter_attribution(url)
    return {"headers": attribution} if attribution else {}
