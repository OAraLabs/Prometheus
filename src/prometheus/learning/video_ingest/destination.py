"""Where video-ingest keyframes go: this machine's network, or a hosted model.

A keyframe is a picture of the owner's screen. ``learning.video_ingest`` therefore defaults to a LOCAL vision model
(the template's ``llama_cpp`` on localhost), and when the owner points it at a hosted one that is announced, never
absorbed (PROMETHEUS.md, the loud-failure law): a boot WARNING, a doctor row, and the route / CLI naming the
destination.

A destination is HOSTED when the provider is a cloud API (``ProviderRegistry.is_cloud``; a ``base_url`` on one
does not change that, because a loopback address in front of a cloud provider is a proxy to it), or when a local-kind
provider is given a ``base_url`` whose host is not on this machine or its own network (loopback, private and
tailnet addresses, ``*.local``, ``*.ts.net``, a bare hostname). Anything else is local.
"""

from __future__ import annotations

import ipaddress
import logging
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

#: The local vision model the shipped template names. Used when ``enabled: true`` and no ``vision_model`` is given.
DEFAULT_VISION_MODEL: dict[str, Any] = {
    "provider": "llama_cpp",
    "base_url": "http://localhost:8080",
    "model": "gemma-4",
}

_CGNAT = ipaddress.ip_network("100.64.0.0/10")  # Tailscale's range


@dataclass(frozen=True)
class FramesDestination:
    """Where frames would go: ``kind`` is ``local``, ``hosted`` or ``unset`` (no vision model resolved)."""

    kind: str
    provider: str
    model: str
    host: str
    reason: str

    @property
    def hosted(self) -> bool:
        return self.kind == "hosted"

    def describe(self) -> str:
        where = f"{self.provider}/{self.model}" + (f" at {self.host}" if self.host else "")
        return f"{where} ({self.reason})"


def _host_is_own_network(host: str) -> bool:
    host = host.strip("[]").lower().rstrip(".")
    if not host or host in ("localhost", "0.0.0.0"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host or host.endswith((".local", ".ts.net", ".lan", ".internal"))
    return ip.is_loopback or ip.is_private or ip.is_link_local or (ip.version == 4 and ip in _CGNAT)


def video_ingest_enabled(config: dict[str, Any] | None) -> bool:
    """``learning.video_ingest.enabled`` (default off)."""
    vi_cfg = ((config or {}).get("learning", {}) or {}).get("video_ingest", {}) or {}
    return bool(vi_cfg.get("enabled", False))


def resolve_vision_model(config: dict[str, Any] | None) -> dict[str, Any]:
    """The vision-model config to use: the owner's block, or the local default when the block names no model."""
    vi_cfg = ((config or {}).get("learning", {}) or {}).get("video_ingest", {}) or {}
    given = dict(vi_cfg.get("vision_model") or {})
    if given.get("model"):
        return given
    return dict(DEFAULT_VISION_MODEL)


def frames_destination(vision_model_cfg: dict[str, Any] | None) -> FramesDestination:
    cfg = vision_model_cfg or {}
    model = str(cfg.get("model") or "")
    if not model:
        return FramesDestination("unset", "", "", "", "no vision model configured")
    provider = str(cfg.get("provider") or "llama_cpp").strip().lower()
    base_url = str(cfg.get("base_url") or "")
    host = (urlsplit(base_url).hostname or "") if base_url else ""

    from prometheus.providers.registry import ProviderRegistry

    if ProviderRegistry.is_cloud(provider):
        return FramesDestination("hosted", provider, model, host, "a cloud provider: every keyframe is uploaded to it")
    if host and not _host_is_own_network(host):
        return FramesDestination("hosted", provider, model, host,
                                 "a server outside this machine's network: every keyframe is sent to it")
    return FramesDestination("local", provider, model, host, "this machine or its own network")


def hosted_warning(config: dict[str, Any] | None) -> str | None:
    """The warning text when video ingestion is enabled and would send frames to a hosted model, else None."""
    if not video_ingest_enabled(config):
        return None
    dest = frames_destination(resolve_vision_model(config))
    if not dest.hosted:
        return None
    return (
        f"learning.video_ingest is ON and its vision model is HOSTED: {dest.describe()}. Keyframes are pictures of "
        "the recorded screen. To keep them on this machine, point learning.video_ingest.vision_model at a local "
        "server (the template uses llama_cpp at http://localhost:8080) or turn video_ingest off."
    )


def warn_if_hosted(config: dict[str, Any] | None) -> bool:
    """Log the boot WARNING for a hosted vision model; True when it fired."""
    text = hosted_warning(config)
    if text is None:
        return False
    log.warning(text)
    return True
