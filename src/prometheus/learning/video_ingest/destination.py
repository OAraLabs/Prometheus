"""Where video-ingest keyframes go: this machine's network, or a hosted model.

A keyframe is a picture of the owner's screen. ``learning.video_ingest`` therefore defaults to a LOCAL vision model
(the template's ``llama_cpp`` on localhost), and when the owner points it at a hosted one that is announced, never
absorbed (PROMETHEUS.md, the loud-failure law): a boot WARNING, a doctor row, and the route / CLI naming the
destination.

A destination is HOSTED when the provider is a cloud API (``ProviderRegistry.is_cloud``; a ``base_url`` on one
does not change that, because a loopback address in front of a cloud provider is a proxy to it), or when the address
the provider is built with (its ``base_url``, its address variable, else its default) is not on this machine or its
own network (``is_home_address``, ``providers/locality.py``). Anything else is local.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

#: The local vision model the shipped template names. Used when ``enabled: true`` and no ``vision_model`` is given.
DEFAULT_VISION_MODEL: dict[str, Any] = {
    "provider": "llama_cpp",
    "base_url": "http://localhost:8080",
    "model": "gemma-4",
}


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


def frames_destination(
    vision_model_cfg: dict[str, Any] | None, *, read_variable: Callable[[str], str] | None = None,
) -> FramesDestination:
    """Where this vision model's frames go. *read_variable*: ``registry.resolve_model_base_url``."""
    cfg = vision_model_cfg or {}
    model = str(cfg.get("model") or "")
    if not model:
        return FramesDestination("unset", "", "", "", "no vision model configured")
    provider = str(cfg.get("provider") or "llama_cpp").strip().lower()

    from prometheus.providers.locality import host_of, is_home_address
    from prometheus.providers.registry import ProviderRegistry, resolve_model_base_url

    # Named as configured: an address set in the environment is judged below, not printed, because it can identify
    # an account (``registry._resolve_base_url``).
    base_url = cfg.get("base_url")
    host = host_of(str(base_url)) if base_url else ""
    if ProviderRegistry.is_cloud(provider):
        return FramesDestination("hosted", provider, model, host, "a cloud provider: every keyframe is uploaded to it")
    address = resolve_model_base_url({**cfg, "provider": provider}, read_variable=read_variable)
    if is_home_address(address):
        return FramesDestination("local", provider, model, host, "this machine or its own network")
    if not address:
        return FramesDestination("hosted", provider, model, host,
                                 "no address is set for it, so it counts as outside this machine's network")
    where = "" if base_url else ", at the address set in the environment"
    return FramesDestination("hosted", provider, model, host,
                             f"a server outside this machine's network{where}: every keyframe is sent to it")


def hosted_warning(
    config: dict[str, Any] | None, *, read_variable: Callable[[str], str] | None = None,
) -> str | None:
    """The warning text when video ingestion is enabled and would send frames to a hosted model, else None."""
    if not video_ingest_enabled(config):
        return None
    dest = frames_destination(resolve_vision_model(config), read_variable=read_variable)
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
