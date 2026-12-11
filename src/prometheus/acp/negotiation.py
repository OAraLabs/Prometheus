"""Version negotiation — v2 only, pinned to one schema tag.

The initialize handshake (schema $defs/InitializeRequest / InitializeResponse):
the client offers its highest version; the agent answers with the highest it
supports AT OR BELOW the offer, or fails with -32022 whose ``data`` carries
``requested`` and ``supported`` (the TCK's ACP-INIT-003/205). Prometheus
supports exactly v2 today, so an offer >= 2 selects 2 (65535 included — an
in-range offer above every real version gets our highest, never an echo),
and an offer < 2 gets -32022. A v1-only peer therefore keeps today's
behavior — no ACP session exists for it, nothing in the daemon changed.

A v1-SHAPED request (``protocolVersion: 1`` with no ``info``) is judged on
its VERSION first: 1 is well-formed and unsupported (-32022), not malformed
(-32602) — ACP-INIT-202. A malformed ``protocolVersion`` (missing, non-int,
out of uint16 range) is -32602 — ACP-INIT-206. A request for a NEWER version
(> 2) is parsed leniently: what we cannot parse under our own version we
ignore (``capabilities: 42`` still gets a result — ACP-INIT-214).

Capabilities are advertised honestly: this core maps sessions and prompts; it
does not yet advertise auth, providers or any unstable (RFD-gated) surface.

Source: novel code for Prometheus, 2026-11-25.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from prometheus.acp import types
from prometheus.acp.framing import INVALID_PARAMS, UNSUPPORTED_PROTOCOL_VERSION, FrameError

#: The only protocol version this core speaks.
PROTOCOL_VERSION = 2

#: The pinned schema tag the generated types were built from. Moving to a new
#: tag (or to stable) is one PR: regenerate types, bump this, re-run the TCK.
SCHEMA_TAG = "schema-v2.0.0-beta.4"


def _unsupported(requested: int) -> FrameError:
    return FrameError(
        UNSUPPORTED_PROTOCOL_VERSION,
        f"unsupported protocol version {requested}; this agent speaks v2 only",
        data={"requested": requested, "supported": [PROTOCOL_VERSION]},
    )


def negotiate(params: dict[str, Any], *, agent_name: str, agent_version: str,
              agent_capabilities: dict[str, Any] | None = None) -> types.InitializeResponse:
    """Validate an initialize request and build the response.

    Raises FrameError(-32602) for a malformed ``protocolVersion`` and
    FrameError(-32022, data={requested, supported}) when the peer cannot
    speak v2.
    """
    if not isinstance(params, dict):
        raise FrameError(INVALID_PARAMS, "invalid initialize params: must be an object")
    version = params.get("protocolVersion")
    if isinstance(version, bool) or not isinstance(version, int) or not 0 <= version <= 65535:
        raise FrameError(INVALID_PARAMS,
                         "invalid initialize params: protocolVersion must be an integer in 0..65535")
    if version < PROTOCOL_VERSION:
        # No supported version at or below the offer: -32022 with the data
        # the spec names. Judged BEFORE full param validation so a v1-shaped
        # request (no info) is a version refusal, not a params refusal.
        raise _unsupported(version)
    if version > PROTOCOL_VERSION:
        # A newer peer: select our highest and ignore what we cannot parse
        # under it (ACP-INIT-214). Only the version is required to proceed.
        return types.InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            info=types.Implementation(name=agent_name, version=agent_version),
            capabilities=types.AgentCapabilities.model_validate(agent_capabilities or {}),
        )
    try:
        types.InitializeRequest.model_validate(params)
    except ValidationError as exc:  # params are the system boundary
        summary = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'params'}: {e['msg']}"
            for e in exc.errors()
        )
        raise FrameError(INVALID_PARAMS, f"invalid initialize params: {summary}") from exc
    return types.InitializeResponse(
        protocol_version=PROTOCOL_VERSION,
        info=types.Implementation(name=agent_name, version=agent_version),
        capabilities=types.AgentCapabilities.model_validate(agent_capabilities or {}),
    )