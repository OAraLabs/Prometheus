"""The voice settings routes: the voice box's runtime settings, read and changed by the owner (speech/settings.py).

* ``GET /api/speech/settings``: ``{version, current: {stt_model, tts_engine, voice, speed, silence_threshold,
  silence_gate_rms}, options: {stt_models, tts_engines, voices, speed: {min, max}, silence_threshold: {min, max},
  silence_gate_rms: {min, max}}, fixed}``.
* ``PUT /api/speech/settings``: any of the six ``current`` fields; answers with the settings the box then holds,
  plus ``changed``. A preview is ``POST /api/speech/speak``.

**Audit.** Every ``PUT`` that changes something, and every refused or failed one, writes one security-audit row
(``permissions/audit.py``, tool ``speech.settings``): ALLOW with the fields and values the box took, DENY with the
refusal code and the field NAMES only (a refused value is whatever was sent, so it is not recorded). The values are
the settings themselves; no key can be among them, because no key is a field. The row names the caller (``global``
for the global token, else the device id). A ``PUT`` that changes nothing (every value already held) writes none. A
failing audit sink never fails the route.

**Who may call:** the owner only (the global token or an owner device). Both are in ``route_access.OPERATOR_ONLY``,
so a chat-only device gets ``403 operator_only`` from the bearer middleware before these run: the box's settings are
the same for every device, and a phone paired for chat must not change how the daemon speaks to everyone.

Never in an answer: the box's address, its key, or the name of the variable that holds it.

Source: novel code for Prometheus, 2026-11-29.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from prometheus.speech.settings import (
    BODY_CAP,
    FIELDS,
    SettingsRefused,
    VoiceSettings,
    parse_body,
    unavailable_body,
    validate,
)
from prometheus.speech.voice import VoiceUnavailable

logger = logging.getLogger(__name__)

_NO_STORE = {"Cache-Control": "no-store"}
#: The most field names a refused attempt's audit row lists.
_AUDIT_MAX_NAMES = 16


def _caller(request: Request) -> str:
    identity = getattr(request.state, "device_identity", None)
    return "the global token" if identity is None else f"device {identity.id}"


def _audit(request: Request, *, allowed: bool, reason: str, tool_input: dict[str, Any]) -> None:
    """One security-audit row for a settings change. An audit sink must not fail the route."""
    try:
        from prometheus.config.paths import get_data_dir
        from prometheus.permissions.audit import AuditDecision, AuditLogger

        identity = getattr(request.state, "device_identity", None)
        AuditLogger(get_data_dir()).log(
            tool_name="speech.settings",
            decision=AuditDecision.ALLOW if allowed else AuditDecision.DENY,
            trust_level=0,
            reason=reason,
            tool_input=tool_input,
            user_id=getattr(identity, "id", None) or "global-token",
        )
    except Exception:  # noqa: BLE001 - an audit sink must not fail the route
        logger.warning("speech settings: could not write the security audit row", exc_info=True)


def _field_names(raw: bytes) -> list[str]:
    """The known field names a refused body named (never its values, never an unknown name's text)."""
    try:
        body = parse_body(raw)
    except SettingsRefused:
        return []
    if not isinstance(body, dict):
        return []
    return sorted(k for k in body if k in FIELDS)[:_AUDIT_MAX_NAMES]


async def _read_capped(request: Request, cap: int) -> bytes | None:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > cap:
            return None
    return bytes(body)


def register_speech_settings_routes(app: Any) -> VoiceSettings:
    """Register the two routes on *app*, beside the speech routes (whose box they use), and return the service."""
    speech = app.state.speech
    service = VoiceSettings(lambda: speech.config, speech.voice)
    app.state.speech_settings = service

    async def _answer(call: Callable[[], Awaitable[dict[str, Any]]]) -> JSONResponse:
        try:
            return JSONResponse(await call(), headers=_NO_STORE)
        except SettingsRefused as exc:
            return JSONResponse(status_code=exc.status, content=exc.body(), headers=_NO_STORE)
        except VoiceUnavailable as exc:
            return JSONResponse(status_code=503, content=unavailable_body(exc), headers=_NO_STORE)

    @app.get("/api/speech/settings")
    async def speech_settings() -> JSONResponse:
        return await _answer(service.read)

    @app.put("/api/speech/settings")
    async def speech_settings_change(request: Request) -> JSONResponse:
        raw = await _read_capped(request, BODY_CAP)
        if raw is None:
            _audit(request, allowed=False, reason="speech settings change refused: too_large", tool_input={})
            return JSONResponse(status_code=413, content={"error": "too_large", "detail": f"at most {BODY_CAP} bytes"},
                                headers=_NO_STORE)
        change: dict[str, str | float] = {}
        try:
            change = validate(parse_body(raw))
            view = await service.write(change, caller=_caller(request))
        except SettingsRefused as exc:
            _audit(request, allowed=False, reason=f"speech settings change refused: {exc.code}",
                   tool_input={"fields": _field_names(raw)})
            return JSONResponse(status_code=exc.status, content=exc.body(), headers=_NO_STORE)
        except VoiceUnavailable as exc:
            _audit(request, allowed=False, reason=f"speech settings change failed: voice box {exc.reason}",
                   tool_input={"fields": sorted(change)})
            return JSONResponse(status_code=503, content=unavailable_body(exc), headers=_NO_STORE)
        changed = {k: change[k] for k in view.get("changed", [])}
        if changed:
            _audit(request, allowed=True, reason="speech settings changed", tool_input={"fields": changed})
        return JSONResponse(view, headers=_NO_STORE)

    return service
