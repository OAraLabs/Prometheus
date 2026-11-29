"""The voice settings routes: the voice box's runtime settings, read and changed by the owner (speech/settings.py).

* ``GET /api/speech/settings``: ``{version, current: {stt_model, tts_engine, voice, speed, silence_threshold},
  options: {stt_models, tts_engines, voices, speed: {min, max}, silence_threshold: {min, max}}, fixed}``.
* ``PUT /api/speech/settings``: any of the five ``current`` fields; answers with the settings the box then holds,
  plus ``changed``. A preview is ``POST /api/speech/speak``.

**Who may call:** the owner only (the global token or an owner device). Both are in ``route_access.OPERATOR_ONLY``,
so a chat-only device gets ``403 operator_only`` from the bearer middleware before these run: the box's settings are
the same for every device, and a phone paired for chat must not change how the daemon speaks to everyone.

Never in an answer: the box's address, its key, or the name of the variable that holds it.

Source: novel code for Prometheus, 2026-11-29.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from prometheus.speech.settings import (
    BODY_CAP,
    SettingsRefused,
    VoiceSettings,
    parse_body,
    unavailable_body,
    validate,
)
from prometheus.speech.voice import VoiceUnavailable

_NO_STORE = {"Cache-Control": "no-store"}


def _caller(request: Request) -> str:
    identity = getattr(request.state, "device_identity", None)
    return "the global token" if identity is None else f"device {identity.id}"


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
            return JSONResponse(status_code=413, content={"error": "too_large", "detail": f"at most {BODY_CAP} bytes"},
                                headers=_NO_STORE)

        async def change() -> dict[str, Any]:
            return await service.write(validate(parse_body(raw)), caller=_caller(request))

        return await _answer(change)

    return service
