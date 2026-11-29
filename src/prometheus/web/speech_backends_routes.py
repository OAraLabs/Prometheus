"""The voice backends routes: where speech-to-text and text-to-speech go, set by the owner (speech/backends.py).

* ``GET /api/speech/backends``: per half, its source and its backends in fallback order, each with its preset,
  address, model, voice, opt-in, ``key_set``, health and ``active``. Never a key or the variable that holds it.
* ``PUT /api/speech/backends``: ``{"half", "backends": [...]}``, the whole list for one half. Answers with the same
  view plus ``changed``. Takes effect at once.
* ``POST /api/speech/backends/{backend_id}/test``: one real request to that backend, with its key.

**Who may call:** the owner only. All three are in ``route_access.OPERATOR_ONLY``, so a chat-only device gets
``403 operator_only`` before these run: the backends and their keys are the same for every device.

Read and control are apart (docs/design/extension-hooks.md, invariant 3): ``GET`` reads and checks nothing; ``PUT``
and the test are the only routes that write or call a backend.

Source: novel code for Prometheus, 2026-11-29.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from prometheus.speech import backend_changes, backends
from prometheus.speech.backends import BackendRefused
from prometheus.speech.voice import SENTENCES, VoiceUnavailable, silence_wav

logger = logging.getLogger(__name__)

_NO_STORE = {"Cache-Control": "no-store"}
#: The most one test may take.
TEST_SECONDS = 15.0
TEST_PHRASE = "Testing."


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


def _refused(exc: BackendRefused) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content=exc.body(), headers=_NO_STORE)


def register_speech_backends_routes(app: Any) -> None:
    """Register the three routes on *app*, beside the speech routes (whose config and voice box they use)."""
    speech = app.state.speech
    lock = asyncio.Lock()
    testing: set[str] = set()

    def _view() -> dict[str, Any]:
        return backend_changes.view(speech.config, speech.voice)

    @app.get("/api/speech/backends")
    async def speech_backends() -> JSONResponse:
        return JSONResponse(_view(), headers=_NO_STORE)

    @app.put("/api/speech/backends")
    async def speech_backends_change(request: Request) -> JSONResponse:
        raw = await _read_capped(request, backends.BODY_CAP)
        if raw is None:
            return JSONResponse(status_code=413, content={"error": "too_large",
                                                          "detail": f"at most {backends.BODY_CAP} bytes"},
                                headers=_NO_STORE)
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            return _refused(BackendRefused(400, "invalid_body", "send a JSON object"))
        path = getattr(request.app.state, "config_path", None)
        async with lock:  # one change at a time: each plans against the file the last one wrote
            try:
                change = await asyncio.to_thread(backend_changes.plan, body, path)
                await asyncio.to_thread(backend_changes.apply, change)
            except BackendRefused as exc:
                return _refused(exc)
            section = speech.config.get("speech")
            if not isinstance(section, dict):
                section = {}
                speech.config["speech"] = section
            section["backends"] = change.stored
        if change.notes:
            logger.info("speech backends (%s) changed by %s: %s", change.kind, _caller(request),
                        "; ".join(change.notes))
        return JSONResponse({**_view(), "changed": change.changed}, headers=_NO_STORE)

    @app.post("/api/speech/backends/{backend_id}/test")
    async def speech_backend_test(backend_id: str, half: str | None = None) -> JSONResponse:
        # A saved id names its half; the read-only rows (config, piece) are in both, so they take ?half=stt|tts.
        kind = next((k for k in backends.KINDS if backend_id.startswith(k)), None) if half is None else half
        if kind not in backends.KINDS:
            return _refused(BackendRefused(400, "bad_half", 'send ?half=stt or ?half=tts to test that row'))
        found = {s.backend_id: s for s in speech.voice.candidates(kind)}
        settings = found.get(backend_id)
        if settings is None:
            saved = {s.id: s for s in backends.load(speech.config)[kind]}
            if backend_id in saved:  # saved, but the address rules refuse it as it stands
                return _refused(BackendRefused(403, "remote_backend", "that backend may not be used as saved; "
                                                                      "change it with PUT /api/speech/backends"))
            return _refused(BackendRefused(404, "unknown_backend", "no backend has that id; read GET "
                                                                   "/api/speech/backends"))
        if backend_id in testing:
            return _refused(BackendRefused(429, "test_running", "a test of that backend is already running"))
        testing.add(backend_id)
        started = time.monotonic()
        try:
            async with asyncio.timeout(TEST_SECONDS):
                if settings.kind == "stt":
                    await speech.voice.transcribe(silence_wav(), "audio/wav", None, settings)
                else:
                    await speech.voice.synthesize(TEST_PHRASE, settings)
            state = "ok"
        except VoiceUnavailable as exc:
            state = exc.reason
        except TimeoutError:
            state = "unreachable"
        finally:
            testing.discard(backend_id)
        answer: dict[str, Any] = {"id": backend_id, "ok": state == "ok", "state": state,
                                  "ms": int((time.monotonic() - started) * 1000)}
        if state != "ok":
            answer["message"] = SENTENCES.get(state, SENTENCES["failed"])
        return JSONResponse(answer, headers=_NO_STORE)
