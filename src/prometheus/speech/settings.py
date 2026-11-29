"""The voice box's runtime settings, read and changed through the daemon (docs/design/speech-route.md, section 11).

The owner's apps (Beacon desktop's Voice panel) show and change six settings: the speech-to-text model, the
text-to-speech engine, the voice, the speed, the silence threshold and the silence gate. The daemon owns the voice box, so they go
through it: ``GET /api/speech/settings`` reads the box's ``GET /v1/settings`` (and ``GET /v1/voices`` for the choices),
``PUT /api/speech/settings`` writes its ``PUT /v1/settings``. Nothing is kept here: the box holds its settings, and the
next read shows what it holds. A preview is ``POST /api/speech/speak``, which speaks with what the box holds.

**Which box.** The one the speech route speaks with: the text-to-speech half's (``tts.url``, or an approved piece),
else the speech-to-text half's. Its key, model and timeout are reused; nothing is configured separately.

**Loopback by default** (docs/design/extension-hooks.md, invariant 2): a box whose address is not this computer's own
is refused (403 ``remote_box``) unless ``speech.settings.allow_remote: true`` is set in prometheus.yaml. Changing a
box's settings is a control act; a box on another machine is opted in on purpose.

**Read and control apart.** :meth:`VoiceSettings.read` only reads. :meth:`VoiceSettings.write` is the one write, and it
checks everything it is sent before anything reaches the box (see :func:`validate`).

**Field names** are the Voice panel's (``current`` and ``options``); the box's own names never cross. The silence
threshold is the box's voice-activity threshold (Silero's speech probability, 0.1 to 0.9), which decides where speech
ends and silence begins in hands-free listening. The silence gate (``silence_gate_rms``) is a different knob: the
box's level gate in front of speech-to-text (RMS of 32768 full scale, 0 to 1000; 0 turns it off). A clip quieter than
it is treated as silence and not transcribed.

**The speech-to-text model** is fixed by the box: its whisper server runs the model it was started with. It is shown,
with itself as the only choice; a change to it is refused (409 ``stt_model_fixed``) without reaching the box.

**A voice pinned in prometheus.yaml** (``tts.voice``) is sent with every phrase the speech route speaks, so it wins over
the box's own voice. It is shown as the current voice, and a change is refused (409 ``voice_pinned``) rather than taken
by the box and never heard.

Never in an answer: the box's address, its key, the variable that holds it, or the box's own words (they can name its
servers' addresses). Every value from the box is checked for type, length and characters before it is passed on.

Source: novel code for Prometheus, 2026-11-29.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx

from prometheus.infra.voice_remote import RemoteVoice, probe_urls
from prometheus.speech import voice as voice_mod
from prometheus.speech.voice import SENTENCES, Voice, VoiceUnavailable

logger = logging.getLogger(__name__)

VERSION = 1
FIELDS = ("stt_model", "tts_engine", "voice", "speed", "silence_threshold", "silence_gate_rms")
#: The box's name for each field the box changes.
_BOX_FIELD = {"tts_engine": "engine", "voice": "voice", "speed": "speed", "silence_threshold": "vad_sensitivity",
              "silence_gate_rms": "silence_gate_rms"}
#: Used when the box does not report its own range; the same as the box's.
SPEED_RANGE = (0.5, 2.0)
SILENCE_RANGE = (0.1, 0.9)
GATE_RANGE = (0.0, 1000.0)
#: The most a PUT body may be. Six short fields fit in a few hundred bytes.
BODY_CAP = 4096
#: The most one answer from the box may be, and the most voices passed on.
MAX_ANSWER_BYTES = 256 * 1024
MAX_VOICES = 500
#: The most one request to the box may take (its settings read probes each engine live, up to 3 s each).
TIMEOUT_SECONDS = 15.0
#: A name the box may give (a model, an engine, a voice) and a name the app may send: letters, digits and ``_.:-``.
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
#: The box's refusal codes this passes on (its own words are never passed on).
_BOX_REFUSALS = {
    "unknown_voice": (400, "that voice is not in the voice box's voice pack"),
    "unsupported_engine": (400, "the voice box has no such text-to-speech engine"),
    "bad_speed": (400, "the voice box refused that speed"),
    "bad_vad_sensitivity": (400, "the voice box refused that silence threshold"),
    "bad_silence_gate_rms": (400, "the voice box refused that silence gate"),
    "invalid_request": (400, "the voice box refused the change"),
    "engine_not_running": (409, "that engine's server is not running on the voice box; start it before switching"),
    "model_change": (409, "the voice box runs one speech-to-text model; change it where the box is deployed"),
}


class SettingsRefused(Exception):
    """A request this will not pass on, or the box refused: HTTP *status*, stable *code*, English *detail*."""

    def __init__(self, status: int, code: str, detail: str) -> None:
        super().__init__(detail)
        self.status, self.code, self.detail = status, code, detail

    def body(self) -> dict[str, str]:
        return {"error": self.code, "detail": self.detail}


class _TooLarge(Exception):
    pass


def _name(value: Any) -> str | None:
    return value if isinstance(value, str) and _NAME.fullmatch(value) else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _section(box: dict[str, Any], key: str) -> dict[str, Any]:
    value = box.get(key)
    return value if isinstance(value, dict) else {}


def _range(raw: Any, default: tuple[float, float]) -> dict[str, float]:
    """The box's ``[min, max]``, or *default* when it sent nothing usable."""
    if isinstance(raw, list) and len(raw) == 2:
        lo, hi = _number(raw[0]), _number(raw[1])
        if lo is not None and hi is not None and lo <= hi:
            return {"min": lo, "max": hi}
    return {"min": default[0], "max": default[1]}


def validate(body: Any) -> dict[str, str | float]:
    """The change *body* asks for, checked for shape, type and range. Raises :class:`SettingsRefused`."""
    if not isinstance(body, dict):
        raise SettingsRefused(400, "invalid_body", "send a JSON object")
    if not body:
        raise SettingsRefused(400, "invalid_body", f"send at least one of: {', '.join(FIELDS)}")
    unknown = sorted(str(k)[:40] for k in body if k not in FIELDS)
    if unknown:
        raise SettingsRefused(400, "unknown_field", f"unknown field(s): {', '.join(unknown)}; "
                                                    f"the fields are {', '.join(FIELDS)}")
    out: dict[str, str | float] = {}
    for field in ("stt_model", "tts_engine", "voice"):
        if field in body:
            name = _name(body[field])
            if name is None:
                raise SettingsRefused(400, f"bad_{field}",
                                      f"{field} is a name of 1 to 64 letters, digits and '_.:-'")
            out[field] = name
    for field, (lo, hi) in (("speed", SPEED_RANGE), ("silence_threshold", SILENCE_RANGE),
                            ("silence_gate_rms", GATE_RANGE)):
        if field in body:
            value = _number(body[field])
            if value is None or not lo <= value <= hi:
                raise SettingsRefused(400, f"bad_{field}", f"{field} is a number from {lo:g} to {hi:g}")
            out[field] = value
    return out


def parse_body(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        raise SettingsRefused(400, "invalid_body", "send a JSON object") from None


class VoiceSettings:
    """The settings pass-through. *config* returns the loaded prometheus.yaml; *voice* is the speech route's box."""

    def __init__(self, config: Callable[[], Mapping[str, Any]], voice: Voice) -> None:
        self._config = config
        self._voice = voice
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------ the box
    def _box(self) -> tuple[RemoteVoice, str]:
        """The box's settings and its ``/v1`` base. :class:`VoiceUnavailable` / :class:`SettingsRefused` if none."""
        settings = self._voice.settings("tts") or self._voice.settings("stt")
        if settings is None:
            raise VoiceUnavailable("not_configured")
        if settings.preset and settings.preset != "oara_voice":
            # A backend saved from an app that is not the OAra voice box (speech/backends.py) has no settings API.
            raise SettingsRefused(501, "settings_not_supported", "the voice backend in use has no settings API")
        if not self._allow_remote():
            host = urlsplit(settings.url).hostname or ""
            from prometheus.web.loopback import is_loopback_address

            if not is_loopback_address(host):
                raise SettingsRefused(403, "remote_box",
                                      "the voice box is not on this computer; set speech.settings.allow_remote "
                                      "in prometheus.yaml to change its settings from here")
        _health, models = probe_urls(settings)
        return settings, models[: -len("/models")]

    def _allow_remote(self) -> bool:
        speech = self._config().get("speech")
        block = speech.get("settings") if isinstance(speech, Mapping) else None
        return isinstance(block, Mapping) and block.get("allow_remote") is True

    def _pinned_voice(self) -> str:
        block = self._config().get("tts")
        voice = block.get("voice") if isinstance(block, Mapping) else None
        return str(voice or "").strip()

    async def _call(self, settings: RemoteVoice, method: str, url: str,
                    body: dict[str, Any] | None = None) -> tuple[int, Any]:
        """(status, parsed JSON or None). :class:`VoiceUnavailable` when the box cannot be reached or used."""
        where = f"voice box at {voice_mod._printable(settings.shown_url())}"
        try:
            headers = voice_mod._headers(settings)
        except UnicodeError:
            logger.error("%s: the key has characters a header cannot carry", where)
            raise VoiceUnavailable("refused") from None
        timeout = min(max(settings.timeout_seconds, 1.0), TIMEOUT_SECONDS)
        try:
            async with asyncio.timeout(timeout):
                async with voice_mod._client(settings.timeout(timeout)) as client:
                    async with client.stream(method, url, headers=headers, json=body) as resp:
                        if voice_mod._encoded(resp):
                            raise _TooLarge
                        raw = bytearray()
                        async for chunk in resp.aiter_bytes():
                            raw.extend(chunk)
                            if len(raw) > MAX_ANSWER_BYTES:
                                raise _TooLarge
                        status = resp.status_code
        except TimeoutError:
            logger.warning("%s: no answer to the settings %s within %g s", where, method, timeout)
            raise VoiceUnavailable("unreachable") from None
        except _TooLarge:
            logger.warning("%s: the settings answer was compressed or over %d bytes", where, MAX_ANSWER_BYTES)
            raise VoiceUnavailable("failed") from None
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeError) as exc:
            logger.warning("%s: the settings %s failed (%s)", where, method, type(exc).__name__)
            raise VoiceUnavailable("unreachable") from None
        try:
            parsed = json.loads(raw) if raw else None
        except (ValueError, RecursionError):
            parsed = None
        if status in (401, 403):
            logger.error("%s refused the settings %s (HTTP %d); check %s", where, method, status,
                         settings.key_hint())
            raise VoiceUnavailable("refused")
        if status == 404 or status == 405:
            raise SettingsRefused(501, "settings_not_supported", "this voice box has no settings API")
        if status >= 500:
            logger.warning("%s: the settings %s answered HTTP %d", where, method, status)
            raise VoiceUnavailable("unreachable")
        return status, parsed

    # ------------------------------------------------------------ read
    async def read(self) -> dict[str, Any]:
        """What the box holds and what it offers, in the Voice panel's names."""
        settings, base = self._box()
        status, box = await self._call(settings, "GET", base + "/settings")
        if status != 200 or not isinstance(box, dict):
            logger.warning("voice box: the settings read answered HTTP %d without a settings record", status)
            raise VoiceUnavailable("failed")
        voices: list[str] = []
        try:
            v_status, v_body = await self._call(settings, "GET", base + "/voices")
        except (VoiceUnavailable, SettingsRefused):
            v_status, v_body = 0, None  # the choices are optional; the panel shows the current voice alone
        if v_status == 200 and isinstance(v_body, dict) and isinstance(v_body.get("voices"), list):
            voices = [n for raw in v_body["voices"][:MAX_VOICES] if (n := _name(raw)) is not None]
        return self._view(box, voices)

    def _view(self, box: dict[str, Any], voices: list[str]) -> dict[str, Any]:
        stt, tts, vad, ranges = (_section(box, k) for k in ("stt", "tts", "vad", "ranges"))
        model = _name(stt.get("model"))
        engine = _name(tts.get("engine"))
        engines: list[str] = []
        for row in tts.get("engines", []) if isinstance(tts.get("engines"), list) else []:
            if isinstance(row, dict) and (row.get("available") is True or row.get("active") is True):
                name = _name(row.get("id"))
                if name is not None and name not in engines:
                    engines.append(name)
        if engine is not None and engine not in engines:
            engines.insert(0, engine)
        pinned = _name(self._pinned_voice())
        voice = pinned or _name(tts.get("voice"))
        fixed = ["stt_model"] + (["voice"] if pinned else [])
        return {
            "version": VERSION,
            "current": {
                "stt_model": model,
                "tts_engine": engine,
                "voice": voice,
                "speed": _number(tts.get("speed")),
                "silence_threshold": _number(vad.get("sensitivity")),
                "silence_gate_rms": _number(stt.get("silence_gate_rms")),
            },
            "options": {
                "stt_models": [model] if model else [],
                "tts_engines": engines,
                "voices": [pinned] if pinned else voices,
                "speed": _range(ranges.get("speed"), SPEED_RANGE),
                "silence_threshold": _range(ranges.get("vad_sensitivity"), SILENCE_RANGE),
                "silence_gate_rms": _range(ranges.get("silence_gate_rms"), GATE_RANGE),
            },
            "fixed": fixed,
        }

    # ------------------------------------------------------------ write
    async def write(self, change: dict[str, str | float], *, caller: str) -> dict[str, Any]:
        """Apply *change* (already :func:`validate`-d) on the box and answer with the settings it then holds."""
        async with self._lock:  # one change at a time: the read below must see the box this write starts from
            settings, base = self._box()
            current = (await self.read())["current"]
            if "stt_model" in change and change["stt_model"] != current["stt_model"]:
                raise SettingsRefused(409, "stt_model_fixed", _BOX_REFUSALS["model_change"][1])
            if "voice" in change and self._pinned_voice() and change["voice"] != current["voice"]:
                raise SettingsRefused(409, "voice_pinned",
                                      "tts.voice in prometheus.yaml picks the voice the daemon speaks with; "
                                      "clear it there to choose the voice here")
            box_change = {_BOX_FIELD[k]: v for k, v in change.items() if k in _BOX_FIELD and v != current[k]}
            warned = False
            if box_change:
                status, answer = await self._call(settings, "PUT", base + "/settings", box_change)
                if status != 200:
                    code = answer.get("error") if isinstance(answer, dict) else None
                    if isinstance(code, str) and code in _BOX_REFUSALS:
                        http, detail = _BOX_REFUSALS[code]
                        raise SettingsRefused(http, "stt_model_fixed" if code == "model_change" else code, detail)
                    logger.warning("voice box: the settings change answered HTTP %d", status)
                    raise SettingsRefused(502, "settings_refused", "the voice box did not take the change")
                warned = isinstance(answer, dict) and bool(answer.get("warnings"))
                changed = sorted(k for k in change if _BOX_FIELD.get(k) in box_change)
                logger.info("speech settings changed by %s: %s", voice_mod._printable(caller),
                            ", ".join(f"{k}={change[k]}" for k in changed))
            view = await self.read()
        view["changed"] = sorted(k for k in change if _BOX_FIELD.get(k) in box_change)
        if warned:
            view["warnings"] = ["part of the voice box did not confirm the change; read the settings again, "
                                "or restart the voice box if it does not show"]
        return view


def unavailable_body(exc: VoiceUnavailable) -> dict[str, str]:
    return {"error": "speech_unavailable", "voice": exc.reason, "message": SENTENCES[exc.reason]}
