"""The voice box, as the speech route uses it (docs/design/speech-route.md, sections 6 and 7).

**Which box.** Per half, a list in the owner's order (``speech/backends.py``): ``stt.url`` / ``tts.url`` in
prometheus.yaml with the key in the env file; else the backends the owner saved from an app, the first that may be
used now and the rest the fallback order (:meth:`Voice.ready`); else a box the owner approved by its address. A
stream stays on the backend it started on (:meth:`Voice.bound`). An ElevenLabs backend speaks its own API (raw PCM,
wrapped as WAV here) and is checked for reachability only, without its key.

**Its own request code.** ``voice_remote``'s calls are for Prometheus's own voice surfaces: a failure there logs
"falling back to the local engine" and moves the "isn't answering" line Telegram and the ``tts`` tool send. The speech
route never falls back to the local engines (the app has a better voice of its own), so it makes its own requests and
keeps its own record of which half is down. Every failure is a :class:`VoiceUnavailable` with a reason and the
sentence for the person, and leaves one log line (WARNING when the box is unreachable or sent something unusable,
ERROR when it refused its key or rejected the request), naming the box's redacted URL and never its key.

**Health.** Checked only when asked: ``GET /health`` at the box's root, then ``GET /v1/models`` to tell a refused key
from a healthy box (the order ``oara doctor`` uses), at most :data:`CHECK_SECONDS` for the whole check, one check at a
time per half. :meth:`Voice.status` checks a half whose last check is older than :data:`CHECK_TTL`.

Only what is about the box or its key changes a half's health for everyone: ``unreachable`` and ``refused``. A call
that fails that way marks the half down at once; a good call marks it up. ``rejected`` (the box refused this request:
a phrase it will not take, audio it cannot decode, an upload too big) and ``failed`` (this answer was unusable) end
that one request and are logged, and nothing else changes: otherwise any paired device could switch a half off for
every device by sending something the box refuses. A misconfigured model or voice name therefore costs one failed
request per stream, each telling the app why, rather than a refusal that a caller's bad audio could also cause.

A check cannot see a key refused only on the audio routes, so a ``refused`` seen by a call is not cleared by a check:
it refuses new streams for :data:`CHECK_TTL` and then lets a call try. A check that began before a call answered never
overwrites the call's answer, good or bad. The record is per box, model, voice and key: changing any of them starts
afresh.

**Bounds.** A call has ``timeout_seconds`` in all (not per read), and reads at most :data:`MAX_AUDIO_BYTES` of audio or
:data:`MAX_JSON_BYTES` of a transcript; a check reads at most :data:`MAX_PROBE_BYTES` of each answer; a compressed
answer is refused, never unzipped. Proxy variables in the environment are ignored (the key goes only to the box), and
redirects are not followed. A bad URL, a bad ``timeout_seconds`` or a key a header cannot carry is a failure like any
other, never an exception out of here.

:meth:`Voice.ready` is the gate a stream passes before it starts: refused at once when nothing is configured, when a
check less than :data:`CHECK_TTL` ago failed, or when a call's ``refused`` is less than that old; a half that is down
only because a call could not reach the box is checked first, so one timeout does not refuse every stream for 30 s.

Source: novel code for Prometheus, 2026-11-13.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NoReturn
from urllib.parse import urlsplit

import httpx

from prometheus.user_agent import with_user_agent
from prometheus.infra.voice_remote import RemoteVoice, probe_urls
from prometheus.speech import backends

logger = logging.getLogger(__name__)

KINDS = ("stt", "tts")
#: How long a check's answer is kept, and how long a failure refuses a new stream.
CHECK_TTL = 30.0
#: The most one check may take, both requests together.
CHECK_SECONDS = 3.0

#: The sentence for the person, by reason. The app adds its own part ("so this phone's voice is reading the rest").
SENTENCES = {
    "not_configured": "No voice server is set up.",
    "unreachable": "The voice server isn't answering.",
    "refused": "The voice server refused its key.",
    "rejected": "The voice server rejected the request.",
    "failed": "The voice server sent an answer that could not be used.",
}

_LABEL = {"stt": "speech-to-text", "tts": "text-to-speech"}
_EXT = {"audio/ogg": "ogg", "audio/mpeg": "mp3", "audio/wav": "wav", "audio/mp4": "m4a", "audio/webm": "webm"}
# A request the box understood and refused as wrong: a configuration error, not an outage.
_REJECTED = frozenset({400, 404, 413, 415, 422})
# What a call may say about the box itself, for everyone. Anything else (rejected, failed) is about one request.
_HALF_REASONS = frozenset({"unreachable", "refused"})
#: The most a response may carry, by what is read. A broken or hostile box must not fill the daemon's memory.
MAX_AUDIO_BYTES = 16 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
MAX_PROBE_BYTES = 64 * 1024
#: The sample rate asked of ElevenLabs (``output_format=pcm_24000``): the voice box's own rate.
ELEVENLABS_RATE = 24_000


class _TooLarge(Exception):
    pass


class _Encoded(Exception):
    pass


def speech_configured(config: Mapping[str, Any] | None) -> bool:
    """Whether a voice box is set for either half: the ``speech`` capability (configured, not answering)."""
    try:
        return any(backends.candidates(kind, config or {}) for kind in KINDS)
    except (ValueError, TypeError):  # a bad timeout_seconds: no capability, and never a failed subscribe
        return False


class VoiceUnavailable(Exception):
    """The voice box cannot do this now. ``reason`` is a key of :data:`SENTENCES`; ``message`` its sentence."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        self.message = SENTENCES[reason]
        super().__init__(self.message)


@dataclass
class _Health:
    state: str = "unknown"            # ok | down | unknown
    reason: str | None = None         # why it is down
    failed_at: float | None = None    # last failure, by a call or a check
    checked_at: float | None = None   # last check
    check_ok: bool | None = None      # how the last check went
    by_call: bool = False             # the reason came from a call, not a check
    call_at: float | None = None      # when a call last changed the record
    check_started: float | None = None
    inflight: asyncio.Task[str] | None = None


def _client(timeout: httpx.Timeout) -> httpx.AsyncClient:
    # trust_env=False: a proxy variable must never carry the key off the box's loopback or mesh address.
    return httpx.AsyncClient(timeout=timeout, trust_env=False, follow_redirects=False, headers=with_user_agent())


def _printable(text: str) -> str:
    """For a log line: control characters shown as '?', so a value cannot forge another line."""
    return "".join(ch if ch.isprintable() else "?" for ch in text)


def _reason_for(status: int) -> str:
    if status in (401, 403):
        return "refused"
    if status in _REJECTED:
        return "rejected"
    return "unreachable"


def _headers(settings: RemoteVoice) -> dict[str, str]:
    """The bearer header, and no compression (a size cap must count the bytes that arrive, not what they unzip to).

    UnicodeError for a key a header cannot carry (a curly quote or a line break pasted in, say).
    """
    headers = settings.headers()
    for value in headers.values():
        value.encode("ascii")
        if any(ord(ch) < 32 or ch == "\x7f" for ch in value):
            raise UnicodeError("a control character in a header")
    headers["Accept-Encoding"] = "identity"
    return headers


def _encoded(resp: httpx.Response) -> bool:
    """True when the answer is compressed anyway: it is refused rather than unzipped past the cap."""
    return resp.headers.get("content-encoding", "identity").strip().lower() not in ("", "identity")


def _is_wav(audio: bytes) -> bool:
    return len(audio) >= 12 and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE"


class Voice:
    """The voice box for the speech route. *config* returns the loaded prometheus.yaml each time it is asked."""

    def __init__(self, config: Callable[[], Mapping[str, Any]], *, clock: Callable[[], float] = time.monotonic) -> None:
        self._config = config
        self._clock = clock
        self._health_by: dict[tuple[str, ...], _Health] = {}

    # ------------------------------------------------------------ settings
    def candidates(self, kind: str) -> list[RemoteVoice]:
        """Every backend *kind* may use, in the owner's order (speech/backends.py): the fallback order."""
        try:
            return backends.candidates(kind, self._config())
        except (ValueError, TypeError) as exc:  # a bad timeout_seconds, say: fail closed, as not configured
            logger.error("speech: the %s settings cannot be read (%s); treating it as not configured",
                         _LABEL.get(kind, kind), type(exc).__name__)
            return []

    def settings(self, kind: str) -> RemoteVoice | None:
        """The backend the next *kind* request would use, without checking: the first not known to be down."""
        found = self.candidates(kind)
        for settings in found:
            if self._may_start(self._health(settings)):
                return settings
        return found[0] if found else None

    def _may_start(self, h: _Health) -> bool:
        """What :meth:`_ready_one` would decide, without checking: so ``active`` and ``backend`` name the backend the
        next request really starts on."""
        if h.state != "down":
            return True
        now = self._clock()
        if h.by_call and h.reason == "refused":
            return h.failed_at is None or now - h.failed_at >= CHECK_TTL
        return not (h.check_ok is False and h.checked_at is not None and now - h.checked_at < CHECK_TTL)

    def position(self, kind: str, settings: RemoteVoice) -> dict[str, Any]:
        """``backend`` (its id) and ``fallback`` (it is not the first in the list), for an answer."""
        found = self.candidates(kind)
        ids = [s.backend_id for s in found]
        return {"backend": settings.backend_id or None,
                "fallback": bool(ids) and settings.backend_id != ids[0]}

    def health_of(self, settings: RemoteVoice) -> dict[str, Any]:
        """``state`` and, when down, ``reason`` of one backend, without checking."""
        h = self._health(settings)
        out: dict[str, Any] = {"state": h.state}
        if h.state == "down" and h.reason:
            out["reason"] = h.reason
        return out

    def bound(self, settings: RemoteVoice) -> _Bound:
        """A synthesizer held to *settings*: a stream stays on the backend it started on."""
        return _Bound(self, settings)

    def configured(self, kind: str) -> bool:
        return self.settings(kind) is not None

    @staticmethod
    def _key(settings: RemoteVoice) -> tuple[str, ...]:
        import hashlib

        try:
            key = hashlib.sha256(settings.api_key().encode("utf-8", "replace")).hexdigest()[:16]
        except Exception:  # noqa: BLE001 - an unreadable env file is just "no key" here
            key = ""
        return (settings.kind, settings.backend_id, settings.wire, settings.url, settings.model, settings.voice,
                settings.api_key_env, key)

    def _health(self, settings: RemoteVoice) -> _Health:
        return self._health_by.setdefault(self._key(settings), _Health())

    # -------------------------------------------------------------- health
    def state(self, kind: str) -> dict[str, Any]:
        """What ``GET /api/speech`` says about *kind*, without checking. Never the address, the key or its name."""
        settings = self.settings(kind)
        if settings is None:
            return {"configured": False}
        return {"configured": True, **self.health_of(settings), **self.position(kind, settings)}

    async def status(self) -> dict[str, dict[str, Any]]:
        """Both halves, checking (at once) any whose last check is older than :data:`CHECK_TTL`."""
        lists = {kind: self.candidates(kind) for kind in KINDS}
        current = {self._key(s) for found in lists.values() for s in found}
        for old in [k for k in self._health_by if k not in current]:
            del self._health_by[old]  # settings changed: the old record is gone

        async def walk(found: list[RemoteVoice]) -> None:
            # Down the list only as far as needed: the first that is not down is the one in use.
            for settings in found:
                h = self._health(settings)
                if h.checked_at is None or self._clock() - h.checked_at >= CHECK_TTL:
                    await self._check(settings, h)
                if h.state != "down":
                    return

        await asyncio.gather(*(walk(found) for found in lists.values()))
        return {kind: self.state(kind) for kind in KINDS}

    async def ready(self, kind: str) -> RemoteVoice:
        """The backend *kind* starts on: the first in the owner's order that may be used now (the fallback order).

        :class:`VoiceUnavailable` with the first backend's reason when none may: only ``unreachable`` and
        ``refused`` (about the backend, not the request) move down the list.
        """
        found = self.candidates(kind)
        if not found:
            raise VoiceUnavailable("not_configured")
        first: VoiceUnavailable | None = None
        for index, settings in enumerate(found):
            h = self._health(settings)
            if index < len(found) - 1 and h.state == "unknown" and h.checked_at is None:
                # Another backend follows: one never checked or called is checked first (at most CHECK_SECONDS), so
                # the very first request after a save already goes down the list past a backend that is off.
                await self._check(settings, h)
            try:
                return await self._ready_one(settings)
            except VoiceUnavailable as exc:
                first = first or exc
        assert first is not None
        raise first

    async def _ready_one(self, settings: RemoteVoice) -> RemoteVoice:
        h = self._health(settings)
        if h.state != "down":
            return settings
        now = self._clock()
        if h.by_call and h.reason == "refused":
            if h.failed_at is not None and now - h.failed_at < CHECK_TTL:
                raise VoiceUnavailable(h.reason)
            return settings  # a check cannot see it; let a call try again
        if h.check_ok is False and h.checked_at is not None and now - h.checked_at < CHECK_TTL:
            raise VoiceUnavailable(h.reason or "unreachable")
        await self._check(settings, h)
        if h.state == "down":
            raise VoiceUnavailable(h.reason or "unreachable")
        return settings

    async def _check(self, settings: RemoteVoice, h: _Health) -> None:
        """One check at a time: a caller arriving while one runs shares its answer."""
        loop = asyncio.get_running_loop()
        if h.inflight is None or h.inflight.done() or h.inflight.get_loop() is not loop:
            h.check_started = self._clock()
            h.inflight = loop.create_task(self._timed_probe(settings))
        started = h.check_started
        result = await asyncio.shield(h.inflight)
        now = self._clock()
        h.checked_at = now  # kept 30 s even when a call's newer answer wins below
        if h.call_at is not None and started is not None and h.call_at > started:
            return  # a call answered after this check began: the call is newer
        sticky = h.state == "down" and h.by_call and h.reason == "refused"
        if result == "ok":
            h.check_ok = True
            if not sticky:
                h.state, h.reason, h.by_call = "ok", None, False
            return
        h.check_ok = False
        if sticky:
            return  # what a call saw stays until a call clears it
        if h.state != "down" or h.reason != result:
            logger.warning("%s at %s: check says %s", _label(settings), _printable(settings.shown_url()), result)
        h.state, h.reason, h.failed_at, h.by_call = "down", result, now, False

    async def _timed_probe(self, settings: RemoteVoice) -> str:
        try:
            return await asyncio.wait_for(self._probe(settings), CHECK_SECONDS)
        except TimeoutError:
            return "unreachable"
        except Exception:  # noqa: BLE001 - a failed check must never leave an exception in the shared task
            logger.warning("%s at %s: the check failed", _label(settings), _printable(settings.shown_url()),
                           exc_info=True)
            return "unreachable"

    @staticmethod
    async def _get_status(client: httpx.AsyncClient, url: str, headers: dict[str, str]) -> int:
        """The status of a GET, reading at most :data:`MAX_PROBE_BYTES` of its body."""
        async with client.stream("GET", url, headers=headers) as resp:
            if _encoded(resp):
                return resp.status_code  # only the status matters; a compressed body is never unzipped
            read = 0
            async for chunk in resp.aiter_bytes():
                read += len(chunk)
                if read > MAX_PROBE_BYTES:
                    break
            return resp.status_code

    @classmethod
    async def _probe(cls, settings: RemoteVoice) -> str:
        """``ok`` / ``refused`` / ``unreachable``, in ``voice_remote.probe``'s order."""
        if settings.wire == "elevenlabs":
            return await cls._probe_reachable(settings)
        health_url, models_url = probe_urls(settings)
        try:
            headers = _headers(settings)
        except UnicodeError:
            return "refused"
        try:
            async with _client(settings.timeout(CHECK_SECONDS)) as client:
                try:
                    health = await cls._get_status(client, health_url, headers)
                except httpx.HTTPError:
                    return "unreachable"
                if health in (401, 403):
                    return "refused"
                if health >= 500:
                    return "unreachable"
                healthy = 200 <= health < 300
                try:
                    models = await cls._get_status(client, models_url, headers)
                except httpx.HTTPError:
                    return "ok" if healthy else "unreachable"
        except (httpx.InvalidURL, UnicodeError):
            return "unreachable"
        if models in (401, 403):
            return "refused"
        if healthy:
            return "ok"
        return "unreachable" if models >= 500 else "ok"

    @classmethod
    async def _probe_reachable(cls, settings: RemoteVoice) -> str:
        """A cloud backend whose every keyed route costs credits: is its host answering? No key is sent.

        A refused key is learnt only from a real call or a test, which keeps ``refused`` for :data:`CHECK_TTL`.
        """
        parts = urlsplit(settings.url)
        try:
            async with _client(settings.timeout(CHECK_SECONDS)) as client:
                status = await cls._get_status(client, f"{parts.scheme}://{parts.netloc}/",
                                               {"Accept-Encoding": "identity"})
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeError):
            return "unreachable"
        return "unreachable" if status >= 500 else "ok"

    # --------------------------------------------------------------- calls
    async def synthesize(self, text: str, settings: RemoteVoice | None = None) -> bytes:
        """The WAV for *text*, from *settings* (else the backend in use). :class:`VoiceUnavailable` on any failure."""
        settings = settings or self.settings("tts")
        if settings is None:
            raise VoiceUnavailable("not_configured")
        if settings.wire == "elevenlabs":
            return await self._synthesize_elevenlabs(settings, text)
        payload = {"model": settings.model, "input": text, "response_format": "wav"}
        if settings.voice:
            payload["voice"] = settings.voice
        audio = await self._post(settings, MAX_AUDIO_BYTES, json=payload)
        if not _is_wav(audio):
            self._failed(settings, "failed", "the answer is not WAV audio")
        self._ok(settings)
        return audio

    async def _synthesize_elevenlabs(self, settings: RemoteVoice, text: str) -> bytes:
        """ElevenLabs' 16-bit mono PCM at 24 kHz for *text*, wrapped as WAV (the speech stream carries WAV)."""
        payload = {"text": text, "model_id": settings.model}
        pcm = await self._post(settings, MAX_AUDIO_BYTES, json=payload,
                               params={"output_format": f"pcm_{ELEVENLABS_RATE}"})
        if not pcm or len(pcm) % 2:
            self._failed(settings, "failed", "the answer is not 16-bit PCM audio")
        self._ok(settings)
        return pcm_to_wav(pcm, ELEVENLABS_RATE)

    async def transcribe(self, audio: bytes, mime: str, language: str | None = None,
                         settings: RemoteVoice | None = None) -> str:
        """The transcript of *audio* (declared as *mime*), stripped, from *settings* (else the backend in use).

        :class:`VoiceUnavailable` on any failure.
        """
        settings = settings or self.settings("stt")
        if settings is None or settings.wire != "openai":
            raise VoiceUnavailable("not_configured")
        data = {"model": settings.model, "response_format": "json"}
        if language:
            data["language"] = language
        mime = mime.split(";", 1)[0].strip().lower()  # "audio/ogg; codecs=opus" is audio/ogg
        if mime not in _EXT:
            mime = "application/octet-stream"  # never a caller's string in the multipart headers
        files = {"file": (f"speech.{_EXT.get(mime, 'bin')}", audio, mime)}
        body = await self._post(settings, MAX_JSON_BYTES, data=data, files=files)
        try:
            answer = json.loads(body)
            text = answer.get("text") if isinstance(answer, dict) else None
        except (ValueError, RecursionError):
            text = None
        if not isinstance(text, str):
            self._failed(settings, "failed", "the answer carried no transcript")
        self._ok(settings)
        return text.strip()

    async def _post(self, settings: RemoteVoice, limit: int, **kwargs: Any) -> bytes:
        """The body of a 200 answer, read within ``timeout_seconds`` in all and at most *limit* bytes."""
        try:
            headers = _headers(settings)
        except UnicodeError:
            self._failed(settings, "refused", "the key has characters a header cannot carry")
        try:
            async with asyncio.timeout(max(settings.timeout_seconds, 1.0)):
                async with _client(settings.timeout()) as client:
                    async with client.stream("POST", settings.url, headers=headers, **kwargs) as resp:
                        if _encoded(resp):
                            raise _Encoded
                        body = bytearray()
                        read = 0
                        async for chunk in resp.aiter_bytes():  # identity only, checked above
                            read += len(chunk)
                            if read > limit:
                                raise _TooLarge
                            body.extend(chunk)
                        status = resp.status_code
        except TimeoutError:
            self._failed(settings, "unreachable", f"no full answer within {settings.timeout_seconds:g} s")
        except _TooLarge:
            self._failed(settings, "failed", f"the answer is over {limit} bytes")
        except _Encoded:
            self._failed(settings, "failed", "the answer is compressed, though it was asked not to be")
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeError) as exc:
            self._failed(settings, "unreachable", type(exc).__name__)
        if status != 200:
            detail = f"HTTP {status}"
            if status in _REJECTED and body:
                # The box's reason ("unknown voice") is the useful part; repr keeps it on one log line.
                if settings.backend_id not in ("", "config", "piece"):
                    # A saved backend's own key, if it echoed it, is taken out before the cut.
                    words = settings.server_words(bytes(body[:4096]).decode("utf-8", "replace"))
                else:
                    words = body[:200].decode("utf-8", "replace").strip()
                detail += f": {words!r}"
            self._failed(settings, _reason_for(status), detail)
        return bytes(body)

    def _ok(self, settings: RemoteVoice) -> None:
        h = self._health(settings)
        h.state, h.reason, h.by_call, h.call_at = "ok", None, False, self._clock()

    def _failed(self, settings: RemoteVoice, reason: str, detail: str) -> NoReturn:
        """Mark the half down, leave the one log line, and raise."""
        if reason in _HALF_REASONS:
            h = self._health(settings)
            now = self._clock()
            h.state, h.reason, h.failed_at, h.by_call, h.call_at = "down", reason, now, True, now
        where = f"{_label(settings)} at {_printable(settings.shown_url())}"
        if reason == "refused":
            logger.error("%s refused the speech route's request (%s); check %s", where, detail, settings.key_hint())
        elif reason == "rejected":
            hint = (f"the model and voice of speech backend {settings.backend_id}"
                    if settings.backend_id not in ("", "config", "piece")
                    else f"{settings.kind}.model" + (" and tts.voice" if settings.kind == "tts" else ""))
            logger.error("%s rejected the speech route's request (%s); check %s", where, _printable(detail), hint)
        else:
            logger.warning("%s: %s (%s); the app is told and uses its own voice", where,
                           "unreachable" if reason == "unreachable" else "unusable answer", detail)
        raise VoiceUnavailable(reason)


def _label(settings: RemoteVoice) -> str:
    if settings.backend_id not in ("", "config", "piece"):
        return f"speech backend {settings.backend_id} ({_LABEL[settings.kind]})"
    return f"voice box {_LABEL[settings.kind]}"


class _Bound:
    """:meth:`Voice.synthesize` held to one backend (:meth:`Voice.bound`)."""

    def __init__(self, voice: Voice, settings: RemoteVoice) -> None:
        self._voice, self.settings = voice, settings

    async def synthesize(self, text: str) -> bytes:
        return await self._voice.synthesize(text, self.settings)


def pcm_to_wav(pcm: bytes, rate: int) -> bytes:
    """16-bit little-endian mono *pcm* at *rate* Hz, in a 44-byte RIFF/WAVE header."""
    import struct

    header = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm))
    return header + pcm


def silence_wav(seconds: float = 0.5, rate: int = 16_000) -> bytes:
    """*seconds* of silence as WAV: what a speech-to-text test sends."""
    return pcm_to_wav(b"\x00\x00" * int(rate * seconds), rate)
