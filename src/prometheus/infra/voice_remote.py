"""Optional remote voice servers — ``stt.url`` and ``tts.url``.

Speech-to-text runs a local Whisper engine and text-to-speech runs local
piper/espeak. Either can instead be pointed at an OpenAI-compatible server on
another machine:

* ``stt.url`` — a ``POST /v1/audio/transcriptions`` endpoint (multipart upload)
* ``tts.url`` — a ``POST /v1/audio/speech`` endpoint (JSON in, audio out)

Either url may also name just the server (``http://127.0.0.1:8001`` or
``.../v1``); the route is added. ``whisper.url`` is accepted for ``stt.url``.

The remote is a PREFERENCE, never a dependency. Every caller tries it first
and keeps its local path as the fallback:

* unset (``url: ""``) — no request is made; local runs exactly as before
* unreachable, timed out, or any other failure — local runs, one WARNING line
* 401 / 403 — local runs, but the refusal is an ERROR: a wrong key does not
  fix itself, and quietly speaking with the local voice would hide it
* 400 — the same: the server rejected what was configured (an unknown voice
  or model), which is a configuration error, not an outage

When a remote stops answering, the person is told once, and once more when it
is back (``notices``: the call that crosses either line gets the sentence; a
gateway sends it to the chat, the terminal prints it, a tool's result carries
it). The state is only which remotes are down; every failed request still
leaves its own log line, as above.

The bearer key is read from the environment or the env file
(``~/.config/prometheus/env``) under the name ``api_key_env`` gives, the same
way model providers name theirs. Unset, it defaults to
``PROMETHEUS_STT_API_KEY`` / ``PROMETHEUS_TTS_API_KEY``. It is NEVER read from prometheus.yaml: an
``api_key`` written there is ignored, so a config file that is shared or
committed cannot carry the credential.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from prometheus.user_agent import with_user_agent

logger = logging.getLogger(__name__)

KINDS = ("stt", "tts")
_LABEL = {"stt": "speech-to-text", "tts": "text-to-speech"}
_ROUTE = {"stt": "/audio/transcriptions", "tts": "/audio/speech"}
# Like a cloud provider's default_env: the name looked up when api_key_env
# is unset.
DEFAULT_KEY_ENV = {"stt": "PROMETHEUS_STT_API_KEY", "tts": "PROMETHEUS_TTS_API_KEY"}

# A refused connection should fail over to the local engine at once, so the
# connect phase gets its own short limit; timeout_seconds bounds the rest.
_CONNECT_TIMEOUT = 5.0

# Which remotes are down, by (kind, url): the whole per-outage state. A remote
# enters on a failed request and leaves on a good one; each move makes one
# sentence for the person (docs/contracts/pieces.md, section 9).
_down: set[tuple[str, str]] = set()
_OWN = {"stt": "this computer's own speech-to-text", "tts": "this computer's own voice"}

# Same shape test doctor applies to a provider's api_key_env.
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,30}")

_MIME = {".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/ogg",
         ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
         ".webm": "audio/webm", ".flac": "audio/flac"}

#: What a voice box's OpenAI-compatible endpoint is promised to decode: WAV. A real cloud server takes more,
#: but the contract this daemon ships against (the voice plugin's compat routes) decodes 16-bit mono WAV and
#: answers a named 415 for anything else. A voice note is rarely WAV — Telegram sends ogg/opus, Beacon m4a or
#: webm — so the upload is converted BEFORE it goes up, the same conversion the local engines already use.
_REMOTE_DECODABLE = {".wav"}


async def _to_wav_for_remote(audio_path: Path) -> tuple[Path, Path | None]:
    """*audio_path* as 16 kHz mono WAV for the remote: (path to send, tmp to clean).

    A WAV goes as it is. Anything else is converted with ffmpeg when it is installed; without ffmpeg the
    original goes up unconverted — a cloud server may still take it, and a box that cannot answers a named
    415, which falls back to local exactly as any other refusal does. Never a silent drop: the fallback path
    is the existing one, and the local engines convert the same way.
    """
    if audio_path.suffix.lower() in _REMOTE_DECODABLE:
        return audio_path, None
    import shutil

    if shutil.which("ffmpeg") is None:
        return audio_path, None
    import asyncio
    import tempfile

    tmp = Path(tempfile.mktemp(suffix=".wav"))
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-i", str(audio_path), "-ar", "16000", "-ac", "1", "-y", str(tmp),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        tmp.unlink(missing_ok=True)
        logger.warning("ffmpeg conversion of %s timed out; sending the original audio", audio_path.name)
        return audio_path, None
    if proc.returncode != 0:
        logger.warning("ffmpeg could not convert %s (%s); sending the original audio",
                       audio_path.name, stderr.decode(errors="replace")[:200])
        tmp.unlink(missing_ok=True)
        return audio_path, None
    return tmp, tmp


@dataclass(frozen=True)
class RemoteVoice:
    """One configured remote voice server."""

    kind: str
    url: str
    api_key_env: str
    model: str
    voice: str
    timeout_seconds: float
    #: Set for a backend the owner saved from an app (speech/backends.py): its id, preset and wire. A log line names
    #: the id, never the variable. Empty for prometheus.yaml's own url and for an approved piece.
    backend_id: str = ""
    preset: str = ""
    #: ``openai`` (the OpenAI audio API) or ``elevenlabs``. Only ``openai`` settings ever reach this module's calls.
    wire: str = "openai"

    @property
    def label(self) -> str:
        return f"remote {_LABEL[self.kind]}"

    def api_key(self) -> str:
        """The key the daemon would send: process env first, then the env file."""
        if not self.api_key_env:
            return ""
        value = os.environ.get(self.api_key_env, "")
        if value:
            return value
        try:
            from prometheus.config.env_file import parse_env_file
            return parse_env_file().get(self.api_key_env, "")
        except OSError as exc:
            logger.warning("%s: cannot read the env file for %s (%s)",
                           self.label, self.key_hint(), exc)
            return ""

    def headers(self) -> dict[str, str]:
        key = self.api_key()
        if not key:
            return {}
        return {"xi-api-key": key} if self.wire == "elevenlabs" else {"Authorization": f"Bearer {key}"}

    def server_words(self, text: str, limit: int = 200) -> str:
        """*text* (a server's error body) for a log line: the key, if the server echoed it, replaced BEFORE the cut,
        so neither the whole key nor a cut piece of it is written."""
        try:
            key = self.api_key()
        except Exception:  # noqa: BLE001 - no key to hide
            key = ""
        text = text[: 4 * limit + len(key) * 4] if key else text[: 4 * limit]
        if key:
            text = text.replace(key, "<key>")
        return text.strip()[:limit]

    def key_hint(self) -> str:
        """Where a log line points the owner for this key: the saved backend's id, else ``$VARIABLE``."""
        return f"the key saved for speech backend {self.backend_id}" if self.backend_id and self.backend_id not in (
            "config", "piece") else f"${self.api_key_env}"

    def timeout(self, total: float | None = None) -> httpx.Timeout:
        return httpx.Timeout(total or self.timeout_seconds, connect=_CONNECT_TIMEOUT)

    def shown_url(self) -> str:
        from prometheus.api.turn_errors import redact_url
        return redact_url(self.url)


def _load_config() -> dict[str, Any]:
    from prometheus.config.load import load_config_resolved

    return load_config_resolved(
        None, subsystem="voice_remote",
        substituting="the local voice engines", strict=False,
    )


def _endpoint(kind: str, url: str) -> str:
    """The full route for *url*, which may name only the server or its /v1."""
    url = url.rstrip("/")
    if url.endswith(_ROUTE[kind]):
        return url
    if not url.endswith("/v1"):
        url += "/v1"
    return url + _ROUTE[kind]


def remote_settings(
    kind: str, config: Mapping[str, Any] | None = None,
) -> RemoteVoice | None:
    """The remote for *kind* (``"stt"``/``"tts"``): prometheus.yaml's, else an approved piece's; None when neither.

    *config* is the loaded prometheus.yaml; None reads it from the usual search
    path (the ``tts`` tool and the STT tool are built without one).
    """
    if config is None:
        config = _load_config()
    block = config.get(kind, {})
    if not isinstance(block, Mapping):
        block = {}
    if _yaml_url(kind, config):
        # Set in the file: it decides, even when it is refused (a bad api_key_env means the local engine).
        return configured_remote(kind, config)
    # No url in prometheus.yaml: a backend the owner saved from an app (speech/backends.py), the first one that
    # speaks the OpenAI audio API. A saved list, even one whose every entry is refused, is the owner's choice for the
    # half: an approved piece is not quietly used instead.
    from prometheus.speech import backends as _backends

    if _backends.saved_any(config, kind):
        return _backends.first_openai(kind, config)
    # No url in prometheus.yaml: a piece the owner approved for this use (docs/contracts/pieces.md). The yaml
    # entry, when there is one, wins (section 10). Its key, if the owner gave one, comes with it only on loopback or
    # a mesh VPN address; otherwise none is sent.
    from prometheus.infra.pieces import approved_offer

    offer = approved_offer(kind)
    if offer is None:
        return None
    return _remote(kind, block, url=offer.url, api_key_env=offer.key_env or "")


def _yaml_url(kind: str, config: Mapping[str, Any]) -> str:
    """The url prometheus.yaml gives *kind*, or ""."""
    block = config.get(kind, {})
    url = str(block.get("url", "") or "").strip() if isinstance(block, Mapping) else ""
    if not url and kind == "stt":
        # whisper: is where local speech-to-text is configured, so whisper.url
        # is the name an operator reaches for first. The stt: block keeps
        # every other setting.
        whisper = config.get("whisper", {})
        if isinstance(whisper, Mapping):
            url = str(whisper.get("url", "") or "").strip()
    return url


def configured_remote(kind: str, config: Mapping[str, Any]) -> RemoteVoice | None:
    """The remote *kind* that prometheus.yaml itself names (``stt.url`` / ``tts.url`` / ``whisper.url``), or None."""
    block = config.get(kind, {})
    if not isinstance(block, Mapping):
        block = {}
    url = _yaml_url(kind, config)
    if not url:
        return None
    if block.get("api_key"):
        logger.warning(
            "%s.api_key is set in prometheus.yaml and is ignored — the key is "
            "read only from the environment or the env file. Put it there and "
            "name the variable in %s.api_key_env.", kind, kind,
        )
    key_env = str(block.get("api_key_env", "") or "").strip()
    if key_env and not _ENV_NAME_RE.fullmatch(key_env):
        # The value is not echoed: a key pasted here is the likely cause.
        logger.error(
            "%s.api_key_env does not look like a variable name (value not "
            "shown) — put the NAME of the variable that holds the key there. "
            "Using the local engine.", kind,
        )
        return None
    return _remote(kind, block, url=url, api_key_env=key_env or DEFAULT_KEY_ENV[kind])


def _remote(kind: str, block: Mapping[str, Any], *, url: str, api_key_env: str) -> RemoteVoice:
    default_model = "whisper-1" if kind == "stt" else "tts-1"
    return RemoteVoice(
        kind=kind,
        url=_endpoint(kind, url),
        api_key_env=api_key_env,
        model=str(block.get("model", default_model) or default_model),
        # Empty: no voice is sent and the server uses its own default.
        voice=str(block.get("voice", "") or ""),
        timeout_seconds=float(block.get("timeout_seconds", 60) or 60),
    )


def _async_client(timeout: httpx.Timeout, *, trust_env: bool = True) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=timeout, trust_env=trust_env, headers=with_user_agent())


def _sync_client(timeout: httpx.Timeout, *, trust_env: bool = True) -> httpx.Client:
    return httpx.Client(timeout=timeout, trust_env=trust_env, headers=with_user_agent())


def _saved(settings: RemoteVoice) -> bool:
    """A backend the owner saved from an app (speech/backends.py): its key never goes through a proxy variable, the
    system proxy or ~/.netrc, as on the speech route. prometheus.yaml's own url and a piece keep what they shipped
    with."""
    return settings.backend_id not in ("", "config", "piece")


def _log_failure(settings: RemoteVoice, detail: str, status: int | None = None) -> None:
    """The one line a failed remote call leaves behind."""
    if status in (401, 403):
        logger.error(
            "%s at %s refused the request (HTTP %s) — check %s; falling back "
            "to the local engine", settings.label, settings.shown_url(), status,
            settings.key_hint(),
        )
        return
    if status == 400:
        logger.error(
            "%s at %s rejected the request (%s) — check %s.model%s; falling "
            "back to the local engine", settings.label, settings.shown_url(),
            detail, settings.kind, " and tts.voice" if settings.kind == "tts" else "",
        )
        return
    logger.warning("%s at %s unavailable (%s); falling back to the local engine",
                   settings.label, settings.shown_url(), detail)


def _went_down(settings: RemoteVoice, notices: list[str] | None, status: int | None = None) -> None:
    """A request to *settings* failed. The first failure of an outage makes the one sentence."""
    key = (settings.kind, settings.url)
    if key in _down:
        return
    _down.add(key)
    if notices is None:
        return
    what = f"Your {_LABEL[settings.kind]} server"
    if status in (401, 403):
        why = "refused its key"
    elif status == 400:
        why = "rejected the request (check its model and voice settings)"
    else:
        why = "isn't answering"
    notices.append(f"{what} {why}, so {_OWN[settings.kind]} is being used until it is back.")


def _came_back(settings: RemoteVoice, notices: list[str] | None) -> None:
    """A request to *settings* succeeded. If it was down, that is the one sentence saying it is back."""
    key = (settings.kind, settings.url)
    if key not in _down:
        return
    _down.discard(key)
    if notices is not None:
        notices.append(f"Your {_LABEL[settings.kind]} server is answering again.")


async def _post(settings: RemoteVoice, notices: list[str] | None, **kwargs: Any) -> httpx.Response | None:
    try:
        async with (_async_client(settings.timeout(), trust_env=False) if _saved(settings)
                    else _async_client(settings.timeout())) as client:
            resp = await client.post(settings.url, headers=settings.headers(), **kwargs)
    except httpx.HTTPError as exc:
        _log_failure(settings, f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__)
        _went_down(settings, notices)
        return None
    if resp.status_code != 200:
        detail = f"HTTP {resp.status_code}"
        if resp.status_code == 400 and resp.text:
            # The server's reason ("unknown voice") is the useful part.
            detail += f": {settings.server_words(resp.text) if _saved(settings) else resp.text.strip()[:200]}"
        _log_failure(settings, detail, resp.status_code)
        _went_down(settings, notices, resp.status_code)
        return None
    return resp


async def transcribe_remote(
    settings: RemoteVoice, audio_path: str | Path, language: str | None = None,
    *, notices: list[str] | None = None,
) -> str | None:
    """Transcribe *audio_path* on the remote server. None means use local.

    A sentence for the person is appended to *notices* when this call finds the
    server down after it was up, or answering after it was down.
    """
    path = Path(audio_path)
    send_path, tmp_wav = await _to_wav_for_remote(path)
    try:
        try:
            audio = send_path.read_bytes()
        except OSError as exc:
            _log_failure(settings, f"cannot read {send_path.name}: {exc}")
            return None
        data = {"model": settings.model, "response_format": "json"}
        if language:
            data["language"] = language
        files = {"file": (send_path.name, audio, _MIME.get(send_path.suffix.lower(), "application/octet-stream"))}
        resp = await _post(settings, notices, data=data, files=files)
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)
    if resp is None:
        return None
    try:
        text = resp.json().get("text")
    except ValueError:
        text = resp.text
    if not isinstance(text, str):
        _log_failure(settings, "response carried no transcription text")
        _went_down(settings, notices)
        return None
    _came_back(settings, notices)
    return text.strip()


async def synthesize_remote(
    settings: RemoteVoice, text: str, out_path: str | Path,
    *, notices: list[str] | None = None,
) -> bool:
    """Write a WAV of *text* to *out_path* from the remote server. False means use local.

    *notices* as for :func:`transcribe_remote`.
    """
    payload = {"model": settings.model, "input": text, "response_format": "wav"}
    if settings.voice:
        payload["voice"] = settings.voice
    resp = await _post(settings, notices, json=payload)
    if resp is None:
        return False
    if not resp.content:
        _log_failure(settings, "response carried no audio")
        _went_down(settings, notices)
        return False
    _came_back(settings, notices)
    try:
        Path(out_path).write_bytes(resp.content)
    except OSError as exc:
        _log_failure(settings, f"cannot write {out_path}: {exc}")
        return False
    return True


def probe_urls(settings: RemoteVoice) -> tuple[str, str]:
    """Where doctor checks the server: ``(health, models)``.

    ``/health`` sits at the server root, beside ``/v1`` — it is what voice
    servers reliably serve, and it answers without touching a model.
    ``/v1/models`` is optional: an OpenAI-compatible server that has it
    authenticates it like the audio routes, so it is the one read that can
    tell a refused key apart from a healthy server.
    """
    api_base = settings.url.rstrip("/")
    for suffix in ("/audio/transcriptions", "/audio/speech"):
        if api_base.endswith(suffix):
            api_base = api_base[: -len(suffix)]
            break
    root = api_base[: -len("/v1")] if api_base.endswith("/v1") else api_base
    return root + "/health", api_base + "/models"


def probe(settings: RemoteVoice, timeout: float = 5.0) -> tuple[str, int | None]:
    """``("ok"|"refused"|"unreachable", status)`` for a doctor row.

    ``/health`` first. A 2xx there means the server is up whatever
    ``/v1/models`` says, except that a 401/403 from it still reports the key
    as refused. Without ``/health`` (404 or similar), the models answer
    decides alone, as any reply from a listening server does.
    """
    health_url, models_url = probe_urls(settings)
    headers = settings.headers()
    with (_sync_client(settings.timeout(timeout), trust_env=False) if _saved(settings)
          else _sync_client(settings.timeout(timeout))) as client:
        try:
            health = client.get(health_url, headers=headers)
        except httpx.HTTPError:
            return "unreachable", None
        if health.status_code in (401, 403):
            return "refused", health.status_code
        if health.status_code >= 500:
            return "unreachable", health.status_code
        healthy = health.is_success
        try:
            models = client.get(models_url, headers=headers)
        except httpx.HTTPError:
            return ("ok", health.status_code) if healthy else ("unreachable", None)
    if models.status_code in (401, 403):
        return "refused", models.status_code
    if healthy:
        return "ok", health.status_code
    if models.status_code >= 500:
        return "unreachable", models.status_code
    # Any other answer — even a 404 from a server with neither route — means
    # something is listening there.
    return "ok", models.status_code
