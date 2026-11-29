"""Voice backends set from the owner's apps: where speech-to-text and text-to-speech go (speech-route.md, section 13).

The owner picks, per half, an ordered list of backends: the first one that is up is used and the rest are the
fallback order. Three presets:

* ``oara_voice``: the OAra voice box, by default on this computer (``http://127.0.0.1:8015``, its bridge, which
  serves both halves and the settings API).
* ``openai_compatible``: any server speaking the OpenAI audio API, at a URL, with a model.
* ``elevenlabs``: ElevenLabs text-to-speech, at its fixed address. Text-to-speech only.

**Where they are kept.** The definitions are one key in prometheus.yaml, ``speech.backends``, written by the daemon
with the verified text edit ``PUT /api/model`` uses (``web/network.py``): comments kept, and the file must read back
as the old one plus exactly this key. The keys are in the env file, written by ``config.env_file.set_env_values``
(the path subscription plans save their keys by), under a variable named from the backend's id
(:func:`key_env`). The id is minted here, so a request never names a variable. Nothing here returns a key or the
name of its variable.

**Which one a half uses** (:func:`candidates`):

1. ``stt.url`` / ``tts.url`` (or ``whisper.url``) in prometheus.yaml. When the file sets it, that half is the file's:
   the owner's apps see it read-only, and a change is refused (``set_in_config``).
2. Else the saved backends, in order, leaving out any the address rules refuse at use.
3. Else a voice box the owner approved by its address (a piece), as before.

**Loopback by default** (docs/design/extension-hooks.md, invariant 2). A URL is on this computer only when it names
``localhost``, a 127.x address or ``::1`` itself (``web/loopback.is_loopback_address``, the test the settings
pass-through uses). Anything else, a hostname that resolves to loopback included, needs ``allow_remote: true`` on
that backend, so nothing here depends on what a name resolves to when a call is made. ElevenLabs is not on this
computer, so it needs the opt-in too. A URL with a login, a query or a fragment is refused. A key over plain HTTP
goes only to this computer or a mesh VPN address (the pieces rule): checked when saved, by resolving the name, and
again at use for an address typed as an IP.

Source: novel code for Prometheus, 2026-11-29.
"""

from __future__ import annotations

import ipaddress
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

from prometheus.infra.voice_remote import RemoteVoice

logger = logging.getLogger(__name__)

KINDS = ("stt", "tts")
VERSION = 1
OARA_VOICE, OPENAI_COMPATIBLE, ELEVENLABS = "oara_voice", "openai_compatible", "elevenlabs"
OARA_VOICE_URL = "http://127.0.0.1:8015"
ELEVENLABS_URL = "https://api.elevenlabs.io"
ELEVENLABS_MODEL = "eleven_flash_v2_5"
#: What a preset is for, and which of its fields the owner must, may or cannot set.
PRESETS: dict[str, dict[str, Any]] = {
    OARA_VOICE: {"halves": ["stt", "tts"], "url": "optional", "model": "optional", "voice": "optional",
                 "key": "optional", "default_url": OARA_VOICE_URL},
    OPENAI_COMPATIBLE: {"halves": ["stt", "tts"], "url": "required", "model": "required", "voice": "optional",
                        "key": "optional"},
    ELEVENLABS: {"halves": ["tts"], "url": "fixed", "model": "optional", "voice": "required", "key": "required",
                 "default_model": ELEVENLABS_MODEL},
}
#: The wire each preset speaks: the OpenAI audio API, or ElevenLabs' own.
WIRE = {OARA_VOICE: "openai", OPENAI_COMPATIBLE: "openai", ELEVENLABS: "elevenlabs"}
MAX_PER_HALF = 4
#: The most a PUT body may be.
BODY_CAP = 16 * 1024
KEY_PREFIX = "PROMETHEUS_SPEECH_KEY_"
#: A backend's id: its half and a number, minted here and never used twice (``speech.backends.minted`` keeps the
#: last number per half), so a key's variable is only ever paired with one backend at one address.
ID = re.compile(r"(stt|tts)[1-9][0-9]{0,3}")
_ID = ID
MAX_ID_NUMBER = 9999
#: A model or voice name, as the settings pass-through accepts one.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
#: What a key may be: one env-file line no shell or service manager reads differently (the pieces rule).
KEY = re.compile(r"[A-Za-z0-9._~+/=:@%,!*^#-]{1,4096}")
#: The ERROR lines already left, so a refused entry is said once per process, not on every phrase.
_said: set[str] = set()

#: RFC 6598 shared address space, which mesh VPNs hand out (built from integers: no address literal in source).
_MESH = ipaddress.IPv4Network(((100 << 24) | (64 << 16), 10))


def _error_once(message: str, *args: Any) -> None:
    line = message % args
    if line not in _said:
        _said.add(line)
        logger.error("%s", line)


class BackendRefused(Exception):
    """A change refused: HTTP *status*, stable *code*, English *detail*. Never carries a key or a variable name."""

    def __init__(self, status: int, code: str, detail: str) -> None:
        super().__init__(detail)
        self.status, self.code, self.detail = status, code, detail

    def body(self) -> dict[str, str]:
        return {"error": self.code, "detail": self.detail}


@dataclass(frozen=True)
class Saved:
    """One saved backend, as kept in ``speech.backends``."""

    id: str
    kind: str
    preset: str
    url: str
    model: str | None = None
    voice: str | None = None
    allow_remote: bool = False

    def stored(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "preset": self.preset, "url": self.url}
        if self.model is not None:
            out["model"] = self.model
        if self.voice is not None:
            out["voice"] = self.voice
        if self.allow_remote:
            out["allow_remote"] = True
        return out


def key_env(backend_id: str) -> str:
    """The env-file variable that holds the key of the backend *backend_id*. Never sent to a client."""
    if not _ID.fullmatch(backend_id):
        raise ValueError("not a backend id")
    return KEY_PREFIX + backend_id.upper()


# ----------------------------------------------------------------------- addresses


def normalize_url(raw: Any) -> str:
    """The server *raw* names, as ``scheme://host[:port]``. Raises :class:`BackendRefused` for anything else."""
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 512:
        raise BackendRefused(400, "bad_url", "url is http(s)://host[:port]")
    text = raw.strip()
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise BackendRefused(400, "bad_url", "url is http(s)://host[:port]") from None
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise BackendRefused(400, "url_credentials", "a URL with a login in it is refused; send the key as api_key")
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise BackendRefused(400, "bad_url", "url is http(s)://host[:port]")
    if parts.query or parts.fragment or "?" in text or "#" in text:
        raise BackendRefused(400, "bad_url", "a URL with a query or fragment is refused")
    if parts.path.rstrip("/") not in ("", "/v1"):
        raise BackendRefused(400, "bad_url", "give the server only (an empty, / or /v1 path); the routes are added")
    host = parts.hostname
    if any(ch.isspace() or not ch.isprintable() for ch in host) or "%" in host:
        raise BackendRefused(400, "bad_url", "url is http(s)://host[:port]")
    shown = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{shown}" + (f":{port}" if port is not None else "")


def _host(url: str) -> str:
    return urlsplit(url).hostname or ""


def _ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def where(url: str) -> str:
    """``this_computer``, ``mesh`` or ``remote``, from the URL's own text: a name is never resolved here."""
    from prometheus.web.loopback import is_loopback_address

    host = _host(url)
    if is_loopback_address(host):
        return "this_computer"
    ip = _ip(host)
    if isinstance(ip, ipaddress.IPv4Address) and ip in _MESH:
        return "mesh"
    return "remote"


def key_may_go(url: str, resolve: Callable[[str], list[str]] | None = None) -> bool:
    """May a key be sent to *url*? Over HTTPS, yes; over plain HTTP only to loopback or a mesh VPN address.

    A name is resolved when *resolve* is given (at save), and every address it gives must pass; at use (*resolve*
    None) only an address typed as an IP is judged, and a name passes on what was checked when it was saved.
    """
    if urlsplit(url).scheme == "https":
        return True
    if where(url) in ("this_computer", "mesh"):
        return True
    host = _host(url)
    ip = _ip(host)
    if ip is None and resolve is None:
        return True
    from prometheus.infra.pieces import address_class

    addresses = [host] if ip is not None else resolve(host) if resolve is not None else []
    if not addresses:
        return False  # a key is not sent to a name nobody can say where it points
    return all(address_class(ipaddress.ip_address(a)) in ("loopback", "mesh") for a in addresses)


def address_problem(saved: Saved, *, key_set: bool) -> BackendRefused | None:
    """Why *saved* may not be used now (at use: no name is resolved), or None."""
    if where(saved.url) != "this_computer" and not saved.allow_remote:
        return BackendRefused(403, "remote_backend", f"backend {saved.id} is not on this computer and has no "
                                                     "allow_remote")
    if key_set and not key_may_go(saved.url):
        return BackendRefused(400, "plaintext_key", f"backend {saved.id} would send its key over plain HTTP to a "
                                                    "local network or internet address")
    return None


# ----------------------------------------------------------------------- reading the store


def _section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    speech = config.get("speech")
    block = speech.get("backends") if isinstance(speech, Mapping) else None
    return block if isinstance(block, Mapping) else {}


def _entry(kind: str, raw: Any) -> Saved:
    """One stored entry, checked as strictly as a new one. ValueError for anything off."""
    if not isinstance(raw, Mapping):
        raise ValueError("not a mapping")
    backend_id, preset = raw.get("id"), raw.get("preset")
    if not isinstance(backend_id, str) or not _ID.fullmatch(backend_id) or not backend_id.startswith(kind):
        raise ValueError("bad id")
    if preset not in PRESETS or kind not in PRESETS[preset]["halves"]:
        raise ValueError("bad preset")
    url = ELEVENLABS_URL if preset == ELEVENLABS else normalize_url(raw.get("url"))
    model, voice = raw.get("model"), raw.get("voice")
    for value in (model, voice):
        if value is not None and not (isinstance(value, str) and NAME.fullmatch(value)):
            raise ValueError("bad name")
    if preset == OPENAI_COMPATIBLE and model is None:
        raise ValueError("no model")
    if preset == ELEVENLABS and voice is None:
        raise ValueError("no voice")
    allow = raw.get("allow_remote", False)
    if not isinstance(allow, bool):
        raise ValueError("bad allow_remote")
    return Saved(backend_id, kind, preset, url, model, voice, allow)


def load(config: Mapping[str, Any]) -> dict[str, list[Saved]]:
    """The saved backends, per half, in order. An entry that does not check out is left out, with one ERROR."""
    block = _section(config)
    out: dict[str, list[Saved]] = {kind: [] for kind in KINDS}
    for kind in KINDS:
        rows = block.get(kind)
        if rows is None:
            continue
        if not isinstance(rows, list):
            _error_once("speech.backends.%s is not a list; no saved %s backend is used", kind, kind)
            continue
        seen: set[str] = set()
        for index, raw in enumerate(rows[:MAX_PER_HALF]):
            try:
                saved = _entry(kind, raw)
            except (ValueError, BackendRefused):
                _error_once("speech.backends.%s[%d] is not a backend this daemon can use; it is left out",
                            kind, index)
                continue
            if saved.id in seen:
                _error_once("speech.backends.%s[%d] repeats an id; it is left out", kind, index)
                continue
            seen.add(saved.id)
            out[kind].append(saved)
    return out


def saved_any(config: Mapping[str, Any], kind: str) -> bool:
    """Whether prometheus.yaml holds a saved list for *kind* with anything in it (even entries left out)."""
    rows = _section(config).get(kind)
    return isinstance(rows, list) and bool(rows)


def _timeout(config: Mapping[str, Any], kind: str) -> float:
    block = config.get(kind)
    raw = block.get("timeout_seconds", 60) if isinstance(block, Mapping) else 60
    return float(raw or 60)


def to_remote(saved: Saved, config: Mapping[str, Any]) -> RemoteVoice:
    """The settings a call to *saved* uses."""
    from prometheus.infra.voice_remote import _endpoint

    if saved.preset == ELEVENLABS:
        url = f"{ELEVENLABS_URL}/v1/text-to-speech/{saved.voice}"
        model = saved.model or ELEVENLABS_MODEL
    else:
        url = _endpoint(saved.kind, saved.url)
        model = saved.model or ("whisper-1" if saved.kind == "stt" else "tts-1")
    return RemoteVoice(kind=saved.kind, url=url, api_key_env=key_env(saved.id), model=model,
                       voice=saved.voice or "", timeout_seconds=_timeout(config, saved.kind),
                       backend_id=saved.id, preset=saved.preset, wire=WIRE[saved.preset])


def usable(saved: Saved, config: Mapping[str, Any]) -> RemoteVoice | None:
    """*saved* as call settings, or None (one ERROR) when the address rules refuse it now."""
    settings = to_remote(saved, config)
    try:
        key_set = bool(settings.api_key())
    except Exception:  # noqa: BLE001 - an unreadable env file is "no key" here, as elsewhere
        key_set = False
    problem = address_problem(saved, key_set=key_set)
    if problem is not None:
        _error_once("speech backend %s is not used: %s", saved.id, problem.detail)
        return None
    return settings


def candidates(kind: str, config: Mapping[str, Any]) -> list[RemoteVoice]:
    """What *kind* may use, in order (see the module text)."""
    from prometheus.infra.voice_remote import _yaml_url, configured_remote

    if _yaml_url(kind, config):
        pinned = configured_remote(kind, config)
        return [replace(pinned, backend_id="config")] if pinned is not None else []
    if saved_any(config, kind):
        return [s for saved in load(config)[kind] if (s := usable(saved, config)) is not None]
    from prometheus.infra.voice_remote import remote_settings

    piece = remote_settings(kind, config)
    return [replace(piece, backend_id="piece")] if piece is not None else []


def first_openai(kind: str, config: Mapping[str, Any]) -> RemoteVoice | None:
    """The first saved backend of *kind* that speaks the OpenAI audio API: what ``voice_remote``'s callers use."""
    for saved in load(config)[kind]:
        if WIRE[saved.preset] == "openai" and (settings := usable(saved, config)) is not None:
            return settings
    return None
