"""Reading, changing and testing the saved voice backends (speech/backends.py) for the owner's apps.

* :func:`view` is what ``GET /api/speech/backends`` answers: per half, where its backends come from and each one's
  preset, address, model, voice, opt-in, whether a key is saved, its health and whether it is the one in use. Never
  a key or the name of the variable that holds it.
* :func:`plan` checks a ``PUT`` body against the config file as it is and works out the whole change: the new list,
  the keys to save and the keys to remove. It writes nothing, and every refusal comes before any write.
* :func:`apply` writes a plan: the env file first (``config.env_file``: the path subscription plans save their keys
  by), then the config file (the verified text edit of ``web/network.py``). When the config edit fails, the env file
  is put back as it was, so a key is never left paired with the wrong backend.

The rules a change must pass are in :func:`plan`; the contract is docs/design/speech-route.md, section 13.

Source: novel code for Prometheus, 2026-11-29.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prometheus.infra.voice_remote import RemoteVoice
from prometheus.speech import backends as b
from prometheus.speech.backends import BackendRefused, Saved

logger = logging.getLogger(__name__)

_ENTRY_FIELDS = frozenset({"id", "preset", "url", "model", "voice", "allow_remote", "api_key", "clear_key"})
_BODY_FIELDS = frozenset({"half", "backends"})


def _stored_key(env: str) -> str:
    """The key the daemon would send for the variable *env*: the process first, then the env file."""
    value = os.environ.get(env, "")
    if value:
        return value
    from prometheus.config.env_file import parse_env_file

    try:
        return parse_env_file().get(env, "")
    except OSError:
        return ""


# ----------------------------------------------------------------------- the view


def _server_of(settings: RemoteVoice) -> str:
    """The server *settings* reaches, without its route, login or query: what the owner typed, as far as is safe."""
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(settings.url)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        return ""
    path = parts.path.rstrip("/")
    for suffix in ("/audio/transcriptions", "/audio/speech"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    shown = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{shown}" + (f":{port}" if port is not None else "") + path


def _row(voice: Any, kind: str, settings: RemoteVoice | None, saved: Saved | None, active: str | None,
         *, backend_id: str, preset: str) -> dict[str, Any]:
    if saved is not None:
        url, model, name, allow = saved.url, saved.model, saved.voice, saved.allow_remote
    else:
        assert settings is not None
        url, model, name, allow = _server_of(settings), settings.model or None, settings.voice or None, None
    try:
        key_set = bool(settings.api_key()) if settings is not None else bool(_stored_key(b.key_env(backend_id)))
    except Exception:  # noqa: BLE001 - an unreadable env file is "no key" here
        key_set = False
    row: dict[str, Any] = {"id": backend_id, "preset": preset, "url": url, "model": model, "voice": name,
                           "allow_remote": allow, "where": b.where(url), "key_set": key_set}
    if settings is None:
        row.update(state="down", reason="not_allowed")  # the address rules refuse it as saved (a hand edit)
    else:
        row.update(voice.health_of(settings))
    row["active"] = backend_id == active
    return row


def view(config: Mapping[str, Any], voice: Any) -> dict[str, Any]:
    """The answer to ``GET /api/speech/backends`` (and to a ``PUT``), checking nothing."""
    from prometheus.infra.voice_remote import _yaml_url

    out: dict[str, Any] = {"version": b.VERSION, "presets": copy.deepcopy(b.PRESETS),
                           "limits": {"backends_per_half": b.MAX_PER_HALF}}
    for kind in b.KINDS:
        in_use = voice.settings(kind)
        active = in_use.backend_id if in_use is not None else None
        found = {s.backend_id: s for s in voice.candidates(kind)}
        rows: list[dict[str, Any]] = []
        if _yaml_url(kind, config):
            source, editable = "prometheus.yaml", False
            if "config" in found:
                rows.append(_row(voice, kind, found["config"], None, active, backend_id="config",
                                 preset=b.OPENAI_COMPATIBLE))
        elif b.saved_any(config, kind):
            source, editable = "saved", True
            for saved in b.load(config)[kind]:
                rows.append(_row(voice, kind, found.get(saved.id), saved, active, backend_id=saved.id,
                                 preset=saved.preset))
        elif "piece" in found:
            source, editable = "piece", True
            rows.append(_row(voice, kind, found["piece"], None, active, backend_id="piece", preset=b.OARA_VOICE))
        else:
            source, editable = "none", True
        out[kind] = {"source": source, "editable": editable, "backends": rows}
    return out


# ----------------------------------------------------------------------- planning a change


@dataclass
class Plan:
    """A checked change of one half's list. Nothing is written until :func:`apply`."""

    kind: str
    target: Path
    original: str
    updated: str
    stored: dict[str, Any]                                  # the new speech.backends value, both halves
    keys_set: dict[str, str] = field(default_factory=dict)  # variable -> key
    keys_removed: list[str] = field(default_factory=list)   # variables
    changed: list[str] = field(default_factory=list)        # ids added, changed or removed
    notes: list[str] = field(default_factory=list)          # one per id, for the log line


def _refuse(status: int, code: str, detail: str) -> BackendRefused:
    return BackendRefused(status, code, detail)


def _name(entry: Mapping[str, Any], key: str) -> str | None:
    value = entry[key]
    if value is None:
        return None
    if not isinstance(value, str) or not b.NAME.fullmatch(value):
        raise _refuse(400, f"bad_{key}", f"{key} is 1 to 64 of A-Za-z0-9_.:-, starting with a letter or digit")
    return value


def _key(value: Any) -> str:
    from prometheus.config.env_file import env_value_problem

    if not isinstance(value, str):
        raise _refuse(400, "invalid_body", "api_key is a string")
    value = value.strip()  # a pasted key arrives with stray whitespace
    if not b.KEY.fullmatch(value) or env_value_problem(value):
        raise _refuse(400, "bad_key", "the key is 1 to 4096 characters with no space, quote, backslash, $, "
                                      "backtick or control character")
    return value


def _raw_ids(existing: Any, kind: str) -> set[str]:
    """Every id-shaped ``id`` in the stored list for *kind*, whether or not the entry is one this daemon can use."""
    rows = existing.get(kind) if isinstance(existing, Mapping) else None
    out: set[str] = set()
    for row in rows if isinstance(rows, list) else []:
        value = row.get("id") if isinstance(row, Mapping) else None
        if isinstance(value, str) and b.ID.fullmatch(value) and value.startswith(kind):
            out.add(value)
    return out


def plan(body: Any, path: str | os.PathLike[str] | None) -> Plan:
    """Check *body* against the config file at *path* and plan the change. Raises :class:`BackendRefused`.

    Blocking: it reads the file.
    """
    from prometheus.infra.voice_remote import _yaml_url
    from prometheus.web.network import NoConfigFile, PersistError, _edit_text, _set_nested, read_config_text, \
        verify_edit

    if not isinstance(body, dict):
        raise _refuse(400, "invalid_body", 'send {"half": "stt" | "tts", "backends": [...]}')
    unknown = sorted(str(k)[:40] for k in body if k not in _BODY_FIELDS)
    if unknown:
        raise _refuse(400, "unknown_field", f"unknown field(s): {', '.join(unknown)}")
    kind = body.get("half")
    if kind not in b.KINDS:
        raise _refuse(400, "bad_half", 'half is "stt" or "tts"')
    entries = body.get("backends")
    if not isinstance(entries, list):
        raise _refuse(400, "invalid_body", "backends is a list, in fallback order")
    if len(entries) > b.MAX_PER_HALF:
        raise _refuse(400, "too_many", f"at most {b.MAX_PER_HALF} backends per half")

    if path is None:
        raise _refuse(409, "no_config_file", "the daemon was started without a config file to save to")
    try:
        target, original, document = read_config_text(path)
    except NoConfigFile:
        raise _refuse(409, "no_config_file", "the daemon was started without a config file to save to") from None
    except PersistError:
        raise _refuse(500, "save_failed", "the config file cannot be read or is not valid YAML; nothing was "
                                          "changed") from None
    if _yaml_url(kind, document):
        where = "stt.url (or whisper.url)" if kind == "stt" else "tts.url"
        raise _refuse(409, "set_in_config", f"prometheus.yaml sets {where}, which decides this half; change it "
                                            "there, or remove it to choose backends here")

    current = {s.id: s for s in b.load(document)[kind]}
    seen: set[str] = set()
    planned: list[tuple[Saved | None, dict[str, Any]]] = []
    for raw in entries:
        if not isinstance(raw, dict):
            raise _refuse(400, "invalid_body", "each backend is a JSON object")
        unknown = sorted(str(k)[:40] for k in raw if k not in _ENTRY_FIELDS)
        if unknown:
            raise _refuse(400, "unknown_field", f"unknown field(s): {', '.join(unknown)}")
        if "id" in raw:
            backend_id = raw["id"]
            if not isinstance(backend_id, str) or backend_id not in current:
                raise _refuse(400, "unknown_backend", f"no saved {kind} backend has that id; read GET "
                                                      "/api/speech/backends")
            if backend_id in seen:
                raise _refuse(400, "duplicate_backend", f"{backend_id} is in the list twice")
            seen.add(backend_id)
            prior: Saved | None = current[backend_id]
        else:
            prior = None
        planned.append((prior, raw))

    # Every id a half has had, even one left out on reading: the next one is past all of them, so no id (and so no
    # key variable) is ever paired with a second backend or a second address. A url change is a new backend.
    section = document.get("speech")
    existing = section.get("backends") if isinstance(section, Mapping) else None
    raw_ids = _raw_ids(existing, kind)
    minted = existing.get("minted") if isinstance(existing, Mapping) else None
    last = minted.get(kind) if isinstance(minted, Mapping) else None
    counter = [max([last if isinstance(last, int) and not isinstance(last, bool) else 0,
                    *(int(i[len(kind):]) for i in raw_ids)])]

    def mint() -> str:
        counter[0] += 1
        if counter[0] > b.MAX_ID_NUMBER:
            raise _refuse(400, "too_many", "this half has used every backend id; remove speech.backends.minted "
                                           "and the half's list from prometheus.yaml to start again")
        return f"{kind}{counter[0]}"
    new_list: list[Saved] = []
    keys_set: dict[str, str] = {}
    keys_removed: list[str] = []
    changed: list[str] = []
    notes: list[str] = []
    for prior, raw in planned:
        preset = raw.get("preset", prior.preset if prior else None)
        if preset not in b.PRESETS:
            raise _refuse(400, "bad_preset", f"preset is one of: {', '.join(b.PRESETS)}")
        if prior is not None and preset != prior.preset:
            raise _refuse(409, "preset_change", f"{prior.id} is {prior.preset}; remove it and add a new backend "
                                                "to change the preset")
        if kind not in b.PRESETS[preset]["halves"]:
            raise _refuse(400, "preset_not_for_half", f"{preset} is text-to-speech only")
        # The address.
        if preset == b.ELEVENLABS:
            if "url" in raw:
                raise _refuse(400, "url_fixed", "ElevenLabs is reached at its own address; send no url")
            url = b.ELEVENLABS_URL
        elif "url" in raw and raw["url"] is not None:
            url = b.normalize_url(raw["url"])
        elif "url" in raw or prior is None:
            if preset == b.OPENAI_COMPATIBLE:
                raise _refuse(400, "url_required", "an OpenAI-compatible backend needs its url")
            url = b.OARA_VOICE_URL
        else:
            url = prior.url
        # The names.
        model = _name(raw, "model") if "model" in raw else (prior.model if prior else None)
        voice = _name(raw, "voice") if "voice" in raw else (prior.voice if prior else None)
        if preset == b.OPENAI_COMPATIBLE and model is None:
            raise _refuse(400, "model_required", "an OpenAI-compatible backend needs its model")
        if preset == b.ELEVENLABS and voice is None:
            raise _refuse(400, "voice_required", "ElevenLabs needs a voice id")
        allow = raw.get("allow_remote", prior.allow_remote if prior else False)
        if not isinstance(allow, bool):
            raise _refuse(400, "invalid_body", "allow_remote is true or false")
        # The key.
        if "api_key" in raw and "clear_key" in raw:
            raise _refuse(400, "invalid_body", "send api_key or clear_key, not both")
        if "clear_key" in raw and raw["clear_key"] is not True:
            raise _refuse(400, "invalid_body", "clear_key is true when sent")
        new_key = _key(raw["api_key"]) if "api_key" in raw else None
        clear = raw.get("clear_key") is True
        had_key = prior is not None and bool(_stored_key(b.key_env(prior.id)))
        moved = prior is not None and url != prior.url
        if moved and had_key and new_key is None and not clear:
            assert prior is not None
            raise _refuse(409, "key_for_other_host", f"{prior.id}'s address changed: send its key for the new "
                                                     "address as api_key, or clear_key: true")
        # A new address is a new backend, with a new id: whatever was still bound to the old one (a stream, a test)
        # can never pick up the key meant for the new address.
        backend_id = prior.id if prior is not None and not moved else mint()
        env = b.key_env(backend_id)
        key_after = new_key is not None or (had_key and not clear and not moved)
        if preset == b.ELEVENLABS and not key_after:
            raise _refuse(400, "key_required", "ElevenLabs needs a key")
        saved = Saved(backend_id, kind, preset, url, model, voice, allow)
        if b.where(url) != "this_computer" and not allow:
            raise _refuse(403, "remote_backend", "that address is not this computer; send \"allow_remote\": true "
                                                 "to use a backend on another machine")
        if key_after and not b.key_may_go(url):
            raise _refuse(400, "plaintext_key", "a key goes over plain HTTP only to this computer or a mesh VPN "
                                                "address typed as an IP; use https for any other address or a name")
        new_list.append(saved)
        if new_key is not None:
            keys_set[env] = new_key
        elif clear or backend_id != (prior.id if prior else None):
            keys_removed.append(env)  # a new id never inherits a key left under its variable
        if moved:
            assert prior is not None
            changed += [prior.id, backend_id]
            notes.append(f"{prior.id} moved to a new address as {backend_id}, key {'set' if key_after else 'none'}")
        elif prior is None:
            changed.append(backend_id)
            notes.append(f"{backend_id} added ({preset}), key {'set' if key_after else 'none'}")
        elif saved != prior or new_key is not None or (clear and had_key):
            changed.append(backend_id)
            notes.append(f"{backend_id} changed, key " + ("set" if new_key is not None else
                                                          "cleared" if clear and had_key else
                                                          "kept" if key_after else "none"))
    kept = {s.id for s in new_list}
    for backend_id in current:
        if backend_id not in kept:
            keys_removed.append(b.key_env(backend_id))
            if backend_id not in changed:
                changed.append(backend_id)
                notes.append(f"{backend_id} removed, with its key")
    for backend_id in raw_ids - set(current) - kept:
        keys_removed.append(b.key_env(backend_id))  # an entry left out on reading: its key goes with the list

    stored: dict[str, Any] = {}
    for other in b.KINDS:
        if other == kind:
            stored[other] = [s.stored() for s in new_list]
        elif isinstance(existing, Mapping) and other in existing:
            stored[other] = copy.deepcopy(existing[other])
        else:
            stored[other] = []
    old_minted = dict(minted) if isinstance(minted, Mapping) else {}
    stored["minted"] = {other: (counter[0] if other == kind else old_minted.get(other, 0)) for other in b.KINDS}
    expected = copy.deepcopy(document)
    _set_nested(expected, ["speech", "backends"], stored)
    try:
        literal = json.dumps(stored, separators=(", ", ": "))
    except (TypeError, ValueError):
        raise _refuse(500, "save_failed", "speech.backends in prometheus.yaml holds a value this edit cannot "
                                          "write back; nothing was changed") from None
    updated = _edit_text(original, [(["speech", "backends"], literal)])
    try:
        verify_edit(original, updated, expected, target, "speech backends")
    except PersistError:
        raise _refuse(500, "save_failed", "speech.backends in prometheus.yaml is written in a shape this edit "
                                          "cannot change safely; nothing was changed") from None
    return Plan(kind=kind, target=target, original=original, updated=updated, stored=stored, keys_set=keys_set,
                keys_removed=sorted(set(keys_removed) - set(keys_set)), changed=sorted(set(changed)), notes=notes)


# ----------------------------------------------------------------------- writing it


def apply(change: Plan) -> None:
    """Write *change*: the env file, then the config file; on a config failure the env file is put back.

    Raises :class:`BackendRefused` (500 ``save_failed``) when anything could not be written; nothing is then changed.
    The process environment is updated only after both writes.
    """
    from prometheus.config.env_file import parse_env_file, remove_env_value, set_env_values
    from prometheus.web.network import PersistError, replace_config

    touched = list(change.keys_set) + change.keys_removed
    try:
        changed_meanwhile = change.target.read_bytes().decode("utf-8") != change.original
    except (OSError, UnicodeDecodeError):
        changed_meanwhile = True
    if changed_meanwhile:  # another writer (PUT /api/model, a hand edit) since this was planned: nothing is written
        raise _refuse(409, "config_changed", "prometheus.yaml changed while this was being saved; read the backends "
                                             "again and resend")
    try:
        before = parse_env_file()
    except OSError:
        raise _refuse(500, "save_failed", "the env file cannot be read; nothing was changed") from None
    prior = {name: before[name] for name in touched if name in before}

    def restore() -> None:
        try:
            if prior:
                set_env_values(prior)
            for name in touched:
                if name not in prior:
                    remove_env_value(name)
        except (OSError, ValueError):
            logger.error("speech backends: the env file could not be put back after a failed save; check the "
                         "keys of the %s backends", change.kind)

    try:
        if change.keys_set:
            set_env_values(change.keys_set)
        for name in change.keys_removed:
            remove_env_value(name)
    except (OSError, ValueError):
        restore()
        raise _refuse(500, "save_failed", "the env file could not be written; nothing was changed") from None
    if change.updated != change.original:
        try:
            if change.target.read_bytes().decode("utf-8") != change.original:
                restore()
                raise _refuse(409, "config_changed", "prometheus.yaml changed while this was being saved; read the "
                                                     "backends again and resend")
            replace_config(change.target, change.updated)
        except (OSError, UnicodeDecodeError):
            restore()
            raise _refuse(500, "save_failed", "the config file could not be read back; nothing was changed") from None
        except PersistError:
            restore()
            raise _refuse(500, "save_failed", "the config file could not be written; nothing was changed") from None
    for name, value in change.keys_set.items():
        os.environ[name] = value
    for name in change.keys_removed:
        os.environ.pop(name, None)
